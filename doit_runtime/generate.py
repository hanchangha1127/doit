"""Causal generation with up to three sequential, target-verified MTP proposals."""

import base64
import io
import time
import codecs

from PIL import Image
import psutil
import torch
from doit_dt.format import FLASH
from .memory import headroom
from .metrics import average_tg
from .context import TOP
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from .vision import encode
from .prefix import checkpoint_boundary

from .settings import DEFAULTS, MODEL_ID, STATS  # noqa: F401


def validate_messages(messages, vision):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    validated = []
    images = 0
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in ("user", "system", "assistant"):
            raise ValueError("Expected a system, user or assistant message")
        content = msg.get("content")
        if isinstance(content, list) and msg["role"] == "user":
            safe = []
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("Invalid content item")
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    safe.append({"type": "text", "text": part["text"]})
                    continue
                if not vision or part.get("type") != "image_url":
                    raise ValueError("Enable vision and use image_url with an inline PNG, JPEG or WebP")
                v = part.get("image_url")
                url = v.get("url") if isinstance(v, dict) else v
                if not isinstance(url, str) or not url.startswith(
                    ("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")
                ):
                    raise ValueError("Only inline PNG, JPEG and WebP data URLs are accepted")
                images += 1
                if images > 1 or len(url) > 12_000_000:
                    raise ValueError("One image up to 8 MiB per request")
                try:
                    image_bytes = base64.b64decode(url.split(",", 1)[1], validate=True)
                    with Image.open(io.BytesIO(image_bytes), formats=("PNG", "JPEG", "WEBP")) as im:
                        if len(image_bytes) > 8 * 1024 * 1024 or im.width * im.height > 16000000:
                            raise ValueError("Image too large")
                        im.verify()
                except Exception as exc:
                    raise ValueError("Invalid or oversized image") from exc
                safe.append({"type": "image_url", "image_url": {"url": url}})
            content = safe
        elif not isinstance(content, str):
            raise ValueError("Expected text content")
        validated.append({"role": msg["role"], "content": content})
    if validated[-1]["role"] != "user":
        raise ValueError("The final message must be from the user")
    return validated


FLASH_DRAFT_MIN_P = 0.45
FLASH_DRAFT_MIN_CUM_P = 0.35


def _masked_scores(logits, thinking, can_think=False):
    scores = logits.clone()
    scores[..., :2] = -torch.inf
    scores[..., 3:1000] = -torch.inf
    if thinking:
        scores[..., 35] = logits[..., 35]
    elif can_think:
        scores[..., 34] = logits[..., 34]
    return scores


def _draft_pick_with_prob(logits, thinking=False):
    scores = _masked_scores(logits, thinking)
    max_val, idx = scores.max(0)
    lse = torch.logsumexp(scores, dim=0)
    pair = torch.stack((idx.float(), torch.exp(max_val - lse))).tolist()
    return int(pair[0]), float(pair[1])


def sample(logits, temperature, top_p, min_p=0.005, thinking=False, can_think=False):
    # Results always come from the target distribution. The draft can only save a forward pass.
    scores = _masked_scores(logits, thinking, can_think)
    if temperature == 0:
        return int(scores.argmax().item())
    if temperature < torch.finfo(scores.dtype).eps:
        # Keep tied maxima at zero even when the divisor underflows in FP32.
        scores = (scores.double() - scores.max()) / max(temperature, torch.finfo(torch.float64).tiny)
    elif temperature != 1:
        scores.div_(temperature)
    probs = scores.softmax(-1, dtype=logits.dtype)
    if min_p:
        probs.masked_fill_(probs < probs.max() * min_p, 0.0)
    if top_p < 1.0:
        values, ids = probs.sort(descending=True)
        # Compare the previous cumulative mass directly. Always keep the first token.
        cdf = values.cumsum(0, dtype=torch.float64)
        values[1:].masked_fill_(cdf[:-1] >= top_p * cdf[-1], 0.0)
        return int(ids[torch.multinomial(values, 1)].item())
    # multinomial accepts unnormalized weights after min-p filtering.
    return int(torch.multinomial(probs, 1).item())


def prepare(model, body, settings):
    depth = body.get("mtp_depth", settings.get("mtp_depth", 3) if settings["mtp"] else 0)
    if type(depth) is not int or not 0 <= depth <= 3:
        raise ValueError("mtp_depth must be 0, 1, 2 or 3")
    if depth and not settings["mtp"]:
        raise ValueError("Enable MTP before requesting a positive mtp_depth")
    max_tokens = body.get("max_completion_tokens", body.get("max_tokens"))
    temp = body.get("temperature", settings["temperature"])
    top_p = body.get("top_p", settings["top_p"])
    min_p = body.get("min_p", settings["min_p"])
    effort = body.get("reasoning_effort", settings["thinking"])
    if effort not in ("off", "low", "high", "max"):
        raise ValueError("reasoning_effort must be off, low, high or max")
    if max_tokens is not None and (type(max_tokens) != int or max_tokens < 1):
        raise ValueError("max_tokens must be positive")
    if (
        type(temp) not in (float, int)
        or not 0 <= temp <= 2
        or type(top_p) not in (float, int)
        or not 0 < top_p <= 1
        or type(min_p) not in (float, int)
        or not 0 <= min_p <= 1
    ):
        raise ValueError("temperature must be in [0,2], top_p in (0,1], min_p in [0,1]")
    messages = validate_messages(body.get("messages"), settings["vision"])
    try:
        req = ChatCompletionRequest(
            messages=messages, reasoning_effort="low" if effort == "off" else effort
        )
        encoded = model.tokenizer.encode_chat_completion(req)
    except Exception as exc:
        raise ValueError(f"Invalid Mistral chat input ({type(exc).__name__})") from exc
    # Explicit empty thinking span for direct-answer chat.
    ids = list(encoded.tokens) + ([34, 35] if effort == "off" else [])
    window = settings["context"]
    if len(ids) >= window or max_tokens is not None and len(ids) + max_tokens > window:
        raise ValueError(
            f"Context limit {window}. Prompt {len(ids)}, requested output {max_tokens or 'auto'}."
        )
    return ids, encoded.images, max_tokens or window - len(ids), temp, top_p, min_p, effort, depth


def _prefill(model, ids, images, depth, limit, tile, available, append_draft, cancelled, start):
    """Keep transient tiles, checkpoints and vision features out of the decode loop."""
    stats = model.stats
    if cancelled.is_set():
        return None
    long = len(ids) > TOP
    embeddings = None if long else model.embed(ids)
    feats = None
    if images:
        if model.vision is None:
            raise ValueError("Vision is disabled")
        stats["phase"] = "vision"
        feats = encode(images[0], model.vision)
        positions = [i for i, n in enumerate(ids) if n == 10]
        if len(positions) != len(feats):
            raise ValueError("Unexpected image token count")
        if not long:
            embeddings[positions] = feats
        stats["phase"] = "prefill"
    # Never key image features by the repeated image placeholder token.
    offset, state, prior = (0, {}, None) if images else model.prefix.lookup(ids)
    stats.update(prefix_tokens=offset, prefilled=offset)
    hs = [prior] if prior is not None else []
    mtp_state = None
    if long and offset and depth and limit > 2:
        # The last prompt row needs the first generated token as its partner.
        shifted_count = min(offset, len(ids) - 1)
        for pos in range(0, shifted_count, tile):
            end = min(shifted_count, pos + tile)
            if cancelled.is_set():
                return None
            mtp_state = append_draft(model.embed(ids[pos + 1 : end + 1]), prior[pos:end], mtp_state)

    # Keep exact prompt states while they fit the prefix budget. On longer
    # requests capture a natural tile boundary without an additional SSD pass.
    cache_end = 0
    if not images and model.prefix.capacity and offset < len(ids):
        cap = model.prefix_token_limit() if hasattr(model, "prefix_token_limit") else TOP
        if available < 1.6:
            cap = min(cap, TOP)
        if len(ids) <= cap:
            cache_end = len(ids)
        elif offset < cap:
            cache_end = offset + (cap - offset) // tile * tile
    boundary = (
        checkpoint_boundary(ids, model.tokenizer.instruct_tokenizer.tokenizer, offset)
        if cache_end == len(ids) and (FLASH or len(ids) >= 96) else 0
    )
    last = prior
    for pos in range(offset, len(ids), tile):
        if cancelled.is_set():
            return None
        end = min(pos + tile, len(ids))
        if long:
            # One shifted token is sufficient for MTP priming across tile boundaries.
            embed = model.embed(ids[pos : end + int(depth > 0 and limit > 2)])
            if feats is not None:
                pairs = [(n - pos, j) for j, n in enumerate(positions) if pos <= n < pos + len(embed)]
                if pairs:
                    dst, src = zip(*pairs)
                    embed[list(dst)] = feats[list(src)]
            block = embed[:end - pos]
        else:
            block = embeddings[pos:end]
        point = None
        if pos < boundary < end:
            last, snapshots = model.forward(block, state, cut=boundary - pos)
            point = snapshots[0]
            del snapshots
        else:
            last, _ = model.forward(block, state)
        if cancelled.is_set():
            return None
        if not long or end <= cache_end:
            hs.append(last)
        if end == cache_end:
            combined = torch.cat(hs) if len(hs) > 1 else hs[0]
            model.prefix.remember_prompt(ids[:end], state, combined, boundary, point, reused=offset)
            hs = [] if long else [combined]
            del combined
        elif point is not None or boundary == end:
            # A document boundary can land in the penultimate tile.
            prefix_h = torch.cat(hs)[:boundary]
            model.prefix.remember_prompt(ids[:boundary], point if point is not None else state, prefix_h)
            del prefix_h
        del point
        if long and depth and limit > 2 and len(embed) > 1:
            mtp_state = append_draft(embed[1:], last[: len(embed) - 1], mtp_state)
        stats["prefilled"] = end
        stats["prefill_tps"] = (end - offset) / max(time.perf_counter() - start, 1e-6)
    if long:
        # A view of one row can otherwise keep the final prompt tile alive.
        return state, mtp_state, last[-1:].clone(), None
    hidden = hs[0] if len(hs) == 1 else torch.cat(hs)
    replay = embeddings[1:] if depth and limit > 2 else None
    return state, mtp_state, hidden, replay


@torch.inference_mode()
def generate(model, prepared, settings, emit, cancelled, emit_reasoning=None):
    ids, images, limit, temp, top_p, min_p, effort, depth = prepared
    stats = model.stats
    start = time.perf_counter()
    stats.update({k: 0 for k in STATS if k != "cached_bytes"})
    stats.update(phase="prefill", prompt_tokens=len(ids), started=time.time())
    stats.update(
        effort=effort,
        mtp_active_depth=depth,
        depth_histogram=[0] * 4,
        accepted_by_position=[0] * 3,
        verified_by_position=[0] * 3,
    )
    tile = getattr(model, "tile", 2048) if model.cache.primed else model.chunk
    # HIP's free counter does not include idle PyTorch blocks. Budget both pools,
    # retaining slack for fragmentation, vision attention and dynamic context growth.
    free = headroom(stats)[0]
    reusable = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
    available = (free + 0.8 * reusable) / 1024**3
    model.prefix.fit(free + 0.8 * reusable, psutil.virtual_memory().available)
    stats["prefix_budget_bytes"] = model.prefix.max_bytes
    if FLASH and available < 2.4:
        tile = min(tile, 512 if available < 1.6 else 1024)
    if available < 1.6 or images:
        tile = min(tile, 768)
    elif available < 2.7:
        tile = min(tile, 2048)
    stats.update(tile=tile, free_before_request=free, reusable_before_request=reusable)
    prime_draft = getattr(model, "draft_kv", None)

    def append_draft(embedded, hidden, prev):
        if prime_draft is not None:
            return prime_draft(embedded, hidden, prev)
        return model.draft(embedded, hidden, prev)[1]

    try:
        prepared_state = _prefill(
            model, ids, images, depth, limit, tile, available, append_draft, cancelled, start
        )
    finally:
        stats["prefix_bytes"] = model.prefix.total
        try:
            torch.cuda.current_stream().synchronize()
        finally:
            if hasattr(model.cache, "packed_transfer"):
                del model.cache.packed_transfer
    if prepared_state is None or cancelled.is_set():
        return "cancelled"
    state, mtp_state, h, replay = prepared_state
    del prepared_state
    offset = stats["prefix_tokens"]
    if FLASH and torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 256 << 20:
        torch.cuda.empty_cache()
    stats["prefill_seconds"] = time.perf_counter() - start
    stats.update(
        prefill_wait_s=stats["host_wait_s"],
        prefill_bytes=stats["read_bytes"],
        prefill_records=stats["reads"],
        prefill_hits=stats["cache_hits"],
        prefill_ram_hits=stats["ram_hits"],
        prefill_routes=stats["routes"],
        prefill_scratch_groups=stats["scratch_groups"],
    )
    stats["prefill_tps"] = (len(ids) - offset) / max(stats["prefill_seconds"], 1e-6)
    stats["phase"] = "decode"
    tok = model.tokenizer.instruct_tokenizer.tokenizer
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    thought_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    thinking = False

    def pick(logits):
        return sample(logits, temp, top_p, min_p, thinking, effort != "off" and not stats["generated"])

    def push(t):
        nonlocal thinking
        elapsed = time.perf_counter() - start
        generated = stats["generated"] + 1
        ttft = elapsed if generated == 1 else stats["ttft"]
        # Publish the count and both clocks together, including accepted MTP bursts.
        stats.update(generated=generated, elapsed=elapsed, ttft=ttft,
                     tps=average_tg(generated, elapsed, ttft) or 0)
        if t == 34:
            thinking = True
        elif t == 35:
            thinking = False
        if thinking and t != 34:
            stats["thinking_tokens"] += 1
            if emit_reasoning is not None and t != 2:
                piece = thought_decoder.decode(tok.id_to_byte_piece(t))
                if piece:
                    emit_reasoning(piece)
        if t == 35 and emit_reasoning is not None:
            tail = thought_decoder.decode(b"", final=True)
            if tail:
                emit_reasoning(tail)
        stats["phase"] = "thinking" if thinking else "decode"
        text = decoder.decode(
            b"" if thinking or t in (2, 34, 35) else tok.id_to_byte_piece(t),
            final=t == 2 or stats["generated"] >= limit,
        )
        if text:
            emit(text)
        return t == 2 or stats["generated"] >= limit

    if cancelled.is_set():
        return "cancelled"
    initial = model.logits(h[-1:])[0]
    if cancelled.is_set():
        return "cancelled"
    token = pick(initial)
    del initial
    if cancelled.is_set():
        return "cancelled"
    if push(token):
        return "stop" if token == 2 else "length"
    while not cancelled.is_set():
        # Keep a slot for the target's correction or bonus. The prefix through
        # 'token' is verified; drafts two and three use private tentative cursors.
        n = min(depth, limit - stats["generated"] - 1)
        guesses = []
        rows = [model.embed([token])]
        if n:
            shifted = torch.cat((replay, rows[0])) if len(h) > 1 else rows[0]
            for pos in range(0, len(h), tile):
                if cancelled.is_set():
                    return "cancelled"
                chunk = shifted[pos : pos + tile]
                hidden = h[pos : pos + tile]
                if pos + tile < len(h):
                    mtp_state = append_draft(chunk, hidden, mtp_state)
                elif prime_draft is not None and len(chunk) > 1:
                    draft, mtp_state = model.draft(chunk, hidden, mtp_state, last_only=True)
                else:
                    draft, mtp_state = model.draft(chunk, hidden, mtp_state)
            scratch_state = mtp_state
            in_thought = thinking
            cum_p = 1.0
            for j in range(n):
                if cancelled.is_set():
                    return "cancelled"
                if j:
                    draft, scratch_state = model.draft(rows[-1], draft[-1:], scratch_state)
                if getattr(model, "draft_head", None) is not None:
                    guess = model.draft_argmax(draft[-1:], in_thought)
                elif FLASH and (FLASH_DRAFT_MIN_P > 0.0 or FLASH_DRAFT_MIN_CUM_P > 0.0):
                    guess, d_prob = _draft_pick_with_prob(model.logits(draft[-1:])[0], in_thought)
                    cum_p *= d_prob
                    if d_prob < FLASH_DRAFT_MIN_P or cum_p < FLASH_DRAFT_MIN_CUM_P:
                        break
                else:
                    guess = sample(model.logits(draft[-1:])[0], 0, 1.0, 0.0, in_thought)
                guesses.append(guess)
                # The preceding row verifies EOS. Its own next-token logits are never used.
                if guess == 2:
                    break
                if cancelled.is_set():
                    return "cancelled"
                rows.append(model.embed([guess]))
                if guess == 35:
                    in_thought = False

        if cancelled.is_set():
            return "cancelled"
        stats["drafted"] += len(guesses)
        stats["depth_histogram"][len(guesses)] += 1
        stats["verify_passes"] += 1
        # One target pass, even if three candidates were proposed. Earlier
        # positions cannot attend to later candidates. No draft is emitted
        # before it agrees with a draw from the unmodified target distribution.
        verify = torch.cat(rows) if len(rows) > 1 else rows[0]
        h, checkpoints = model.forward(verify, state, checkpoint=len(rows) > 1)
        if cancelled.is_set():
            return "cancelled"
        logits = model.logits(h)
        if cancelled.is_set():
            return "cancelled"
        accepted = 0
        greedy_ids = None
        if temp == 0 and guesses:
            # Rows after a proposed thinking end are used only if it was accepted.
            scores = _masked_scores(logits, thinking)
            if thinking and 35 in guesses:
                scores[guesses.index(35) + 1 :, 35] = -torch.inf
            greedy_ids = scores.argmax(-1).tolist()
            del scores
        for j, candidate in enumerate(guesses):
            if cancelled.is_set():
                return "cancelled"
            actual = greedy_ids[j] if greedy_ids is not None else pick(logits[j])
            stats["verified_candidates"] += 1
            stats["verified_by_position"][j] += 1
            if actual != candidate:
                if candidate != 2:  # A rejected EOS left the live state at the correct row.
                    state = checkpoints[j]
                break
            accepted += 1
            stats["accepted"] += 1
            stats["accepted_by_position"][j] += 1
            stats["target_tokens"] += 1
            if push(actual):
                return "stop" if actual == 2 else "length"
        else:
            if cancelled.is_set():
                return "cancelled"
            actual = greedy_ids[accepted] if greedy_ids is not None else pick(logits[accepted])

        # First disagreement or the bonus after accepting every guess.
        token = actual
        stats["target_tokens"] += 1
        if push(token):
            return "stop" if token == 2 else "length"
        if depth and limit - stats["generated"] > 1:
            # Replay only committed hidden states into the MTP head next round,
            # replacing any speculative suffix in its paged attention cache.
            h = h[: accepted + 1]
            replay = verify[1 : accepted + 1]
        del checkpoints, logits
    return "cancelled"
