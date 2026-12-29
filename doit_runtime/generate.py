"""Causal generation with up to three sequential, target-verified MTP proposals."""

import base64
import io
import time
import codecs

from PIL import Image
import torch
from doit_dt.format import FLASH
from .memory import headroom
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


def _draft_pick_with_prob(logits, thinking=False):
    scores = logits.clone()
    scores[:2] = -torch.inf
    scores[3:1000] = -torch.inf
    if thinking:
        scores[35] = logits[35]
    max_val, idx = scores.max(0)
    lse = torch.logsumexp(scores, dim=0)
    pair = torch.stack((idx.float(), torch.exp(max_val - lse))).tolist()
    return int(pair[0]), float(pair[1])


def sample(logits, temperature, top_p, min_p=0.005, thinking=False, can_think=False):
    # Results always come from the target distribution. The draft can only save a forward pass.
    scores = logits.clone()
    scores[:2] = -torch.inf
    scores[3:1000] = -torch.inf
    if thinking:
        scores[35] = logits[35]
    elif can_think:
        scores[34] = logits[34]
    if temperature == 0:
        return int(scores.argmax().item())
    probs = (scores / temperature).softmax(-1)
    if min_p:
        probs.masked_fill_(probs < probs.max() * min_p, 0.0)
        probs /= probs.sum()
    if top_p < 1.0:
        values, ids = probs.sort(descending=True)
        values[(values.cumsum(0) - values) >= top_p] = 0
        return int(ids[torch.multinomial(values, 1)].item())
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
    if FLASH and available < 2.4:
        tile = min(tile, 512 if available < 1.6 else 1024)
    if available < 1.6 or images:
        tile = min(tile, 768)
    elif available < 2.7:
        tile = min(tile, 2048)
    stats.update(tile=tile, free_before_request=free, reusable_before_request=reusable)
    long = len(ids) > 2048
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
    offset, state, prior = (0, {}, None) if images or (long and not FLASH) else model.prefix.lookup(ids)
    stats.update(prefix_tokens=offset, prefilled=offset)
    hs = [prior] if prior is not None else []
    mtp_state = None
    if long and offset and depth and limit > 2:
        # Prime the draft's shifted embeddings for the cached main-model prefix.
        for pos in range(0, offset, tile):
            end = min(offset, pos + tile)
            _, mtp_state = model.draft(model.embed(ids[pos + 1 : end + 1]), prior[pos:end], mtp_state)
    # In direct-answer mode the next request continues after [/INST], without
    # the synthetic empty thinking span. Keep both exact matching boundaries.
    boundary = (
        checkpoint_boundary(ids, model.tokenizer.instruct_tokenizer.tokenizer, offset)
        if FLASH and not images and not long
        else 0
    )
    # Anchor the first dense page at the same absolute position even when
    # the cached template precedes a very long first tile.
    split_first = long and FLASH and 0 < offset < 2048 and offset + tile > 2048
    positions_to_process = (
        [offset, *range(2048, len(ids), tile)] if split_first else range(offset, len(ids), tile)
    )
    for pos in positions_to_process:
        if cancelled.is_set():
            return "cancelled"
        if long:
            end = 2048 if split_first and pos == offset else min(pos + tile, len(ids))
            embed = model.embed(ids[pos : end + 1])
            if feats is not None:
                pairs = [(n - pos, j) for j, n in enumerate(positions) if pos <= n < pos + len(embed)]
                if pairs:
                    dst, src = zip(*pairs)
                    embed[list(dst)] = feats[list(src)]
            h, _ = model.forward(embed[: end - pos], state)
            if FLASH and not images and pos == offset and end <= 2048:
                model.prefix.remember(ids[:end], state, torch.cat([*hs, h]))
            if depth and limit > 2 and len(embed) > 1:
                _, mtp_state = model.draft(embed[1:], h[: len(embed) - 1], mtp_state)
            stats["prefilled"] = end
            stats["prefill_tps"] = (end - offset) / (time.perf_counter() - start)
            continue
        block = embeddings[pos : pos + tile]
        if pos < boundary < pos + len(block):
            h, snapshots = model.forward(block, state, cut=boundary - pos)
            model.prefix.remember(ids[:boundary], snapshots[0], torch.cat([*hs, h[: boundary - pos]]))
        else:
            h, _ = model.forward(block, state)
            if boundary and pos + len(block) == boundary:
                model.prefix.remember(ids[:boundary], state, torch.cat([*hs, h]))
        hs.append(h)
        stats["prefilled"] += len(h)
        stats["prefill_tps"] = (stats["prefilled"] - offset) / (time.perf_counter() - start)
        if not images and pos == 0 and len(ids) > tile:
            model.prefix.remember(ids[: len(h)], state, h)
    h = h[-1:] if long else torch.cat(hs)
    if not images and not long:
        model.prefix.remember(ids, state, h)
    stats["prefix_bytes"] = model.prefix.total
    torch.cuda.current_stream().synchronize()
    if hasattr(model.cache, "packed_transfer"):
        del model.cache.packed_transfer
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
    first = None
    thinking = False

    def pick(logits):
        return sample(logits, temp, top_p, min_p, thinking, effort != "off" and not stats["generated"])

    def push(t):
        nonlocal first, thinking
        now = time.perf_counter()
        stats["generated"] += 1
        stats["elapsed"] = now - start
        if first is None:
            first = now
            stats["ttft"] = now - start
        elif now > first:
            stats["tps"] = (stats["generated"] - 1) / (now - first)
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

    token = pick(model.logits(h[-1:])[0])
    if push(token):
        return "stop" if token == 2 else "length"
    shifted = model.embed([token]) if long else torch.cat([embeddings[1:], model.embed([token])])
    while not cancelled.is_set():
        # Keep a slot for the target's correction or bonus. The prefix through
        # 'token' is verified; drafts two and three use private tentative cursors.
        n = min(depth, limit - stats["generated"] - 1)
        guesses = []
        if n:
            for pos in range(0, len(h), tile):
                if cancelled.is_set():
                    return "cancelled"
                draft, mtp_state = model.draft(
                    shifted[pos : pos + tile], h[pos : pos + tile], mtp_state
                )
            scratch_state = mtp_state
            in_thought = thinking
            cum_p = 1.0
            for j in range(n):
                if cancelled.is_set():
                    return "cancelled"
                if j:
                    draft, scratch_state = model.draft(
                        model.embed([guesses[-1]]), draft[-1:], scratch_state
                    )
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
                if guess == 2:
                    break
                if guess == 35:
                    in_thought = False

        stats["drafted"] += len(guesses)
        stats["depth_histogram"][len(guesses)] += 1
        stats["verify_passes"] += 1
        # One target pass, even if three candidates were proposed. Earlier
        # positions cannot attend to later candidates. No draft is emitted
        # before it agrees with a draw from the unmodified target distribution.
        h, checkpoints = model.forward(model.embed([token, *guesses]), state, checkpoint=bool(guesses))
        logits = model.logits(h)
        accepted = 0
        greedy_ids = None
        if temp == 0 and guesses and not (effort != "off" and not stats["generated"]):
            # Batch target greedy argmax in-place into one GPU->CPU sync unless thinking ends.
            t35 = logits[:, 35].clone() if thinking else None
            logits[:, :2] = -torch.inf
            logits[:, 3:1000] = -torch.inf
            if thinking:
                logits[:, 35] = t35
            greedy_ids = logits.argmax(-1).tolist()
        for j, candidate in enumerate(guesses):
            if cancelled.is_set():
                return "cancelled"
            if greedy_ids is not None:
                actual = greedy_ids[j]
                if actual == 35:
                    logits[:, 35] = -torch.inf
                    greedy_ids = None
            else:
                actual = pick(logits[j])
            stats["verified_candidates"] += 1
            stats["verified_by_position"][j] += 1
            if actual != candidate:
                state = checkpoints[j]
                break
            accepted += 1
            stats["accepted"] += 1
            stats["accepted_by_position"][j] += 1
            stats["target_tokens"] += 1
            if push(actual):
                return "stop" if actual == 2 else "length"
        else:
            actual = greedy_ids[accepted] if greedy_ids is not None else pick(logits[accepted])

        # First disagreement or the bonus after accepting every guess.
        token = actual
        stats["target_tokens"] += 1
        if push(token):
            return "stop" if token == 2 else "length"
        if depth:
            # Replay only committed hidden states into the MTP head next round,
            # replacing any speculative suffix in its paged attention cache.
            h = h[: accepted + 1]
            shifted = model.embed([*guesses[:accepted], token])
        del checkpoints, logits
    return "cancelled"
