"""Local-only doit Nano service. No remote providers and no chat logs."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import threading
import time
import traceback
import uuid

from aiohttp import web
import psutil
import torch

from doit_runtime.model import Nano
from doit_runtime.context import CONTEXTS
from doit_runtime.metrics import Monitor
from doit_runtime.memory import headroom
from doit_runtime.generate import DEFAULTS, MODEL_ID, generate, prepare, STATS

ROOT = Path(__file__).resolve().parent
DEFAULT_FOLDER = ROOT.parent / "NemoChonk-Nano-95B-A7B-Preview-DT-Native"
WEB = ROOT / "web"


def error(text, status=400):
    return web.json_response(
        {
            "error": {
                "message": str(text),
                "type": "invalid_request_error" if status < 500 else "server_error",
                "code": status,
            }
        },
        status=status,
    )


def options(requested, current):
    if not isinstance(requested, dict) or not requested.keys() <= DEFAULTS.keys():
        raise ValueError("Invalid settings")
    cfg = {**current, **requested}
    if type(cfg["mtp"]) is not bool or type(cfg["vision"]) is not bool:
        raise ValueError("mtp and vision must be boolean")
    if type(cfg["mtp_depth"]) is not int or not 1 <= cfg["mtp_depth"] <= 3:
        raise ValueError("mtp_depth must be 1, 2 or 3")
    if type(cfg["context"]) is not int or cfg["context"] not in CONTEXTS:
        raise ValueError("Invalid context window")
    if cfg["thinking"] not in ("off", "low", "high", "max"):
        raise ValueError("Invalid thinking effort")
    if (
        not all(type(cfg[k]) in (float, int) and 0 <= cfg[k] <= 1 for k in ("top_p", "min_p"))
        or not cfg["top_p"]
    ):
        raise ValueError("Invalid sampling settings")
    if type(cfg["temperature"]) not in (float, int) or not 0 <= cfg["temperature"] <= 2:
        raise ValueError("temperature must be in [0,2]")
    return cfg


class Service:
    def __init__(self, folder, slots, port, policy, tile=4096, expert_dir=None):
        self.tile = tile
        self.expert_dir = expert_dir or folder
        self.folder, self.slots, self.port, self.policy = folder, slots, port, policy
        self.settings = dict(DEFAULTS)
        self.stats = dict.fromkeys(STATS, 0)
        self.stats.update(phase="loading", load_pct=0, error=None, gpu="", policy=policy)
        self.engine = None
        self.busy = False
        self.stop = threading.Event()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="doit-gpu")
        self.created = int(time.time())
        self.task = None
        self.monitor = Monitor(self.stats)

    def record_memory(self):
        if torch.cuda.is_available():
            self.stats.update(
                gpu_allocated=torch.cuda.memory_allocated(), gpu_reserved=torch.cuda.memory_reserved()
            )

    @torch.inference_mode()
    def load(self):
        torch.set_num_threads(max(1, min(6, psutil.cpu_count(logical=False) or 4)))
        print("Loading Nano core and compiling GPU kernels...", flush=True)
        print(f"Expert source: {self.expert_dir / 'nano-experts.dt'}", flush=True)
        self.stats["expert_drive"] = self.expert_dir.anchor.rstrip("/\\") or "/"
        model = Nano(self.folder, self.stats, self.slots or 128, expert_dir=self.expert_dir)
        model.tile = self.tile
        try:
            model.options(self.settings["mtp"], self.settings["vision"])
            model.cache.policy = self.policy
            model.cache.warm(self.settings["mtp"], self.settings["vision"], self.slots or None)
            model.chunk = min(12, min(model.cache.bank_sizes.values()) // 10)
        except BaseException:
            model.cache.close()
            raise
        self.engine = model
        self.record_memory()

    @torch.inference_mode()
    def change(self, new):
        if self.engine.cache.primed != (new["mtp"], new["vision"]):
            cache = self.engine.cache
            if new["mtp"] and (0, True) not in cache.bank_sizes:
                cache.reset()
            if new["vision"] and self.engine.vision is None:
                cache.reserve_host(8.3)
                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()
                if headroom(self.stats)[0] < 5.35 * 1024**3:
                    cache.reset()
            cache.primed = None
            self.engine.options(new["mtp"], new["vision"])
            torch.cuda.empty_cache()
            if not cache.banks:
                cache.warm(new["mtp"], new["vision"], self.slots or None)
                self.engine.chunk = min(12, min(cache.bank_sizes.values()) // 10)
            else:
                cache.restore_capacity(new["mtp"], new["vision"])
        torch.cuda.empty_cache()
        self.record_memory()

    def release(self):
        if self.engine is not None:
            torch.cuda.synchronize()
            self.engine.cache.close()
            self.engine = None
            gc.collect()
            torch.cuda.empty_cache()
        self.stats.update(
            mtp_loaded=False,
            vision_loaded=False,
            cached_bytes=0,
            load_pct=0,
            ram_slots=0,
            preloaded=0,
            prefix_bytes=0,
        )
        self.record_memory()

    async def execute(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self.executor, fn, *args)

    async def boot(self):
        self.busy = True
        self.stats.update(phase="loading", error=None, load_pct=0)
        try:
            await self.execute(self.load)
            self.stats.update(phase="idle")
            print("Nano DT ready", flush=True)
        except Exception as exc:
            traceback.print_exc()
            self.stats.update(phase="error", error=str(exc)[:500])
        finally:
            self.busy = False

    async def startup(self, app):
        await self.boot()
        if self.engine is None:
            raise RuntimeError(self.stats["error"])
        self.monitor.thread.start()

    async def cleanup(self, app):
        self.monitor.stop.set()
        self.stop.set()
        if self.task:
            await self.task
        await self.execute(self.release)
        self.executor.shutdown(wait=True)

    async def status(self, request):
        vm = psutil.virtual_memory()
        data = dict(self.stats)
        data.update(
            mtp_depth=self.settings["mtp_depth"] if self.settings["mtp"] else 0,
            ready=self.engine is not None,
            busy=self.busy,
            settings=self.settings,
            model=MODEL_ID,
            context=self.settings["context"],
            cpu=psutil.cpu_percent(),
            ram_total=vm.total,
            ram_available=vm.available,
            uptime=int(time.time()) - self.created,
            drive=self.folder.drive,
        )
        return web.json_response(data)

    async def health(self, request):
        ok = self.engine is not None and self.stats["phase"] != "error"
        return web.json_response(
            {"status": "ok" if ok else self.stats["phase"], "model": MODEL_ID},
            status=200 if ok else 503,
        )

    async def models(self, request):
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": MODEL_ID,
                        "object": "model",
                        "created": self.created,
                        "owned_by": "doit",
                        "context_window": self.settings["context"],
                    }
                ],
            }
        )

    async def settings_api(self, request):
        if self.busy:
            return error("Engine busy", 409)
        cfg = options(await request.json(), self.settings)
        if self.busy:
            return error("Engine busy", 409)
        self.busy = True
        try:
            if self.engine:
                self.stats["phase"] = "configuring"
                try:
                    await self.execute(self.change, cfg)
                except Exception:
                    await self.execute(self.change, self.settings)
                    raise
            self.settings = cfg
            return web.json_response(self.settings)
        finally:
            if self.engine:
                self.stats["phase"] = "idle"
            self.busy = False

    async def control(self, request):
        cmd = request.match_info["cmd"]
        if cmd == "cancel":
            self.stop.set()
            return web.json_response({"ok": True})
        if self.busy:
            return error("Engine busy", 409)
        if cmd == "load" and self.engine is None:
            self.busy = True
            self.task = asyncio.create_task(self.boot())
        elif cmd == "unload" and self.engine:
            self.busy = True
            try:
                await self.execute(self.release)
                self.stats.update(phase="unloaded", error=None)
            finally:
                self.busy = False
        return web.json_response({"ok": True})

    async def chat(self, request):
        data = await request.json()
        if not isinstance(data, dict):
            return error("Expected a JSON object")
        if data.get("model", MODEL_ID) != MODEL_ID:
            return error("Unknown model. Use " + MODEL_ID, 404)
        if data.get("n", 1) != 1 or data.get("tools") or data.get("stop") or data.get("logprobs"):
            return error("Only a single plain chat completion is supported")
        if not isinstance(data.get("stream_options", {}), dict):
            return error("stream_options must be an object")
        stream = data.get("stream", False)
        include_reasoning = data.get("include_reasoning", False)
        if not isinstance(include_reasoning, bool) or (include_reasoning and not stream):
            return error("include_reasoning requires streaming")
        if not isinstance(stream, bool):
            return error("stream must be boolean")
        if self.engine is None:
            return error("Nano is not loaded. See /api/status", 503)
        if self.busy:
            return error("One session at a time. Retry after the current request.", 429)
        self.busy = True
        self.stop.clear()
        self.stats.update(phase="encoding", error=None)
        resp = None
        task = None
        loop = asyncio.get_running_loop()
        chunks = asyncio.Queue()
        rid = "chatcmpl-" + uuid.uuid4().hex
        created = int(time.time())
        base = dict(id=rid, model=MODEL_ID, created=created)

        def emit(text):
            loop.call_soon_threadsafe(chunks.put_nowait, {"content": text})

        def emit_reasoning(text):
            loop.call_soon_threadsafe(chunks.put_nowait, {"reasoning_content": text})

        def run(prepared):
            try:
                return generate(
                    self.engine,
                    prepared,
                    self.settings,
                    emit,
                    self.stop,
                    emit_reasoning if include_reasoning else None,
                )
            finally:
                loop.call_soon_threadsafe(chunks.put_nowait, None)

        async def send(payload):
            raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            await resp.write(("data: " + raw + "\n\n").encode())

        def chunk(delta, finish=None):
            return dict(
                base,
                object="chat.completion.chunk",
                choices=[dict(index=0, delta=delta, finish_reason=finish)],
            )

        try:
            prepared = await self.execute(prepare, self.engine, data, self.settings)
            if stream:
                resp = web.StreamResponse(
                    headers={
                        "Content-Type": "text/event-stream; charset=utf-8",
                        "Cache-Control": "no-cache",
                        "X-Accel-Buffering": "no",
                    }
                )
                await resp.prepare(request)
                await send(chunk({"role": "assistant", "content": ""}))
            task = loop.run_in_executor(self.executor, run, prepared)
            content = []
            while True:
                try:
                    text = await asyncio.wait_for(chunks.get(), timeout=5)
                except asyncio.TimeoutError:
                    if request.transport is None or request.transport.is_closing():
                        self.stop.set()
                    elif stream:
                        await resp.write(b": prefill\n\n")
                    continue
                if text is None:
                    break
                if stream:
                    await send(chunk(text))
                else:
                    content.append(text["content"])
            finish = await task
            if finish == "cancelled":
                finish = "stop"
            prompt, generated = self.stats["prompt_tokens"], self.stats["generated"]
            usage = dict(
                prompt_tokens=prompt, completion_tokens=generated, total_tokens=prompt + generated
            )
            if stream:
                await send(chunk({}, finish))
                if (data.get("stream_options") or {}).get("include_usage"):
                    await send(dict(base, object="chat.completion.chunk", choices=[], usage=usage))
                await resp.write(b"data: [DONE]\n\n")
                return resp
            return web.json_response(
                dict(
                    base,
                    object="chat.completion",
                    usage=usage,
                    choices=[
                        dict(
                            index=0,
                            finish_reason=finish,
                            message=dict(role="assistant", content="".join(content)),
                        )
                    ],
                )
            )
        except (ConnectionError, asyncio.CancelledError):
            self.stop.set()
            raise
        except Exception as exc:
            if not isinstance(exc, ValueError):
                traceback.print_exc()
            msg = str(exc)[:360]
            self.stats["error"] = msg
            if resp is not None and resp.prepared:
                await send({"error": {"message": msg}})
                await resp.write(b"data: [DONE]\n\n")
                return resp
            return error(msg, 400 if isinstance(exc, ValueError) else 500)
        finally:
            if task is not None and not task.done():
                self.stop.set()
                try:
                    await asyncio.shield(task)
                except Exception:
                    pass
            await self.execute(self.record_memory)
            self.stats["phase"] = "idle"
            self.busy = False


def application(service):
    origins = {f"http://{h}:{service.port}" for h in ("127.0.0.1", "localhost")}

    @web.middleware
    async def local(request, handler):
        if (
            "http://" + request.host not in origins
            or request.headers.get("Origin", next(iter(origins))) not in origins
        ):
            return error("Loopback requests only", 403)
        if request.method == "POST" and request.content_type != "application/json":
            return error("Expected application/json", 415)
        try:
            return await handler(request)
        except (ValueError, UnicodeError):
            return error("Invalid settings or JSON")
        except web.HTTPException:
            raise
        except Exception as exc:
            traceback.print_exc()
            return error(str(exc)[:360], 500)

    app = web.Application(middlewares=[local], client_max_size=32 * 1024**2)
    app.on_startup.append(service.startup)
    app.on_cleanup.append(service.cleanup)
    for path, file in (
        ("/", WEB / "index.html"),
        ("/chat", WEB / "index.html"),
        ("/monitor", WEB / "index.html"),
        ("/app.js", WEB / "app.js"),
        ("/style.css", WEB / "style.css"),
        ("/doit.png", ROOT / "docs" / "assets" / "doit.png"),
    ):

        async def send_file(request, file=file):
            return web.FileResponse(
                file,
                headers={
                    "Cache-Control": "no-cache",
                    "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'",
                },
            )

        app.router.add_get(path, send_file)
    app.router.add_get("/api/status", service.status)
    app.router.add_get("/health", service.health)
    app.router.add_get("/v1/models", service.models)
    app.router.add_post("/v1/chat/completions", service.chat)
    app.router.add_post("/api/settings", service.settings_api)
    app.router.add_post("/api/{cmd:cancel|load|unload}", service.control)
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_FOLDER)
    ap.add_argument(
        "--expert-dir", type=Path, help="Directory containing a verified copy of nano-experts.dt"
    )
    ap.add_argument(
        "--slots", type=int, choices=[0, *range(20, 513)], metavar="0 or 20..512", default=0
    )
    ap.add_argument(
        "--policy",
        choices=["adaptive", "slow", "lru", "fifo", "freq", "recent", "balanced", "fast"],
        default="adaptive",
    )
    ap.add_argument(
        "--prefill-chunk",
        type=int,
        choices=(64, 128, 192, 256, 512, 768, 1024, 1536, 2048, 4096),
        default=4096,
    )
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--settings-file", type=Path, help="Optional session settings JSON")
    args = ap.parse_args()
    local = ROOT / ".runtime" / "local.json"
    if not args.expert_dir and local.is_file() and args.model_dir.resolve() == DEFAULT_FOLDER.resolve():
        value = json.loads(local.read_text(encoding="utf-8-sig")).get("expert_dir")
        if value:
            args.expert_dir = Path(value)
    service = Service(
        args.model_dir.resolve(),
        args.slots,
        args.port,
        args.policy,
        args.prefill_chunk,
        args.expert_dir.resolve() if args.expert_dir else None,
    )
    if args.settings_file:
        service.settings = options(
            json.loads(args.settings_file.read_text(encoding="utf-8-sig")), service.settings
        )
    app = application(service)
    web.run_app(app, host="127.0.0.1", port=args.port, access_log=None)
