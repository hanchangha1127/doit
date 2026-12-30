"""Local-only doit model service. No remote providers and no chat logs."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import time
import traceback
import uuid
import webbrowser

from aiohttp import web
import psutil

from doit_runtime.worker import DeviceProcess
from doit_runtime.metrics import average_tg
from doit_runtime.catalog import discover, PROFILES
from doit_runtime.settings import CONTEXTS, KV_BITS, DEFAULTS, STATS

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
    for key in ("kv_bits", "mtp_kv_bits"):
        if type(cfg[key]) is not int or cfg[key] not in KV_BITS:
            raise ValueError(f"{key} must be 16, 8 or 4")
    if type(cfg["flash_attention"]) is not bool:
        raise ValueError("flash_attention must be boolean")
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
    def __init__(
        self, folder, slots, port, policy, tile=4096, expert_dir=None, flash_dir=None, initial=None
    ):
        self.tile = tile
        self.catalog = discover(folder, expert_dir, flash_dir, allow_empty=True)
        if initial and initial not in self.catalog:
            raise ValueError(f"No installed DT set for {initial}")
        selected = initial or next(
            (k for k, i in self.catalog.items() if i.folder == folder), next(iter(self.catalog), None)
        )
        # The selected installation is only a suggestion until POST /api/load.
        self.installation = self.catalog.get(selected)
        self.slots, self.port, self.policy = slots, port, policy
        self.settings = dict(DEFAULTS)
        self.stats = {}
        self.reset_stats()
        self.engine = None
        self.busy = False
        self.stop = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="doit-gpu")
        self.created = int(time.time())
        self.task = None

    def load(self):
        runner = DeviceProcess(
            self.stats,
            self.installation.folder,
            self.installation.experts,
            self.slots,
            self.policy,
            self.tile,
            self.settings,
            variant=PROFILES[self.installation.id][0],
        )
        try:
            runner.result()
        except BaseException:
            runner.close()
            self.stats.update(worker_pid=None)
            raise
        self.engine = runner
        self.stop = runner.stop

    def change(self, new):
        self.engine.call("change", new)

    def release(self):
        self.stats["phase"] = "unloading"
        if self.engine is not None:
            self.engine.close()
        self.engine = None
        self.stop = None
        # Report an empty device only after the OS has reaped this exact process.
        self.reset_stats()

    def reset_stats(self):
        self.stats.clear()
        self.stats.update(dict.fromkeys(STATS, 0))
        self.stats.update(
            phase="unloaded",
            error=None,
            load_pct=0,
            worker_pid=None,
            mtp_loaded=False,
            vision_loaded=False,
            core_loaded=False,
            gpu_allocated=0,
            gpu_reserved=0,
            ram_slots=0,
            preloaded=0,
            prefix_bytes=0,
            prefix_budget_bytes=0,
            policy=self.policy,
            mtp_resident=0,
            mtp_pinned=False,
            shared_used=0,
            dedicated_used=0,
            gpu_busy=None,
        )

    def loaded(self):
        return (
            self.engine is not None
            and self.stats["phase"] != "unloading"
            and self.engine.proc.is_alive()
        )

    async def execute(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self.executor, fn, *args)

    async def boot(self):
        self.busy = True
        self.stats.update(phase="loading", error=None, load_pct=0)
        try:
            await self.execute(self.load)
            self.stats.update(phase="idle")
            print(f"{self.installation.label} DT ready", flush=True)
        except Exception as exc:
            traceback.print_exc()
            self.stats.update(phase="error", error=str(exc)[:500])
        finally:
            self.busy = False

    async def cleanup(self, app):
        if self.stop is not None:
            self.stop.set()
        if self.task:
            await self.task
        await self.execute(self.release)
        self.executor.shutdown(wait=True)

    async def status(self, request):
        vm = psutil.virtual_memory()
        data = dict(self.stats)
        data["tg_avg"] = average_tg(data["generated"], data["elapsed"], data["ttft"])
        data.update(
            mtp_depth=self.settings["mtp_depth"] if self.settings["mtp"] else 0,
            ready=self.loaded(),
            busy=self.busy,
            settings=self.settings,
            service="doit",
            model=self.installation.id if self.installation else None,
            model_label=self.installation.label if self.installation else None,
            model_size=self.installation.size if self.installation else None,
            models=[m.public() for m in self.catalog.values()],
            context=self.settings["context"],
            cpu=psutil.cpu_percent(),
            ram_total=vm.total,
            ram_available=vm.available,
            uptime=int(time.time()) - self.created,
            drive=self.installation.folder.drive if self.installation else None,
        )
        return web.json_response(data)

    async def health(self, request):
        ok = self.loaded() and self.stats["phase"] != "error"
        return web.json_response(
            {"status": "ok" if ok else self.stats["phase"],
             "model": self.installation.id if self.installation else None},
            status=200 if ok else 503,
        )

    async def models(self, request):
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": mid,
                        "active": mid == self.installation.id and self.loaded(),
                        "object": "model",
                        "created": self.created,
                        "owned_by": "doit",
                        "context_window": self.settings["context"],
                    }
                    for mid in self.catalog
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

    async def switch(self):
        try:
            if self.engine is not None:
                await self.execute(self.release)
            await self.boot()
        except Exception as exc:
            traceback.print_exc()
            self.stats.update(phase="error", error=str(exc)[:500])
            self.busy = False

    async def control(self, request):
        cmd = request.match_info["cmd"]
        if cmd == "cancel":
            if self.stop is not None:
                self.stop.set()
            return web.json_response({"ok": True})
        if self.busy:
            return error("Engine busy", 409)
        if cmd == "load":
            if not self.catalog:
                return error("Install a complete DT model and restart doit.", 404)
            body = await request.json()
            if not isinstance(body, dict):
                return error("Expected a JSON object")
            name = body.get("model", self.installation.id)
            if not isinstance(name, str) or name not in self.catalog:
                return error("Unknown model. See /v1/models", 404)
            if self.busy:
                return error("Engine busy", 409)
            if self.loaded() and name == self.installation.id:
                return web.json_response({"ok": True, "model": name})
            self.busy = True
            self.stats.update(phase="unloading" if self.engine else "loading", error=None)
            self.installation = self.catalog[name]
            self.task = asyncio.create_task(self.switch())
            return web.json_response({"ok": True, "model": name}, status=202)
        elif cmd == "unload" and self.engine is not None:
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
        if self.installation is None:
            return error("No models installed. Install a complete DT model and restart doit.", 503)
        if data.get("model", self.installation.id) != self.installation.id:
            return error(
                "Select the requested model with /api/load first. Current model: "
                + self.installation.id,
                404,
            )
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
        if not self.loaded():
            return error(f"{self.installation.label} is not loaded. See /api/status", 503)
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
        base = dict(id=rid, model=self.installation.id, created=created)

        def emit(delta):
            loop.call_soon_threadsafe(chunks.put_nowait, delta)

        def run():
            try:
                return self.engine.call("generate", include_reasoning, emit)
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
            await self.execute(self.engine.call, "prepare", data)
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
            task = loop.run_in_executor(self.executor, run)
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
                prompt_tokens=prompt, completion_tokens=generated, total_tokens=prompt + generated,
                tg_avg=average_tg(generated, self.stats["elapsed"], self.stats["ttft"]),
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


def doit_running(port):
    """Recognize a loopback instance even when /health is 503 (no model)."""
    conn = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        conn.request("GET", "/api/status")
        response = conn.getresponse()
        if response.status != 200 or response.getheader("Content-Type", "").split(";")[0] != "application/json":
            return False
        status = json.loads(response.read(64 * 1024))
        if not isinstance(status, dict):
            return False
        # Older builds expose the same catalog and settings without a service name.
        return status.get("service") == "doit" or (
            "service" not in status
            and isinstance(status.get("model"), str) and status["model"] in PROFILES
            and isinstance(status.get("models"), list)
            and isinstance(status.get("settings"), dict)
            and "mtp_depth" in status["settings"] and "ready" in status
        )
    except (OSError, HTTPException, ValueError):
        return False
    finally:
        conn.close()


def open_ui(url):
    try:
        if webbrowser.open(url):
            return
    except (OSError, webbrowser.Error):
        pass
    print(f"Open {url} in your browser.", flush=True)


def main():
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
    ap.add_argument("--model", choices=tuple(PROFILES), help="Preselect a model without loading it")
    ap.add_argument("--flash-dir", type=Path)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--open-browser", action="store_true", help="Open the UI or reuse a running doit server")
    ap.add_argument("--no-browser", dest="open_browser", action="store_false", help="Run in the terminal only")
    ap.add_argument("--settings-file", type=Path, help="Optional session settings JSON")
    args = ap.parse_args()
    if not 1 <= args.port <= 65535:
        ap.error("Choose a port from 1 to 65535")
    url = f"http://127.0.0.1:{args.port}/"
    if args.open_browser and doit_running(args.port):
        print(f"Reusing doit at {url} with its current settings.", flush=True)
        open_ui(url)
        return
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
        args.flash_dir.resolve() if args.flash_dir else None,
        args.model,
    )
    if args.settings_file:
        service.settings = options(
            json.loads(args.settings_file.read_text(encoding="utf-8-sig")), service.settings
        )

    def listening(message):
        # aiohttp calls this only after the socket has been bound successfully.
        print(message, flush=True)
        if args.open_browser:
            asyncio.get_running_loop().run_in_executor(None, open_ui, url)

    try:
        web.run_app(application(service), host="127.0.0.1", port=args.port, access_log=None, print=listening)
    except OSError as exc:
        if args.open_browser and doit_running(args.port):
            open_ui(url)
        else:
            ap.error(f"Could not start doit at {url} ({exc}). Try --port with a free port.")


if __name__ == "__main__":
    main()
