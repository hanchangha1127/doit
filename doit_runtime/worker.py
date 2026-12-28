"""One GPU worker process. Exiting the worker releases the HIP context and all weights."""

import multiprocessing as mp
import queue
import threading
import traceback

from .settings import STATS
from .metrics import Monitor


def _worker(conn, stop, args, variant):
    import signal
    import doit_dt

    if variant not in ("nano", "flash", "nano-q3", "nano-q2", "nano-q1", "flash-q3", "flash-q2", "flash-q1"):
        raise ValueError("Unrecognized model variant")
    doit_dt._variant, _, suffix = variant.partition("-q")
    doit_dt._quant_bits = int(suffix or 0)

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    stats = dict.fromkeys(STATS, 0)
    send_lock = threading.Lock()
    alive = threading.Event()
    owner = None
    monitor = Monitor(stats)

    def send(kind, value=None):
        with send_lock:
            conn.send((kind, value))

    def telemetry():
        while not alive.wait(0.3):
            try:
                send("status", stats.copy())
            except (BrokenPipeError, EOFError, OSError):
                stop.set()
                return

    threading.Thread(target=telemetry, daemon=True).start()
    try:
        from .engine import Engine
        from .generate import prepare, generate

        owner = Engine(stats, *args)
        owner.load()
        monitor.thread.start()
        stats["phase"] = "idle"
        send("status", stats.copy())
        send("ok")
        prepared = None
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                break
            try:
                if cmd == "change":
                    stats["phase"] = "configuring"
                    owner.change(payload)
                    owner.settings = payload
                    result = None
                elif cmd == "prepare":
                    stats["phase"] = "encoding"
                    prepared = prepare(owner.engine, payload, owner.settings)
                    result = True
                elif cmd == "generate":
                    if prepared is None:
                        raise RuntimeError("Missing prepared input")
                    result = generate(
                        owner.engine,
                        prepared,
                        owner.settings,
                        lambda s: send("content", s),
                        stop,
                        (lambda s: send("reasoning_content", s)) if payload else None,
                    )
                    prepared = None
                else:
                    raise ValueError("Unknown worker command")
                owner.record_memory()
                if cmd != "prepare":
                    stats["phase"] = "idle"
                send("status", stats.copy())
                send("ok", result)
            except Exception as exc:
                prepared = None
                stats["phase"] = "idle"
                if not isinstance(exc, ValueError):
                    traceback.print_exc()
                send("bad_input" if isinstance(exc, ValueError) else "error", str(exc)[:480])
    except (EOFError, BrokenPipeError):
        pass
    except BaseException as exc:
        traceback.print_exc()
        send("error", str(exc)[:480])
    finally:
        alive.set()
        monitor.stop.set()
        if owner is not None:
            owner.release()
        conn.close()


class DeviceProcess:
    def __init__(self, stats, *args, variant="nano"):
        ctx = mp.get_context("spawn")
        self.stop = ctx.Event()
        self.stats = stats
        self.conn, end = ctx.Pipe()
        self.responses = queue.Queue()
        self.proc = ctx.Process(
            name=f"doit-{variant}-gpu",
            target=_worker,
            args=(end, self.stop, args, variant),
            daemon=True,
        )
        self.proc.start()
        end.close()
        self.stats["worker_pid"] = self.proc.pid
        self.receiver = threading.Thread(target=self._receive, daemon=True)
        self.receiver.start()

    def _receive(self):
        try:
            while True:
                kind, data = self.conn.recv()
                if kind == "status":
                    if self.stats.get("phase") != "unloading":
                        self.stats.update(data)
                else:
                    self.responses.put((kind, data))
        except (EOFError, OSError):
            self.responses.put(("error", "GPU process exited"))
            if self.stats.get("phase") != "unloading":
                self.stats.update(phase="error", error="GPU process exited")

    def result(self, on_delta=None):
        while True:
            kind, data = self.responses.get()
            if kind == "ok":
                return data
            if kind == "bad_input":
                raise ValueError(data)
            if kind == "error":
                raise RuntimeError(data)
            if on_delta is not None:
                on_delta({kind: data})

    def call(self, cmd, payload, on_delta=None):
        self.conn.send((cmd, payload))
        return self.result(on_delta)

    def close(self):
        self.stop.set()
        if self.proc.is_alive():
            try:
                self.conn.send(("close", None))
            except (EOFError, OSError):
                pass
            self.proc.join(timeout=25)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(timeout=10)
        if self.proc.is_alive():
            raise RuntimeError("GPU process has not stopped")
        self.proc.join()
        self.receiver.join(timeout=3)
        self.conn.close()
        self.proc.close()
