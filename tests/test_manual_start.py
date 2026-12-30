"""Validate the local HTTP lifecycle without starting any GPU process."""

import asyncio
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from aiohttp.test_utils import TestClient, TestServer

import server
from doit_runtime.catalog import Installation


class ManualStartTests(unittest.IsolatedAsyncioTestCase):
    async def connect(self, empty=False):
        folder = Path("models")
        catalog = {} if empty else {
            name: Installation(name, label, size, folder, folder)
            for name, (_, label, size, _) in server.PROFILES.items()
        }
        self.worker = self.enterContext(patch.object(server, "DeviceProcess"))
        self.worker.return_value.proc.is_alive.return_value = True
        with patch.object(server, "discover", return_value=catalog):
            self.service = server.Service(
                folder, 0, 8080, "adaptive", initial=None if empty else "doit-flash-q2"
            )
        self.client = TestClient(TestServer(server.application(self.service)))
        self.addAsyncCleanup(self.client.close)
        await self.client.start_server()
        # The app checks the host against the configured loopback port.
        self.client.session.headers["Host"] = "127.0.0.1:8080"

    async def status(self):
        response = await self.client.get("/api/status")
        self.assertEqual(response.status, 200)
        return await response.json()

    async def test_startup_preselection_and_settings_do_not_launch_worker(self):
        await self.connect()
        for path in ("/", "/monitor", "/chat", "/app.js", "/style.css"):
            async with self.client.get(path) as response:
                self.assertEqual(response.status, 200)
                await response.read()
        self.assertEqual((await self.client.get("/health")).status, 503)
        data = await (await self.client.get("/v1/models")).json()
        self.assertFalse(any(m["active"] for m in data["data"]))
        self.assertEqual(len(data["data"]), 8)
        result = await self.client.post("/api/settings", json={"context": 32768})
        self.assertEqual(result.status, 200)
        self.assertEqual((await self.client.post("/v1/chat/completions", json={})).status, 503)
        self.assertEqual((await self.client.post("/api/load", json={"model": "unknown"})).status, 404)
        state = await self.status()
        self.assertEqual(state["model"], "doit-flash-q2")
        self.assertEqual(state["context"], 32768)
        self.assertEqual(state["phase"], "unloaded")
        self.assertFalse(state["ready"] or state["core_loaded"] or state["busy"])
        self.assertIsNone(state["worker_pid"])
        self.worker.assert_not_called()

    async def test_load_switch_and_unload_are_explicit(self):
        await self.connect()
        self.worker.assert_not_called()
        for i, requested in enumerate(({}, {"model": "doit-nano"}), 1):
            result = await self.client.post("/api/load", json=requested)
            self.assertEqual(result.status, 202)
            await asyncio.wait_for(self.service.task, 5)
            self.assertEqual(self.worker.call_count, i)
            self.assertEqual(self.worker.return_value.close.call_count, i - 1)
            name = requested.get("model", "doit-flash-q2")
            self.assertEqual(self.worker.call_args.kwargs["variant"], name.removeprefix("doit-"))
            self.assertEqual((await self.client.get("/health")).status, 200)
            data = await (await self.client.get("/v1/models")).json()
            self.assertEqual([m["id"] for m in data["data"] if m["active"]], [name])
        self.service.stats.update(core_loaded=True, worker_pid=1234, gpu_allocated=999)
        self.assertEqual((await self.client.post("/api/unload", json={})).status, 200)
        self.assertEqual(self.worker.return_value.close.call_count, 2)
        state = await self.status()
        self.assertFalse(state["core_loaded"] or state["ready"] or state["gpu_allocated"])
        self.assertIsNone(state["worker_pid"])
        self.assertEqual(state["phase"], "unloaded")
        self.assertEqual((await self.client.get("/health")).status, 503)

    async def test_response_and_status_report_the_whole_decode_interval(self):
        await self.connect()
        await self.client.post("/api/load", json={})
        await self.service.task

        def step(cmd, *args):
            if cmd == "generate":
                # 10 intervals in 5 s after a 7 s prompt, independent of any last sample.
                self.service.stats.update(prompt_tokens=40, generated=11, elapsed=12, ttft=7, tps=999)
                args[1]({"content": "ok"})
                return "stop"

        self.worker.return_value.call.side_effect = step
        self.assertIsNone((await self.status())["tg_avg"])
        for stream in (False, True):
            response = await self.client.post(
                "/v1/chat/completions",
                json={"messages": [], "stream": stream, "stream_options": {"include_usage": True}},
            )
            self.assertEqual(response.status, 200)
            if stream:
                lines = (await response.text()).splitlines()
                usage = next(json.loads(line[6:])["usage"] for line in lines if '"usage"' in line)
            else:
                usage = (await response.json())["usage"]
            self.assertEqual(usage["tg_avg"], 2.0)
            self.assertEqual((await self.status())["tg_avg"], 2.0)
        await self.client.post("/api/unload", json={})
        self.assertIsNone((await self.status())["tg_avg"])

    async def test_no_installed_models(self):
        await self.connect(empty=True)
        state = await self.status()
        self.assertEqual(state["models"], [])
        self.assertIsNone(state["model"])
        self.assertEqual((await self.client.get("/health")).status, 503)
        self.assertEqual((await self.client.post("/api/load", json={})).status, 404)
        self.assertEqual((await self.client.post("/v1/chat/completions", json={})).status, 503)
        self.worker.assert_not_called()


class LauncherTests(unittest.TestCase):
    def test_browser_launcher_reuses_running_service(self):
        with (
            patch.object(sys, "argv", ["server.py", "--open-browser", "--port", "8198"]),
            patch.object(server, "doit_running", return_value=True),
            patch.object(server, "Service") as create,
            patch.object(server, "open_ui") as open_ui,
        ):
            server.main()
            create.assert_not_called()
            open_ui.assert_called_once_with("http://127.0.0.1:8198/")

    def test_probe_recognizes_doit_and_rejects_unrelated_services(self):
        with patch.object(server, "HTTPConnection") as conn:
            response = Mock(status=200)
            response.getheader.return_value = "application/json; charset=utf-8"
            conn.return_value.getresponse.return_value = response
            for data, expected in [
                ({"service": "doit", "ready": False}, True),
                ({"model": "doit-nano", "settings": {"mtp_depth": 3}, "models": [], "ready": False}, True),
                ({"model": "doit-nano", "ready": True}, False),
                ({"service": "other"}, False),
                (None, False),
            ]:
                response.read.return_value = json.dumps(data).encode()
                self.assertIs(server.doit_running(8080), expected)
            response.read.return_value = b"Bad JSON"
            self.assertFalse(server.doit_running(8080))
            conn.return_value.request.side_effect = ConnectionRefusedError()
            self.assertFalse(server.doit_running(8080))
