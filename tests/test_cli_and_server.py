"""Tests for CLI commands, stdlib HTTP server, and optional FastAPI guard."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib import error as urllib_error
from urllib import request as urllib_request

from prompt_router import cli
from prompt_router.server import FASTAPI_AVAILABLE, create_fastapi_app, create_http_server


REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_JSONL = REPO_ROOT / "examples" / "sample_prompts.jsonl"


class TestCLI(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            code = cli.main(argv)
        return code, out_buf.getvalue(), err_buf.getvalue()

    def test_models_command_json(self) -> None:
        code, stdout, stderr = self._run_cli(["models", "--json"])
        self.assertEqual(code, 0, msg=stderr)
        payload = json.loads(stdout)
        self.assertIn("models", payload)
        self.assertEqual(len(payload["models"]), 4)

    def test_route_command_json_and_text(self) -> None:
        code, stdout, _ = self._run_cli(["route", "--json", "Halo, apa kabar?"])
        self.assertEqual(code, 0)
        data = json.loads(stdout)
        self.assertEqual(data["selected_model"]["tier"], "local")
        self.assertEqual(data["savings_pct"], 100.0)

        code_txt, stdout_txt, _ = self._run_cli(["route", "Halo, apa kabar?"])
        self.assertEqual(code_txt, 0)
        self.assertIn("Selected Model", stdout_txt)
        self.assertIn("Savings", stdout_txt)

    def test_route_empty_prompt_returns_error(self) -> None:
        code, _, stderr = self._run_cli(["route", "   "])
        self.assertEqual(code, 2)
        self.assertIn("Error", stderr)

    def test_batch_command_on_sample_jsonl_and_output_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "report.json"
            code, stdout, stderr = self._run_cli(
                ["batch", str(SAMPLE_JSONL), "--json", "--output", str(out_path)]
            )
            self.assertEqual(code, 0, msg=stderr)
            report = json.loads(stdout)
            self.assertEqual(report["total_prompts"], 8)
            self.assertGreater(report["total_savings_pct"], 0.0)
            self.assertTrue(out_path.exists())
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["total_prompts"], 8)


class TestHTTPServer(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_http_server(host="127.0.0.1", port=0)
        self.host, self.port = self.server.server_address
        self.base_url = f"http://{self.host}:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _get(self, path: str) -> tuple[int, dict[str, object]]:
        with urllib_request.urlopen(f"{self.base_url}{path}", timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post(self, path: str, payload: dict[str, object]) -> tuple[int, dict[str, object]]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib_request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib_request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_health_and_models_endpoints(self) -> None:
        status, health = self._get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        status_m, models = self._get("/models")
        self.assertEqual(status_m, 200)
        self.assertEqual(len(models["models"]), 4)  # type: ignore[arg-type]

    def test_route_and_batch_endpoints(self) -> None:
        status, decision = self._post("/route", {"prompt": "Halo, apa kabar?"})
        self.assertEqual(status, 200)
        self.assertEqual(decision["selected_model"]["tier"], "local")  # type: ignore[index]

        status_b, batch = self._post(
            "/batch",
            {
                "prompts": [
                    "Halo!",
                    "Prove T(n) = 2T(n/2) + O(n) step by step and evaluate architecture trade-offs.",
                ]
            },
        )
        self.assertEqual(status_b, 200)
        self.assertEqual(batch["total_prompts"], 2)
        self.assertGreater(batch["total_savings_pct"], 0.0)  # type: ignore[operator]

    def test_bad_request_and_not_found(self) -> None:
        req = urllib_request.Request(
            f"{self.base_url}/route",
            data=json.dumps({"prompt": ""}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib_error.HTTPError) as ctx:
            urllib_request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 400)

        with self.assertRaises(urllib_error.HTTPError) as ctx404:
            urllib_request.urlopen(f"{self.base_url}/unknown", timeout=5)
        self.assertEqual(ctx404.exception.code, 404)

    def test_optional_fastapi_adapter_behavior(self) -> None:
        if FASTAPI_AVAILABLE:
            app = create_fastapi_app()
            self.assertIsNotNone(app)
        else:
            with self.assertRaises(RuntimeError):
                create_fastapi_app()


if __name__ == "__main__":
    unittest.main()
