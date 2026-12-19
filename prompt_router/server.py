"""Zero-dependency stdlib HTTP server and optional FastAPI adapter."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any

from .router import PromptRouter

try:  # Optional FastAPI integration (not required at runtime)
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    FASTAPI_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised when fastapi is not installed
    FastAPI = None  # type: ignore[assignment]
    HTTPException = None  # type: ignore[assignment]
    BaseModel = object  # type: ignore[assignment,misc]
    Field = None  # type: ignore[assignment]
    FASTAPI_AVAILABLE = False


class RouterHTTPServer(ThreadingHTTPServer):
    """Threaded stdlib HTTP server holding a PromptRouter instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        router: PromptRouter | None = None,
    ) -> None:
        self.router = router or PromptRouter()
        super().__init__(server_address, RouterRequestHandler)


class RouterRequestHandler(BaseHTTPRequestHandler):
    """JSON REST API handler for prompt routing."""

    server: RouterHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Silence noisy default stderr logging during tests/CLI runs."""
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length", "0")
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc

        if length <= 0:
            raise ValueError("Request body cannot be empty.")

        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc

        if not isinstance(data, dict):
            raise ValueError("JSON payload must be an object.")
        return data

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "prefer_local": self.server.router.policy.prefer_local,
                    "baseline_model": self.server.router.baseline_model.id,
                },
            )
            return

        if path == "/models":
            self._send_json(
                HTTPStatus.OK,
                {
                    "models": [m.to_dict() for m in self.server.router.models],
                    "baseline_model": self.server.router.baseline_model.id,
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in ("/route", "/batch"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
            return

        try:
            payload = self._read_json_body()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/route":
            prompt = payload.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "'prompt' must be a non-empty string."},
                )
                return

            expected_out = payload.get("expected_output_tokens")
            max_cost = payload.get("max_cost_usd")
            prompt_id = payload.get("id")

            try:
                out_tokens = int(expected_out) if expected_out is not None else None
                cap = float(max_cost) if max_cost is not None else None
            except (TypeError, ValueError):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Invalid numeric field in request payload."},
                )
                return

            decision = self.server.router.route(
                prompt,
                expected_output_tokens=out_tokens,
                max_cost_usd=cap,
                prompt_id=str(prompt_id) if prompt_id is not None else None,
            )
            self._send_json(HTTPStatus.OK, decision.to_dict())
            return

        # /batch
        prompts = payload.get("prompts")
        if not isinstance(prompts, list) or not prompts:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "'prompts' must be a non-empty list."},
            )
            return

        max_cost = payload.get("max_cost_usd")
        try:
            cap = float(max_cost) if max_cost is not None else None
        except (TypeError, ValueError):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "'max_cost_usd' must be numeric."},
            )
            return

        summary = self.server.router.route_batch(prompts, max_cost_usd=cap)
        self._send_json(HTTPStatus.OK, summary.to_dict())


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    router: PromptRouter | None = None,
) -> RouterHTTPServer:
    """Create a configured stdlib RouterHTTPServer instance."""
    return RouterHTTPServer((host, port), router=router)


def create_fastapi_app(router: PromptRouter | None = None) -> Any:
    """Build an optional FastAPI application wrapping PromptRouter.

    Raises RuntimeError if FastAPI is not installed.
    """
    if not FASTAPI_AVAILABLE or FastAPI is None:
        raise RuntimeError(
            "FastAPI is not installed. Install optional dependencies with "
            "`pip install 'prompt-level-model-router-cli[fastapi]'` or use the "
            "built-in stdlib server via `prompt-router serve`."
        )

    active_router = router or PromptRouter()
    app = FastAPI(
        title="Prompt-Level Model Router",
        version="0.1.0",
        description="Lightweight prompt complexity router with cost-savings analytics.",
    )

    class RouteRequest(BaseModel):  # type: ignore[valid-type,misc]
        prompt: str = Field(..., min_length=1)
        expected_output_tokens: int | None = None
        max_cost_usd: float | None = None
        id: str | None = None

    class BatchRequest(BaseModel):  # type: ignore[valid-type,misc]
        prompts: list[str | dict[str, Any]] = Field(..., min_length=1)
        max_cost_usd: float | None = None

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "prefer_local": active_router.policy.prefer_local,
            "baseline_model": active_router.baseline_model.id,
        }

    @app.get("/models")
    def models() -> dict[str, Any]:
        return {
            "models": [m.to_dict() for m in active_router.models],
            "baseline_model": active_router.baseline_model.id,
        }

    @app.post("/route")
    def route_prompt(req: RouteRequest) -> dict[str, Any]:
        if not req.prompt.strip():
            raise HTTPException(status_code=400, detail="'prompt' must be non-empty.")
        decision = active_router.route(
            req.prompt,
            expected_output_tokens=req.expected_output_tokens,
            max_cost_usd=req.max_cost_usd,
            prompt_id=req.id,
        )
        return decision.to_dict()

    @app.post("/batch")
    def route_batch(req: BatchRequest) -> dict[str, Any]:
        summary = active_router.route_batch(req.prompts, max_cost_usd=req.max_cost_usd)
        return summary.to_dict()

    return app
