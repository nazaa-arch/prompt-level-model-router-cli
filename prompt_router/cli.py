"""Command-line interface for prompt-level model routing and analytics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .router import BatchSummary, PromptRouter, RouteDecision, RoutingPolicy
from .server import create_http_server


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prompt-router",
        description=(
            "Prompt-Level Model Router CLI — route simple prompts to local/budget "
            "models and complex tasks to reasoning models with cost-savings analytics."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # route
    route_p = subparsers.add_parser("route", help="Route a single prompt.")
    route_p.add_argument(
        "prompt",
        nargs="?",
        help="Prompt text to analyze and route. Omit when using --stdin.",
    )
    route_p.add_argument(
        "--stdin",
        action="store_true",
        help="Read prompt text from standard input.",
    )
    route_p.add_argument(
        "--no-local",
        action="store_true",
        help="Disable local tier and route simple prompts to the budget cloud tier.",
    )
    route_p.add_argument(
        "--output-tokens",
        type=int,
        default=None,
        help="Override estimated output tokens for cost calculation.",
    )
    route_p.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help="Optional per-prompt USD cost cap (triggers tier downgrade if exceeded).",
    )
    route_p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output decision as JSON.",
    )

    # batch
    batch_p = subparsers.add_parser(
        "batch",
        help="Route a JSONL file of prompts and print cost-savings analytics.",
    )
    batch_p.add_argument(
        "input_file",
        type=Path,
        help="Path to a .jsonl file with {'prompt': '...'} objects or raw JSON strings.",
    )
    batch_p.add_argument(
        "--no-local",
        action="store_true",
        help="Disable local tier and route simple prompts to the budget cloud tier.",
    )
    batch_p.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help="Optional per-prompt USD cost cap.",
    )
    batch_p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output full batch report as JSON.",
    )
    batch_p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the JSON batch report.",
    )

    # models
    models_p = subparsers.add_parser(
        "models",
        help="List available model tiers and pricing table.",
    )
    models_p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Output model catalog as JSON.",
    )

    # serve
    serve_p = subparsers.add_parser(
        "serve",
        help="Start the built-in zero-dependency HTTP router API server.",
    )
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    serve_p.add_argument(
        "--no-local",
        action="store_true",
        help="Disable local tier in server routing policy.",
    )

    return parser


def _format_decision(decision: RouteDecision) -> str:
    lines = [
        f"Selected Model : {decision.selected_model.name} ({decision.selected_model.id})",
        f"Tier           : {decision.selected_model.tier.value}",
        f"Complexity     : {decision.analysis.score}/100 (lang={decision.analysis.detected_language})",
        (
            f"Tokens (est.)  : in={decision.analysis.estimated_input_tokens}, "
            f"out={decision.analysis.estimated_output_tokens}"
        ),
        (
            f"Estimated Cost : ${decision.estimated_cost_usd:.6f} "
            f"(baseline {decision.baseline_model.id}: ${decision.baseline_cost_usd:.6f})"
        ),
        f"Savings        : ${decision.savings_usd:.6f} ({decision.savings_pct:.2f}%)",
        f"Reasons        : {', '.join(decision.analysis.reasons)}",
    ]
    if decision.policy_notes:
        lines.append(f"Policy Notes   : {'; '.join(decision.policy_notes)}")
    return "\n".join(lines)


def _format_batch(summary: BatchSummary) -> str:
    tier_dist = ", ".join(f"{k}={v}" for k, v in summary.tier_counts.items())
    lines = [
        f"Total Prompts   : {summary.total_prompts}",
        f"Tier Breakdown  : {tier_dist}",
        (
            f"Tokens (est.)   : in={summary.total_input_tokens}, "
            f"out={summary.total_output_tokens}"
        ),
        f"Routed Cost     : ${summary.total_estimated_cost_usd:.6f}",
        f"Baseline Cost   : ${summary.total_baseline_cost_usd:.6f} ({summary.baseline_model_id})",
        f"Total Savings   : ${summary.total_savings_usd:.6f} ({summary.total_savings_pct:.2f}%)",
        "",
        "Per-Prompt Decisions:",
    ]
    for d in summary.decisions:
        pid = d.prompt_id or "-"
        lines.append(
            f"  [{pid}] score={d.analysis.score:3d} -> {d.selected_model.tier.value:9s} "
            f"({d.selected_model.id}) | save={d.savings_pct:6.2f}% | {d.prompt_preview}"
        )
    return "\n".join(lines)


def _load_jsonl(path: Path) -> list[str | dict[str, object]]:
    items: list[str | dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc
            if isinstance(parsed, (str, dict)):
                items.append(parsed)
            else:
                raise ValueError(
                    f"Line {line_no} must be a JSON object or string, got {type(parsed).__name__}."
                )
    return items


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning a POSIX exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "models":
        router = PromptRouter()
        if args.as_json:
            print(
                json.dumps(
                    {
                        "models": [m.to_dict() for m in router.models],
                        "baseline_model": router.baseline_model.id,
                    },
                    indent=2,
                )
            )
            return 0

        print("Tier      | Model ID                | Input $/1M | Output $/1M | Latency")
        print("-" * 76)
        for m in router.models:
            print(
                f"{m.tier.value:9s} | {m.id:23s} | "
                f"${m.input_per_1m_usd:9.2f} | ${m.output_per_1m_usd:10.2f} | "
                f"{m.avg_latency_ms}ms"
            )
        return 0

    if args.command == "route":
        prompt_text = sys.stdin.read() if args.stdin else (args.prompt or "")
        if not prompt_text.strip():
            print("Error: provide a prompt argument or pass --stdin.", file=sys.stderr)
            return 2

        policy = RoutingPolicy(
            prefer_local=not args.no_local,
            max_cost_usd=args.max_cost,
        )
        router = PromptRouter(policy=policy)
        decision = router.route(
            prompt_text,
            expected_output_tokens=args.output_tokens,
        )
        if args.as_json:
            print(json.dumps(decision.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(_format_decision(decision))
        return 0

    if args.command == "batch":
        if not args.input_file.exists():
            print(f"Error: file not found: {args.input_file}", file=sys.stderr)
            return 2
        try:
            items = _load_jsonl(args.input_file)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        policy = RoutingPolicy(
            prefer_local=not args.no_local,
            max_cost_usd=args.max_cost,
        )
        router = PromptRouter(policy=policy)
        summary = router.route_batch(items)

        if args.output is not None:
            args.output.write_text(
                json.dumps(summary.to_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        if args.as_json:
            print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(_format_batch(summary))
        return 0

    if args.command == "serve":
        policy = RoutingPolicy(prefer_local=not args.no_local)
        router = PromptRouter(policy=policy)
        server = create_http_server(host=args.host, port=args.port, router=router)
        host, port = server.server_address
        print(f"Prompt Router HTTP API listening on http://{host}:{port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server.")
        finally:
            server.server_close()
        return 0

    return 2
