# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-27 (`update`)

### Stable Release
- Promoted to stable `v1.0.0` release.

## [0.1.0] - 2026-12-19

### Added
- Zero-dependency Python 3.10+ core package `prompt_router`.
- Model tier catalog and pricing table (`local`, `budget`, `balanced`, `reasoning`) in `prompt_router.models`.
- Bilingual (Indonesian & English) prompt complexity analyzer detecting code, math/logic, multi-step reasoning, and context length in `prompt_router.analyzer`.
- Policy-driven `PromptRouter` with cost-savings analytics compared against a frontier-only baseline in `prompt_router.router`.
- Built-in stdlib threaded HTTP API server and optional FastAPI wrapper in `prompt_router.server`.
- Full CLI (`route`, `batch`, `models`, `serve`) in `prompt_router.cli` and `prompt-router` console entry point.
- Sample JSONL prompt dataset and unit test suite with GitHub Actions CI.
