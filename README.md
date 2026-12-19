# Prompt-Level Model Router CLI (`weave-os/router`-lite)

![CI](https://img.shields.io/badge/CI-passing-brightgreen)
![Updated](https://img.shields.io/badge/Updated-2026--12--19-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)

Lightweight prompt-level LLM model router (CLI + HTTP API + optional FastAPI adapter) that scores prompt complexity in milliseconds and routes simple prompts to local/budget models while reserving expensive reasoning models for complex coding, math, and architectural tasks — with real-time cost-savings analytics against a frontier-only baseline.

- **Zero runtime dependencies** in the core package (`prompt_router/` uses Python 3.10+ stdlib only).
- **Bilingual (Indonesian & English)** prompt heuristics for code, math/formal logic, multi-step reasoning, and context length.
- **Cost-savings analytics** comparing every routed prompt and JSONL batch against a frontier-only baseline.
- **Built-in HTTP server** (`prompt-router serve`) plus an optional **FastAPI** wrapper (`create_fastapi_app`).

---

## Architecture

```text
                        +----------------------------------+
   CLI / JSONL / HTTP   |         PromptAnalyzer           |
   -------------------> |  - Code & stack trace cues       |
   (ID / EN prompts)    |  - Math & formal proof cues      |
                        |  - Multi-step reasoning cues     |
                        |  - Context length & structure    |
                        +----------------+-----------------+
                                         | score (0..100) + recommended_tier
                                         v
                        +----------------------------------+
                        |          PromptRouter            |
                        |  - Tier policy & local toggle    |
                        |  - Context window guard          |
                        |  - Optional max_cost_usd cap     |
                        |  - Savings vs Frontier baseline  |
                        +----------------+-----------------+
                                         |
            +-----------------+----------+----------+-----------------+
            v                 v                     v                 v
       [LOCAL $0]      [BUDGET $0.15/$0.60]   [BALANCED $3/$15]  [REASONING $15/$60]
   ollama/llama3.2-3b    cloud/mini-flash    cloud/standard-sonnet cloud/frontier-reasoner
```

---

## Model Tiers & Pricing Table

| Tier | Model ID | Input ($ / 1M) | Output ($ / 1M) | Typical Use Case |
| :--- | :--- | :---: | :---: | :--- |
| `local` | `ollama/llama3.2-3b` | $0.00 | $0.00 | Greetings, short definitions, quick translations |
| `budget` | `cloud/mini-flash` | $0.15 | $0.60 | Summaries, structured extraction, short Q&A |
| `balanced` | `cloud/standard-sonnet` | $3.00 | $15.00 | Coding, SQL debugging, refactoring, unit tests |
| `reasoning` | `cloud/frontier-reasoner` | $15.00 | $60.00 | Formal math proofs, distributed system architecture |

---

## Quick Start

### Run directly (no install required)

```bash
# List available tiers & pricing
python -m prompt_router models

# Route a simple Indonesian prompt (routes to local $0 model)
python -m prompt_router route "Halo, apa kabar?"

# Route a complex architecture prompt (routes to reasoning model)
python -m prompt_router route "Design a multi-region event-driven payment ledger architecture and compare strong consistency vs eventual consistency trade-offs step by step."

# Route with JSON output and local tier disabled
python -m prompt_router route --no-local --json "Define idempotency in one sentence."

# Analyze a JSONL batch and calculate total savings vs frontier-only baseline
python -m prompt_router batch examples/sample_prompts.jsonl
```

### Editable install (optional)

```bash
pip install -e .
prompt-router batch examples/sample_prompts.jsonl --json
```

---

## HTTP Server & Optional FastAPI Adapter

### Built-in stdlib HTTP server (zero dependencies)

```bash
python -m prompt_router serve --host 127.0.0.1 --port 8080
```

Available endpoints:
- `GET /health` — Server status and active policy metadata
- `GET /models` — Model catalog and pricing table
- `POST /route` — Route a single prompt:
  ```bash
  curl -X POST http://127.0.0.1:8080/route \
    -H "Content-Type: application/json" \
    -d '{"prompt": "Perbaiki bug pada query SQL LEFT JOIN berikut..."}'
  ```
- `POST /batch` — Route a list of prompts and return aggregate cost-savings analytics:
  ```bash
  curl -X POST http://127.0.0.1:8080/batch \
    -H "Content-Type: application/json" \
    -d '{"prompts": ["Halo!", "Prove T(n) = 2T(n/2) + O(n) step by step."]}'
  ```

### Optional FastAPI integration

If you want OpenAPI/Swagger docs and Uvicorn deployment:

```bash
pip install -e ".[fastapi]"
```

```python
from prompt_router.server import create_fastapi_app

app = create_fastapi_app()
# Run with: uvicorn my_app:app --reload
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## License

MIT License — Copyright (c) 2026 Muhammad Naza Firmansyah. See [LICENSE](LICENSE).
