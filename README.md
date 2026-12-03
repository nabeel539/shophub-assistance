# ShopHub Multi-Tenant AI Support Assistant

Multi-tenant AI order support assistant for merchant staff built with **Python 3.11+**, **FastAPI**, **LangGraph**, and **Google A2A JSON-RPC 2.0** (`a2a-sdk`).

- Architecture, trade-offs, cost/latency estimates, and next steps: [DESIGN.md](DESIGN.md)

---

## Model Provider & Modes

Configured via `get_chat_model()` in `src/orchestrator/llm.py` and `OrchestratorConfig` in `src/orchestrator/config.py`:

- **Fake mode (default, offline)**: `LLM_MODE=fake` uses `FakeShopHubChatModel`, a deterministic `BaseChatModel` that emits real tool calls and exercises the full `Chat API → LangGraph → A2A → Store API → Guardrails → HITL` pipeline without any API key.
- **Real mode (OpenAI)**: `LLM_MODE=real` uses `ChatOpenAI` (`langchain-openai`, default `LLM_MODEL=gpt-4o-mini`) with `OPENAI_API_KEY` from the environment or `.env`. Startup fails fast with a `ValueError` if `LLM_MODE=real` is selected without `OPENAI_API_KEY`.

---

## Option 1: Run With Docker Compose (Recommended)

Starts all four services (`store-api` on `:8001`, `postgres` `16-alpine`, `orders-agent` on `:8002`, and `orchestrator` on `:8000` with `AsyncPostgresSaver`):

```bash
cp .env.example .env
LLM_MODE=fake docker compose up --build
```

Verify containers are healthy:

```bash
docker compose ps
```

To run Docker Compose with OpenAI instead, set `LLM_MODE=real` and `OPENAI_API_KEY=<your-key>` in `.env` (never commit `.env`), then run `docker compose up --build`.

Stop and remove containers:

```bash
docker compose down
```

---

## Option 2: Run Locally Without Docker (Fake-LLM Mode)

### 1. Create the virtual environment and install dependencies

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

### 2. Start the three services in dependency order (3 terminals)

**Terminal 1 — Mock Store API (`:8001`)**:
```bash
.venv/bin/uvicorn src.store_api.app:app --env-file .env --host 127.0.0.1 --port 8001
```

**Terminal 2 — Orders A2A Sub-agent (`:8002`)**:
```bash
.venv/bin/uvicorn src.orders_agent.server:app --env-file .env --host 127.0.0.1 --port 8002
```

**Terminal 3 — Orchestrator Chat API (`:8000`, SQLite persistence, exact fake-LLM command)**:
```bash
LLM_MODE=fake .venv/bin/uvicorn src.orchestrator.app:app --env-file .env --host 127.0.0.1 --port 8000 --workers 1
```

> Single-worker note: `orchestrator` runs with `--workers 1` because per-thread `asyncio.Lock`s and active proposal claims (`app.state.claimed_proposals`) are process-local in memory.

---

## Interactive API Docs, `curl`, and SSE Streaming

- **Orchestrator Swagger UI**: `http://localhost:8000/docs` (use **Authorize** with a token from `.env.example`)
- **Store API Swagger UI**: `http://localhost:8001/docs` (use **Authorize** to inspect `/auth/me`, `/orders`, `/orders/lookup`)
- **Orders Agent Swagger UI**: `http://localhost:8002/docs` (`GET /.well-known/agent-card.json`, `GET /health`)

Load `.env` in a client terminal (`set -a; source .env; set +a`), then test SSE streaming (`tool_started`, `tool_finished`, `token`, `proposal`, `done`):

```bash
.venv/bin/python scripts/stream_client.py \
  --token "$STORE_TOKEN_MERCHANT_A" \
  --message "Which paid orders have not shipped in 3 days?"
```

---

## Run Tests (`pytest`, Offline)

`tests/conftest.py` forces `LLM_MODE=fake` and unsets `OPENAI_API_KEY`:

```bash
env -u OPENAI_API_KEY LLM_MODE=fake .venv/bin/pytest -v
```

Covers tenant isolation (`tests/test_tenant_isolation.py`), guardrails & PII redaction (`tests/test_guardrails.py`), HITL proposal/approve/reject & replay protection (`tests/test_hitl_approval.py`), A2A JSON-RPC (`tests/test_a2a_orders_agent.py`), SSE & restart persistence (`tests/test_streaming_persistence.py`), mocked upstream timeouts/500s (`tests/test_error_cases.py`), and Mock Store API contracts (`tests/test_store_api.py`).

---

## Run Evaluation Harness

Runs 5 scripted scenarios reporting per-case `[PASS]`/`[FAIL]` results:

```bash
env -u OPENAI_API_KEY LLM_MODE=fake .venv/bin/python evals/run_eval.py
```

Optional live OpenAI evaluation (requires `OPENAI_API_KEY`):

```bash
.venv/bin/python evals/run_eval.py --llm-mode real
```

---

## Security & Credentials Hygiene

- `.env` is ignored by `.gitignore`; only `.env.example` (with synthetic development/demo `STORE_TOKEN_*` and `POSTGRES_*` defaults) is committed.
- Never commit API keys or live credentials.
