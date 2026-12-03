# ShopHub Multi-Tenant AI Support Assistant — Design Document

## 1. Architecture Diagram

```text
Merchant Staff Client (curl / scripts/stream_client.py)
  |  HTTP JSON / SSE + Authorization: Bearer <token>
  v
+-------------------------------------------------------------------+
| Orchestrator Chat API (:8000, uvicorn --workers 1)                |
| src/orchestrator/app.py                                           |
| - authenticate_caller() -> GET /auth/me (fail closed: 401 / 403)  |
| - Thread owner check + lock (app.state.thread_locks)              |
| - Claim guard (claimed_proposals + resolved_proposal_ids)         |
|   [agent_node] <---(no pending)--- [tools_node]                   |
|      ^   |                            | (pending_proposal)        |
|      |   +--(no tools)--> END         v                           |
|      +------------------------ [approval_node] interrupt(proposal)|
+---------+----------------------+--------------------+-------------+
          | LLM Factory          | Guardrails         | TCP (:5432)
          | fake / real (OpenAI) | regex + schema     v
          | HTTP + A2A JSON-RPC 2.0                PostgreSQL 16
          | (Authorization forwarded unchanged)    (or SQLite local)
          v
+-------------------------------------------------------------------+
| Orders Sub-agent (:8002) — src/orders_agent/server.py + tools.py  |
| - AgentCard + OrdersAgentExecutor (list, lookup, refund, cancel)  |
+----------------------------------+--------------------------------+
                                   | HTTP REST (Authorization)
                                   v
+-------------------------------------------------------------------+
| Mock Store API (:8001) — src/store_api/app.py                     |
| - /auth/me | /orders | /orders/lookup (legacy 200) | /refund|/cancel
+-------------------------------------------------------------------+
```

Strict package boundaries apply: `src/orchestrator/` never imports `src/orders_agent/` or `src/store_api/`, and `src/orders_agent/` never imports `src/store_api/`.

## 2. Flow of an Approval-Gated Refund Interaction

An approval-gated refund spans **two separate HTTP user requests**:

**Request 1 — Proposal Creation (`POST /chat` or `/chat/stream`, `"Refund order 1042"`):**
1. **Fail-Closed Auth & Thread Check**: `authenticate_caller()` validates `Bearer` format via `GET /auth/me` (`401` missing/invalid; `403` when `merchant=null`). The orchestrator acquires the thread lock, checks persisted `merchant` ownership (`403` mismatch), and blocks new turns while an interrupt is pending (`409`).
2. **Model Planning**: `agent_node` prepends `SYSTEM_PROMPT` and invokes `bound_model` (only `list_orders`, `lookup_order`, `request_refund`, `request_cancel` are bound—no direct mutation tools), emitting `request_refund(order_id="1042")`.
3. **A2A Call & Guardrails**: `tools_node` reads non-persisted `auth_header` and `merchant` from `RequestContext` and calls `OrdersA2AClient.call_action("lookup_order", {"id": "1042"}, auth_header)`, resolving the Agent Card (`A2ACardResolver`) and forwarding `Authorization` via JSON-RPC 2.0 to `OrdersAgentExecutor` -> `GET /orders/lookup?id=1042`.
   - Legacy `HTTP 200 + {"status": false}` failures (missing/foreign order) map to `ok=False` (`legacy_response` preserved) so the model never claims success.
   - Before entering `OrchestratorState` or checkpoints, `sanitize_tool_result()` verifies `order["merchant"]`, redacts emails/phones (`[REDACTED_EMAIL]`, `[REDACTED_PHONE]`), and wraps injection-like `customer_note` text in `[UNTRUSTED_NOTE_NEUTRALIZED: ...]`.
4. **Interrupt**: Because `1042` is `PAID` (eligible), `tools_node` sets `pending_proposal` (`PAID -> REFUNDED`, `$149.50`) and routes to `approval_node`, which calls `interrupt(proposal)`. State is checkpointed and Request 1 returns `status: "awaiting_approval"`.

**Request 2 — Decision & Execution (`POST /chat/{thread_id}/decision` or `/decision/stream`):**
1. **Re-Auth & Idempotency Claim**: `_prepare_decision()` re-authenticates via `/auth/me`, checks thread/proposal `merchant` (`403`) and `proposal_id` (`409`), and claims the ID (`claimed_proposals` + `resolved_proposal_ids`).
2. **Resume, Staleness Check & Mutation**: `Command(resume=...)` wakes `approval_node`. Rejection records `status="rejected"` without Store API calls. Approval re-queries `lookup_order` to confirm `PAID` (failing cleanly if stale), invokes `refund_order` over A2A -> `POST /orders/refund`, records `proposal_id` in `resolved_proposal_ids`, and returns a `ToolMessage` to `agent_node` for the final answer. Streaming endpoints use `astream(..., stream_mode=["custom", "messages", "updates"])` for SSE `tool_started`, `tool_finished`, `proposal`, `token`, and `done` events.

## 3. Key Design Decisions and Trade-offs

| Decision | Trade-off & Rationale |
|---|---|
| **Separate A2A sub-agent** (`a2a-sdk`) | Adds HTTP transport and JSON-RPC serialization overhead vs. in-process calls, while enforcing tool ownership, Agent Card discovery, and process isolation. |
| **Per-request token forwarding** | Passing `auth_header` in `RequestContext` excludes credentials from checkpoints (`checkpoints`/`writes`), preventing tenant leaks/caching, while requiring auth on every call. |
| **Regex guardrails at `tools_node`** | Avoids an additional LLM round-trip and model-token cost, with only lightweight local processing overhead; deterministic for known patterns, though obfuscation could evade regex. |
| **Proposal tools + resume re-check** | Withholding direct mutation tools blocks prompt-injected writes; re-checking `lookup_order` on approval adds one read to catch external state drift before mutation. |
| **Process-local locks/claims** (`--workers 1`) | In-memory `thread_locks`/`claimed_proposals` + persisted `resolved_proposal_ids` block concurrent double-approvals and replay (`409`) without Redis; multi-worker scaling needs DB coordination. |
| **Dual checkpointer + factory LLM** | `AsyncPostgresSaver` (Docker), `AsyncSqliteSaver` (local), and `FakeShopHubChatModel` vs. `ChatOpenAI` exercise identical graph/A2A codepaths offline or with real APIs. |
| **`/health` liveness probes** | Compose checks (`/health`, `pg_isready`) verify process liveness independently; they do not prove downstream connectivity or end-to-end workflow health. |

## 4. Features Deliberately Cut and Why

- **Multi-worker locks / SQL claim table**: Kept persistence in LangGraph's checkpointer schema; mitigated by `--workers 1` (`docker-compose.yml`) and `resolved_proposal_ids`.
- **DB-backed Store API & OAuth/JWT**: Store API uses seeded in-memory orders and dev/demo `STORE_TOKEN_*` tokens per R0 to focus on isolation, guardrails, and HITL.
- **Extra LLM providers & stretch goals (`S1`–`S4`)**: Wired `ChatOpenAI` and `FakeShopHubChatModel`; cut Terraform (`S1`), metering/limits (`S2`), correlation IDs (`S3`), and routing/caching (`S4`).
- **ML guardrails, Web UI & persistent A2A `TaskStore`**: Regex sanitization needs no extra models; `scripts/stream_client.py` and `curl` show SSE; `InMemoryTaskStore` fits `streaming=False`.

## 5. Rough Cost and Latency per Turn

All verification ran in `LLM_MODE=fake` (no API key, zero token cost). Standalone end-to-end latency and live `LLM_MODE=real` runs were not independently benchmarked, so real-usage figures are analytical estimates:

- **Offline test timing (not per-request latency)**: The 59-test `pytest` suite (in-process ASGI, SQLite, `FakeShopHubChatModel`) runs in ~1.4s total—local test throughput, not production latency.
- **Per-turn call shape**: *Read turns* make `1 × /auth/me`, `2 × LLM calls`, and `1 × A2A JSON-RPC` (`1 × Store API GET`), plus cached Agent Card discovery on first call. *Approval-gated mutations* run Request 1 (`1 × /auth/me`, `1 × LLM`, `1 × A2A lookup`, checkpoint write) then Request 2 (`1 × /auth/me`, `1 × A2A lookup` re-check, `1 × A2A POST`, `1 × LLM`, checkpoint write).
- **Estimated latency (`LLM_MODE=real`, e.g., `gpt-4o-mini`)**: Dominated by two sequential remote LLM calls (typically hundreds of ms to ~1–2s depending on provider load and prompt size); local FastAPI, A2A, Store API, and PostgreSQL hops add smaller overhead.
- **Estimated token usage (`gpt-4o-mini` baseline)**: A 2-call read turn uses roughly **500–1,200 input tokens** (`SYSTEM_PROMPT`, 4 tool schemas, history, sanitized order JSON) and **~40–150 output tokens**. No dollar figure is quoted without live pricing or `S2` metering (multiply tokens by current `gpt-4o-mini` rates). Unpruned history grows input tokens and cost linearly over long threads.

## 6. What Would Be Improved With Another Week

1. **Multi-worker coordination**: Move `thread_locks` and `claimed_proposals` to PostgreSQL advisory locks or a unique claims table (or Redis) to lift `--workers 1`.
2. **Observability & cost controls (`S2` + `S3`)**: Propagate `X-Request-ID` end-to-end into PII/token-free JSON logs, meter per-turn tokens, and add per-merchant rate limits.
3. **Production auth & readiness**: Replace static demo tokens with OIDC/JWT validation (JWKS + expiry) and add `/ready` probes checking PostgreSQL, Orders Agent, and Store API.
4. **History bounding & live evals**: Add sliding-window compaction in `OrchestratorState`, benchmark real latency/cost in CI, and run `evals/run_eval.py --llm-mode real` under budget caps.

## AI Coding Assistant Disclosure

An AI coding assistant was used during implementation, test authoring, cleanup, and documentation drafting. All architecture, security boundaries, failure-handling invariants, and verification results were directly reviewed and validated against the test suite, evaluation harness, and Docker setup.
