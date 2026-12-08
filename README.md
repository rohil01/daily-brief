# Daily Brief: AI-powered personal daily briefing

Give it a location (typed, or detected by your browser), your interests and today's calendar. It fetches live
weather and news from public APIs, decides what matters most, and writes a ~200-word brief in a tone that suits the
day. Every claim links back to its source. You can then ask follow-up questions ("What's the top news today?")
answered from the same data.

**Stack:** Python 3.12 · LangGraph · FastAPI · Pydantic · vanilla JS frontend. **LLMs:** one router over Anthropic,
OpenAI, Google Gemini and NVIDIA NIM, with automatic fallback.

## Quick start

```bash
uv sync                          # or: pip install -e . (Python 3.12+)
cp .env.example .env             # add at least one provider API key
uv run uvicorn app.main:app --reload
# open http://localhost:8000
```

Docker: `docker compose up --build` (reads `.env`, keeps Q&A threads in a volume).

Offline demo: set `MOCK_DATA=true` to use fixture weather and news (an LLM key is still needed).
Tests need no key and no network: `uv run pytest`.

## What it does

| Requirement | How |
|---|---|
| Location for weather | Typed city → Open-Meteo geocoding, or **"Use my location"** (browser geolocation → Nominatim reverse geocode) |
| Interests / news topics | Free text → the LLM writes Google News queries (`"Seattle Seahawks" when:1d`) → RSS. National top stories and local news are always added |
| Simulated calendar | Typed rows or "Load sample day" |
| ~200-word brief blending sources | `write_brief` node; a `word_count` guardrail enforces the length with one automatic rewrite |
| AI reasons about priority | `prioritize` node: the LLM ranks every item (critical / high / normal / low) with a reason, shown under **Why this order** |
| Breaking news > regular events | Rule-based breaking signals (coverage burst, recency, top stories) feed the LLM, which makes the final call |
| Bonus: tone / style | Tone **skills** (`professional`, `casual`, `concise`, `executive`). The user picks one, or "Auto" lets an LLM router choose |
| Bonus: Q&A | `/ask` answers from the saved state of that brief, with citations |

Beyond the brief: citation chips on every claim, an **AI usage panel** (model used, fallback, tokens, estimated cost,
per-step latency, retries, guardrail report), a streamed brief, pluggable guardrails, and retries with backoff.

## Architecture

```
Browser (static/index.html + app.js)
   │  POST /brief/stream (SSE) · POST /brief · POST /ask · GET /providers · GET /healthz
   ▼
FastAPI (app/api) ── request-id middleware, JSON logs, one error shape {error, detail, request_id}
   │
   ▼
LangGraph workflow (app/graph)                    checkpointer: SQLite (thread_id → full state)
   START ─ input_guard ─┬─ resolve_location ─┬─ fetch_weather ─┐
                        ├─ plan_queries ─────┴─ fetch_news ────┼─ prioritize ─ route_tone ─ write_brief ─ output_guard ─ END
                        └─ fetch_calendar ─────────────────────┘                                ▲   one rewrite on block   │
                                                                                                └───────────────────────────┘
   │ uses
   ├─ sources/     Open-Meteo, Nominatim, NWS alerts, Google News RSS: typed Pydantic outputs, retry, TTL cache
   ├─ llm/         provider router (init_chat_model) + with_retry + with_fallbacks, structured output
   ├─ guardrails/  plug-in checks, auto-discovered
   └─ skills/      tone skills as Markdown files, auto-discovered
```

**Request flow.**
1. `input_guard` checks every user-typed string (injection, length, PII).
2. Three branches run in parallel: location → weather; interests → queries → news (news waits for both location
   and queries, so it can use the user's country and city); calendar.
3. `prioritize` ranks all items.
4. `route_tone` picks the style.
5. `write_brief` streams the text.
6. `output_guard` validates it and can send it back for one rewrite.

The final state is checkpointed under a `thread_id`. `/ask` reloads that state, so its answers use exactly the data
behind the brief.

### Key technical decisions

- **LangGraph rather than one big prompt.**
  - Parallel fan-out and fan-in for the sources.
  - A typed state (Pydantic `BriefState`), with reducers for fields that parallel branches write.
  - A conditional edge for the rewrite loop.
  - A checkpointer that doubles as Q&A memory.
  - Each step is a small function you can test on its own.
- **Prioritize, then write (two LLM steps).** The ranking becomes data: you can audit it (shown in the UI), test it,
  and replace it with rules if the LLM is down. A single prompt would hide the reasoning.
- **Rules plus LLM for breaking news.** `sources/breaking.py` clusters the same story across outlets (title-token
  Jaccard) and scores it:
  - coverage burst: 3 or more outlets within 3 hours
  - published within the last 3 hours
  - appears in national top stories
  - "breaking" wording

  These signals are pure functions, unit-tested and explainable. The LLM sees them as evidence and can overrule
  them, e.g. a "BREAKING" celebrity rumour. Severe weather works the same way: thresholds on the forecast, plus
  official NWS alerts for US locations.
- **Tone as skills plus an orchestrator.** Each tone is a Markdown file with frontmatter (`when_to_use`, `max_words`).
  - On "Auto", a small LLM router picks the skill from those descriptions and the day's context (time, calendar
    load, critical items).
  - A **deterministic safety override** then switches `casual` to `professional` whenever something is critical.
  - Adding a tone means dropping in a file; the graph doesn't change.
- **Pluggable guardrails.** A guard is one function in one file, registered with `@guardrail("input", "output", ...)`.
  - Stages: `input` (user text), `source` (untrusted RSS titles), `output` (the brief), `output_stream` (each
    streamed sentence), `answer` (Q&A).
  - Guards never import each other. The runner chains fixes and stops at the first block.
  - `GUARDRAILS_DISABLED` turns guards off without deleting them.
  - Included: `input_length`, `prompt_injection`, `pii_redact`, `word_count`.
  - **Q&A scope check.** Unsafe or off-topic questions ("how to kidnap someone") are not caught by these regex
    guards. The Q&A model flags them in its structured `Answer` (`out_of_scope`), and code swaps in a fixed reply with
    no citations, logged as a `scope` block in the guard report. It lives in the Q&A step rather than as a plug-in
    because plug-in guards are plain synchronous functions with no model calls. Upgrade path: make the runner async
    and add a moderation-API or LLM-judge input guard, so a model that answers instead of flagging is still stopped.
- **Everything typed.** Pydantic models for sources, API, graph state, skill frontmatter and settings. Every
  decision-making LLM call uses structured output (`with_structured_output`). An invalid result moves on to the next
  provider; if every provider returns invalid output, the call is re-asked once with the validation error. The brief
  is the one plain-text call, so it can stream; its citations are then parsed into a `Brief` model, and invented
  citation ids are removed.
- **Retry transient errors only, with exponential backoff and full jitter** (`app/retry.py`).
  - Retried: network errors and timeouts, 408/425/429/5xx/529, provider rate-limit and overloaded errors.
    `Retry-After` is honoured.
  - Not retried: auth, bad-request and validation errors.
  - The same `is_transient` predicate drives tenacity for HTTP tools and `Runnable.with_retry` for LLMs.
  - The SDKs' own retries are off, so retries don't multiply.
- **Degrade, don't fail.** Each source catches its own failure into `state.errors`, which the brief mentions.
  `plan_queries` falls back to the raw interests. `prioritize` falls back to a rule-based ranking. `route_tone`
  falls back to `professional`. Only the final write needs a working LLM, and the provider fallback covers that.
- **Keyless public data.** Open-Meteo, Nominatim, api.weather.gov and Google News RSS need no signup, so a reviewer
  only needs an LLM key. `MOCK_DATA=true` gives deterministic fixtures.
- **Streaming that respects guardrails.**
  - Tokens are buffered by sentence, and each sentence passes the `output_stream` guards (PII masking) before it
    leaves the server.
  - Whole-text guards run at the end. If they force a rewrite, the client receives a `reset` event and the
    `final` event carries the validated brief.
- **Small production basics.**
  - Async end to end; settings validated at startup (fails fast with no usable key).
  - JSON logs with a request id; no keys or prompts are logged.
  - `/healthz`; TTL cache for fetches; Nominatim's 1 request/second limit respected.
  - Dockerfile with a non-root user, and CI running ruff and pytest.
  - LangSmith tracing turns on with env vars only.

## AI tools and why

- **LangChain `init_chat_model` as the router.** One interface covers Anthropic, OpenAI, Gemini and NVIDIA NIM, with
  tool-calling structured output on all four. Providers with a key are "available". The request (or `LLM_PROVIDER`)
  picks the primary, and the rest become ordered fallbacks.
- **Default: Claude Sonnet (Anthropic).** It is strong at instruction-following for tone and format, reliable at
  structured output, and good at the judgment calls prioritization needs: overruling noisy "breaking" signals and
  linking a wind advisory to an evening flight. Gemini Flash and GPT-4.1-mini are cheaper alternatives. NVIDIA NIM
  (Llama 3.3 70B) covers open models and self-hosting. Models are set in `.env`.
- **LangGraph** for orchestration and memory, **LangSmith** (optional) for tracing.
- **Cost per brief:** about 4 LLM calls (plan queries, prioritize, route tone, write), each a few thousand tokens
  at most. The usage panel shows the actual tokens and an estimate from `app/llm/pricing.py`, an editable price
  table, not billing data.

Development itself was AI-assisted (Claude Code) for scaffolding, tests and review. The design decisions above were
made and checked by hand.

## Scaling to real users with different preferences

1. **Stored preference profiles.** Each profile holds location(s), interests with weights, tone, delivery time,
   quiet topics and connected calendars. The request body already has this shape (`BriefInput`), so a profile store
   becomes the input.
2. **Pre-generate before the user wakes up.**
   - A scheduler puts jobs on a queue (SQS, Redis or Cloud Tasks) keyed by each user's local delivery time.
   - Stateless workers run the graph.
   - Delivery goes out by push, email or in-app.
   - Breaking items can trigger an off-cycle update.
3. **Share the expensive parts.** Many users share a few distinct inputs.
   - Cache weather by rounded lat/lon and news by query in Redis, which replaces the per-process TTL cache.
   - Cache `plan_queries` per interest string, and canonicalize interests so similar wordings share queries.
4. **Tier the models.** Use a cheap, fast model for query planning, tone routing and ranking, and a stronger model
   only for the final write. Enforce per-tenant token budgets and rate limits, and track cost per brief (the usage
   panel already computes it).
   Today `/brief`, `/brief/stream` and `/ask` have no auth or rate limit, so anyone who can reach the server can
   spend the LLM budget: fine for a local demo, but production needs auth plus per-user rate limits at the gateway.
5. **Learn preferences.** Clicks on citation chips, "less of this" and Q&A topics become per-user priority weights
   that are fed to `prioritize` as context, next to the rule-based signals.
6. **Durable state.** Use the Postgres checkpointer instead of SQLite, add retention policies for threads, and
   scale API and worker pods horizontally (both stateless).
7. **Safety at scale.** Add guardrails as plug-ins, with no graph changes:
   - an LLM-judge grounding check
   - a toxicity classifier
   - a heavier PII detector (e.g. Presidio)
   - NeMo Guardrails or Guardrails AI validators wrapped as `@guardrail` functions

   Use evals on a set of saved days to catch regressions.
8. **More sources.** Use OAuth calendars (Google, Outlook) instead of the simulated one, `.ics` import, and paid news
   APIs with licensing.

## Project layout

```
app/
  main.py            app factory, lifespan (settings, skills, checkpointer), error handlers
  config.py          pydantic-settings, fail-fast validation
  logs.py            JSON logging + request-id middleware
  retry.py           transient classifier, backoff + jitter (tools and LLMs)
  cache.py           async TTL cache
  api/               routes (SSE streaming, usage panel) + API schemas
  domain/models.py   all Pydantic models + graph state
  llm/               router, structured calls, pricing
  graph/             builder, prompts, nodes/ (one file per concern)
  sources/           geo, weather, news, breaking, calendar, fixtures/
  guardrails/        base.py + one file per guard (auto-discovered)
  skills/            loader + one .md per tone (auto-discovered)
static/              index.html, app.js, style.css
tests/               40 offline tests (scripted fake LLM, mocked HTTP)
```

**Extending:**
- New guard: add `app/guardrails/<name>.py` with `@guardrail("output") def <name>(text) -> GuardResult`.
- New tone: add `app/skills/<name>.md`.
- New provider: add one entry in `config.py`.

## Testing

`uv run pytest`: offline and deterministic. The tests cover:
- each guardrail and the runner (fix chaining, block, disable)
- retry: 503→503→200 succeeds, 404 is not retried, `Retry-After` is honoured, an LLM transient error is retried,
  and a 401 goes straight to the fallback provider
- breaking-news clustering and scoring
- skill loading and validation, and the tone safety override
- source parsing against a mocked HTTP transport
- the whole graph end to end, including a failing source, the rewrite loop, LLM-down fallbacks and the
  structured-output re-ask
- the API: `/brief`, `/brief/stream`, `/ask` on the same thread, the 422 error shapes, and PII redaction

## Limitations

- News queries use English editions only (`hl=en-<country>`).
- Nominatim is meant for light use; production would use a commercial geocoder.
- The prompt-injection guard is heuristic (regex). An LLM classifier guard is the upgrade.
- The per-process TTL cache and SQLite checkpointer are single-instance (see Scaling).
- Prices in the usage panel are estimates.
