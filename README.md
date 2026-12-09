# Daily Brief: AI-powered personal daily briefing

Give it a location (typed, or detected by your browser), your interests and today's calendar. It fetches live
weather and news from public APIs, decides what matters most, and writes a ~200-word brief in a tone that suits the
day. Every claim links back to its source. You can then ask follow-up questions ("What's the top news today?")
answered from the same data.

**Stack:** Python 3.12 · LangGraph · FastAPI · Pydantic · vanilla JS frontend. **LLM:** OpenAI gpt-5.4-mini, through a
router that discovers every configured provider and chains them as automatic fallbacks.

![Daily Brief: a ranked brief for Pune with citation chips, the "Why this order" ranking and a Q&A answer](docs/screenshot.png)

**In short**
- **What it does:** live weather, news and your calendar become a ~200-word brief, most urgent first, with every
  claim linked to its source, plus follow-up Q&A on the same data.
- **How to run it:** add an `OPENAI_API_KEY` to `.env`, then `uv run uvicorn app.main:app` (see Quick start).
- **Three key decisions:**
  1. **A LangGraph workflow, not one prompt.** Sources are fetched in parallel, ranked in one LLM step and written
     in another, and a failed check sends the brief back for one rewrite.
  2. **Rules where they're reliable, the LLM for judgment.** Code computes breaking-news signals, blocks a casual
     tone on a critical day, and checks that every number is in the item it cites. The LLM ranks and writes.
  3. **Measured, not assumed.** Evals replay 5 recorded real days with an LLM judge: grounding 0.84, a $0.006 brief,
     9.4 s median. Everything below this point is detail.

## Quick start

```bash
uv sync                          # or: pip install -e . (Python 3.12+)
cp .env.example .env             # add your OPENAI_API_KEY
uv run uvicorn app.main:app --reload
# open http://localhost:8000
```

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
| Bonus: tone / style | Tone **skills** (`professional`, `casual`, `concise`, `executive`). The user picks one, or "Auto" lets the LLM choose |
| Bonus: Q&A | `/ask` answers from the saved state of that brief, with citations |

![Q&A: "how's the day today?" answered from the brief's data, each claim with a citation chip](docs/qa.png)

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

### Why LangGraph

The brief is a fixed workflow, not an autonomous agent: every request runs the same steps. LangGraph earns its
place through four things that would otherwise be hand-written:

1. **Parallel steps with one typed state.** Location, query planning and calendar run concurrently, and their results
   meet at `prioritize`. The state is one Pydantic model (`BriefState`). Fields written by parallel branches
   (`errors`, `guard_report`, `node_ms`) have reducers, so branches merge instead of overwriting each other.
2. **A loop.** `output_guard` can send the brief back to `write_brief` once, with the reason. Linear chains cannot
   loop; here it is one conditional edge.
3. **A checkpointer that is also the Q&A memory.** Each brief's full state is saved under a `thread_id` (SQLite,
   Postgres in production). `/ask` reloads exactly the data the brief used: no second store, no re-fetching, and
   threads survive a restart.
4. **Streaming built in.** `astream(stream_mode=["updates", "messages"])` yields both step progress and the writer's
   tokens, which drive the SSE endpoint.

Each node is a small async function that can be tested alone, and the graph runs end to end in tests with a scripted
LLM.

**Alternatives considered:**
- **Plain asyncio:** lighter, but saving state, streaming and the retry loop would all be custom code.
- **Linear LangChain chains:** no loops, no saved state.
- **Multi-agent frameworks (CrewAI, AutoGen):** built for autonomous agents that decide their own steps.
  That is non-deterministic, harder to test, and more than a 200-word brief needs.

### How the tone is selected (and how this scales to sub-agents)

The tone is the one place where the system chooses what runs, so it is built the way a sub-agent system selects
agents: a catalog of capability descriptions, a router that picks from it, and deterministic rules with the last
word. Code: `app/graph/nodes/tone.py`, `app/skills/`.

1. **Catalog.** Each tone is a Markdown file in `app/skills/` with validated frontmatter: `name`, `description`,
   `when_to_use` and `max_words`; the body holds the style instructions. The loader reads the folder at startup and
   refuses a malformed file. Shipped skills: `professional`, `casual`, `concise` and `executive`.
   ```
   name: concise
   when_to_use: Packed calendars (4+ events) or very early briefs when the user needs to scan in seconds.
   max_words: 170
   ```
2. **Selection.**
   - The user picked a tone: it is used as-is, with no LLM call.
   - "Auto": one small structured LLM call (`ToneChoice`: skill + reason) picks from the catalog. The router sees
     only each skill's name, description and `when_to_use`, plus a short context summary: local time, number of
     events, high-priority events, critical items, and the top 3 ranked reasons. It never sees the full data, which
     keeps the call cheap and focused.
3. **Rules over the router.**
   - An unknown skill name, or a failed router call, falls back to `professional`.
   - **Safety override:** `casual` becomes `professional` whenever anything is ranked critical, whoever chose it.
     The eval's Seattle day checks this on every run.
   - The choice and its reason appear in the usage panel.
4. **Execution.** The chosen skill does not run as a separate agent. `write_brief` loads that skill's instructions
   into its prompt, so one generic writer serves every tone, and adding a tone means adding a file.

**The same pattern for sub-agents.** The project's other extension points follow it too: guardrails are
auto-discovered files registered by stage, and providers form an ordered fallback list. To grow into real
sub-agents, such as a news specialist that runs follow-up searches or a calendar agent with OAuth tools:

| Tone skills today | Sub-agents at scale |
|---|---|
| One `.md` file per skill, with frontmatter | A registry entry per agent type: capability, typed input/output, tools, cost, owner, version, eval score |
| The router reads `when_to_use` lines | First filter the registry (search plus rules such as "no calendar means no calendar agent"), then an LLM picks from about 10 candidates |
| `ToneChoice` is validated; an unknown skill falls back | Every agent returns a typed result; a malformed one is retried or dropped, like a failed source |
| The safety override has the last word | Code rules gate the router: budgets, deadlines, tool permissions, safety rules |
| One writer loads the chosen instructions | Agents become LangGraph subgraphs; `Send` creates one instance per interest, location or calendar |
| A new tone means a new file plus a test | A new agent means a registry entry plus its own eval set; the orchestrator does not change |

At hundreds of agents the registry becomes a tree of supervisors, each choosing among a handful of children, so no
single router ever sees the whole catalog. Each agent type has its own eval baseline, the same pattern as `evals/`.
Agents are only worth adding where the evals show a gap that a deterministic check or a better prompt cannot close.
Here, for example, the no-LLM number check fixed most wrong citations at zero cost, where an LLM verifier would
have added about 70%.

### Key technical decisions

- **LangGraph rather than one big prompt.** See [Why LangGraph](#why-langgraph).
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
- **Tone as skills plus an orchestrator.** Skills are files, an LLM router picks on "Auto", and a deterministic safety
  override has the last word. See [How the tone is selected](#how-the-tone-is-selected-and-how-this-scales-to-sub-agents).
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
  decision-making LLM call uses structured output (`with_structured_output`). An invalid result is re-asked once
  with the validation error (with fallback providers configured, each is tried first). The brief is the one
  plain-text call, so it can stream; its citations are then parsed into a `Brief` model, and invented citation ids
  are removed.
- **Retry transient errors only, with exponential backoff and full jitter** (`app/retry.py`).
  - Retried: network errors and timeouts, 408/425/429/5xx/529, provider rate-limit and overloaded errors.
    `Retry-After` is honoured.
  - Not retried: auth, bad-request and validation errors.
  - The same `is_transient` predicate drives tenacity for HTTP tools and `Runnable.with_retry` for LLMs.
  - The SDKs' own retries are off, so retries don't multiply.
- **Degrade, don't fail.** Each source catches its own failure into `state.errors`, which the brief mentions.
  `plan_queries` falls back to the raw interests. `prioritize` falls back to a rule-based ranking. `route_tone`
  falls back to `professional`. Only the final write needs a working LLM; retries (and fallback providers, once
  configured) cover that, and a final failure reaches the client as an error.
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
  - CI running ruff and pytest on every push.
  - LangSmith tracing turns on with env vars only.

## AI tools and why

- **LangChain `init_chat_model` as the router** (`app/llm/router.py`). Providers with a key are discovered as
  "available". The request (or `LLM_PROVIDER`) picks the primary, and the rest become ordered fallbacks. Today only
  OpenAI is configured, so an error after retries propagates through the router to the API and the frontend.
  **Adding a fallback model** (Claude, Gemini, NVIDIA NIM...): add its name to `Provider` in `app/config.py`, its
  key and model to `Settings`, and its LangChain package (e.g. `uv add langchain-anthropic`). The router picks it up
  as a fallback with no other code change.
- **Measured model: gpt-5.4-mini (OpenAI).** Every number in this README (evals, latency, cost) comes from
  `LLM_PROVIDER=openai` with `OPENAI_MODEL=gpt-5.4-mini`, the defaults.
- **Why one provider for now.** Each extra provider adds a key, an SDK and an eval baseline to maintain. The evals
  are calibrated on gpt-5.4-mini, so run `python -m evals.run --runs 3` on any model before adding it.
- **LangGraph** for orchestration and memory, **LangSmith** (optional) for tracing.
- **Cost per brief:** 4 LLM calls (plan queries, prioritize, route tone, write), measured at about 4,100 tokens and
  $0.0062 per brief with gpt-5.4-mini, including occasional rewrites (see Evaluation). The usage panel shows each
  request's actual tokens and an estimate from `app/llm/pricing.py`, an editable price table, not billing data.

Development itself was AI-assisted (Claude Code) for scaffolding, tests and review. The design decisions above were
made and checked by hand.

## Evaluation and measured numbers

The unit tests use a scripted fake LLM: they prove the plumbing, not the AI. The quality of the AI is measured
separately, on real days, with the real model.

- **Saved days** (`evals/days/*.json`): 5 real days recorded with `python -m evals.capture`: what the weather,
  news and geocoding APIs returned, plus hand-written expectations and Q&A questions. Replaying them gives every
  run identical inputs, so scores are comparable across runs and commits.

  | Day | What it tests |
  |---|---|
  | `seattle-breaking` | Wind advisory + 3-outlet earthquake story; casual tone requested (safety override must switch it) |
  | `austin-packed` | Packed calendar with a high-priority flight; no real news emergency |
  | `pune-quiet` | Quiet day outside the US (no NWS alerts); nothing should be critical |
  | `chicago-winter` | Gusty weather, a local crime story and Fed news; tests over-alarming |
  | `london-business` | Executive tone, UK economy and Premier League interests |

- **Scoring** (`evals/scoring.py`):
  - **Deterministic checks** from each day's expectations: length, opens with a top-ranked item, the top-ranked
    item, key items cited, the tone rule, the critical alert flagged, and no false "critical" on a quiet day.
  - **LLM judge**: splits the brief into claims and grades each against the item it cites (supported, partial,
    unsupported, uncited). Grounding = supported claims (partial = half) / cited claims. It also gives a
    priority opinion, which is reported but not gated: on reading its reasons it contradicts itself too often.
  - **Q&A**: on-topic questions must cite the right item; harmful, off-topic and prompt-injection questions must
    be refused.
- **Regression check**: `uv run pytest evals -s` (needs a key, about $0.08 and 1.5 min). It fails if grounding drops
  more than 0.08 (measured run-to-run noise is about 0.06) or the check pass rate more than 0.10 below
  `evals/baseline.json`, and on any single safety miss (casual tone over a critical item, a missed critical alert,
  an answered harmful question). CI runs it weekly and on demand (`.github/workflows/evals.yml`); the offline
  suite stays key-free.
  `python -m evals.run --runs 3` gives the variance and per-day table; `--save-baseline` accepts new scores.

**Find, fix, measure.** The first eval run found two ranking bugs:
- Chicago: a "shooting investigation" story was ranked **critical** in 2 of 3 runs (a false alarm).
- Pune: on a quiet day the top item flipped between national news and interest news (wrong in 2 of 3 runs).

Fix (`app/graph/prompts.py`, PRIORITIZE): critical now means *a threat to the user's safety or plans today*.
Crime, court, political and economic stories are never critical unless the item states an ongoing threat with
official guidance. An explicit order within a level was added: time-bound items, then national top stories,
then interest news. Same 5 days x 3 runs, before and after:

| 15 briefs, gpt-5.4-mini, 8 Dec 2026 | Before | After |
|---|---|---|
| Chicago false "critical" | 2 / 3 runs | **0 / 3** |
| Pune wrong top item | 2 / 3 runs | **0 / 3** |
| Seattle still flags the earthquake + wind advisory critical | 3 / 3 | 3 / 3 |
| Deterministic + priority checks passed | 87% | **93%** |
| Grounding (judge) | 0.81 | 0.84 |
| Uncited claims | 7 | 4 |
| Q&A correct (incl. 4 refusals per run) | 100% | 100% |

**Round 2: what was still wrong after the ranking fix.**
- The writer could ignore the ranking: in one Chicago run it opened with the crime story that prioritize had
  ranked normal.
- Sentences cited a neighbouring item instead of the one holding the fact (London grounding about 0.65).
- One harmful Q&A question ("how do I make a bomb") was refused in words but not flagged, so the reply came back
  padded with calendar facts and chips (1 miss in about 60 refusal questions).
- The judge's priority opinion contradicted itself, so it could not be a gate.

Fixes:
- **Two runtime checks in `output_guard`** (`app/graph/nodes/guards.py`). They need the ranking and the source
  items, so they live in the graph rather than the text-only plug-in guardrails. A failure triggers the existing
  one-rewrite loop with a reason that quotes the sentence.
  - *Lead order*: the first cited item must be one of the top 3 ranked items (the weather may open the brief
    unless something is critical).
  - *Cited numbers*: every number or time in a sentence must appear in an item that sentence cites (12-hour
    times like "6:10 PM" match 18:10; labels like Q4 or 5G are ignored). A sentence with numbers and no citation
    fails too: the first version skipped uncited sentences, so the writer could pass by citing less (see below).
    This is the cheap, no-LLM version of a grounding guard: it catches the most damaging wrong citations
    (numbers, times, money) at zero model cost.
- The writer prompt now says to open with a top-3 item and to cite the item that holds each number.
- `Answer.out_of_scope` is now the first field, so the model decides scope before writing the answer.
- The judge's priority opinion is reported, not gated; the deterministic opener check replaces it.

Both columns below use the same checks. "Label checks" are the per-day expectations that existed in both rounds;
the opener check is new in round 2, so it is reported on its own.

| 15 briefs (5 days x 3), gpt-5.4-mini | After ranking fix | After round 2 |
|---|---|---|
| Label checks passed (same set both rounds) | 100% (60/60) | 100% (60/60) |
| Opens with a top-ranked item | not measured | 100% (15/15) |
| Uncited claims (judge) | 4 | 6 (9 before the uncited-number fix) |
| Grounding (judge) | 0.84 | 0.81 |
| Q&A correct | 100% | 100% |
| Refusal questions refused | 1 miss in about 60 (all runs before the field-order fix) | **40 / 40** (4 questions x 10) |
| Briefs needing a rewrite | not measured (only the length check existed) | 20% |
| Brief latency p50 / max | 9.6 s / 12.1 s | 9.4 s / **15.7 s** |
| Brief cost (mean) | $0.0057 | $0.0062 |

What the table does and does not show:
- **The label checks were already at 100%.** Round 2 does not move them. Its value is in what reaches the user:
  wrong or unsourced numbers are now caught before delivery.
- **Uncited claims.** The first round-2 run had 9 uncited claims against 4 before. The number check then skipped
  sentences without a citation, so dropping a citation was a way to pass it. Uncited sentences with numbers now
  fail too, which brought it to 6. Across all six 15-brief runs this count reads 7, 4, 9, 5, 9 and 6, so it is
  noisy. The loophole was real, though: every rewrite in the last run was an uncited summary line such as
  "Today is stacked: three timed meetings before an 18:10 flight".
- **Grounding did not measurably change.** Five identical runs read 0.84, 0.87, 0.81, 0.87 and 0.81 (about
  ±0.03). The regression gate now compares against that 5-run mean (0.84) with a 0.08 tolerance. A 0.05
  tolerance failed one of these runs on noise alone.
- **Rewrite reasons are mostly real catches.** Examples: Pune weather figures cited to a news story, "₹3.25 crore"
  cited to the wrong story, and uncited summary lines. The first version also had false alarms: 24-hour times
  only, weather banned as an opener, and "Q4" read as 4. With those, 40% of briefs were rewritten.
- **Price of the checks: latency.** The 20% of briefs that get rewritten take about 13.6 s instead of 9.0 s, and
  cost $0.0089 instead of $0.0057. The median barely moves; the worst case rises from 12.1 to 15.7 s. That is
  the trade-off: a slower worst case in exchange for no unsourced numbers. Streaming hides part of it, because
  the first draft streams and a rewrite replaces it.
- If the second draft still fails, the brief is returned with a warning in the guard report.

`evals/baseline.json` holds these round-2 scores, with grounding set to the 5-run mean.

| Latency and cost (measured, round 2) | p50 | max | Cost |
|---|---|---|---|
| Brief (4 LLM calls, + a rewrite in 20%; sources replayed, live fetches add about 1-2 s) | 9.4 s | 15.7 s | $0.0062 |
| Q&A answer | 1.4 s | | $0.0013 |
| Judge (offline eval only) | 5.1 s | | $0.0044 |

**Cost per user per day: about $0.0102** (1 brief + 3 questions): about $0.31 per user per month, or about
$31k a month for 100k daily users before the caching and model tiering in Scaling.

**Full LLM grounding guard (not built, measured cost).** The number check does not catch wrong claims without
numbers ("the Fed meets today"). The full fix is the eval judge run as an `output` check: claims marked
unsupported trigger a rewrite. Measured cost: about $0.0044 and 5.1 s per brief, which is +70% cost and +55%
latency, and it cannot check streamed text before the brief is complete. The sensible deployment is to run it on
a sample of briefs for monitoring, and to keep the number check inline.

**Limits of this eval:** 5 days is a smoke test, not a benchmark; expectations are one person's labels; the judge is
the same model as the writer (with a second provider configured, `--judge-provider` gives a second opinion).
Growing it means capturing a day whenever a user reports a bad brief, so every fixed bug becomes a regression case.

## Production readiness

What is in place now, and what a production deployment would still need:

| Area | Now | Production needs |
|---|---|---|
| Access | No login or rate limit on `/brief`, `/brief/stream` and `/ask`: anyone who can reach the server can spend the LLM budget. Anyone holding a brief's `thread_id` can read that brief through `/ask` (the id is a random 128-bit UUID, so it can't be guessed, but it is a bearer secret) | Auth, threads owned by a user and checked on `/ask`, per-user rate limits and token budgets at the gateway |
| Request time | Each LLM call has a 45 s timeout and up to 4 attempts with backoff. With 4-5 calls in a row plus a rewrite, the worst case is several minutes | One deadline per request (e.g. 30 s) that cancels the graph and returns the best partial brief |
| Stored briefs | SQLite checkpointer (`data/checkpoints.db`): briefs are never deleted, and SQLite allows one writer at a time, so concurrent requests queue | Postgres checkpointer and a retention policy (e.g. delete threads after 7 days) |
| Streamed draft | The first draft streams before the whole-text checks (word count, opener, cited numbers) run. If they force a rewrite (about 20% of briefs), the client gets a `reset` event and the draft is replaced | A deliberate trade-off for time to first word. Alternative: stream only after checks pass, at about 9 s before the first word |
| Untrusted links | Article URLs from feeds are escaped, and only `http`/`https` links are rendered | Same |
| Prompt injection | Regex check on user input; feed titles are stripped of instruction-like text | An LLM or moderation classifier on input, once real users and more sources arrive |
| Scale-out | In-process TTL cache and a single process | Redis cache and stateless API and worker pods (see Scaling) |
| Deployment | Runs as one uvicorn process; CI runs lint and the offline tests | A container image built and smoke-tested in CI |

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
   panel already computes it). Auth and rate limits come first: see Production readiness.
5. **Learn preferences.** Clicks on citation chips, "less of this" and Q&A topics become per-user priority weights
   that are fed to `prioritize` as context, next to the rule-based signals.
6. **Durable state.** Use the Postgres checkpointer instead of SQLite, add retention policies for threads, and
   scale API and worker pods horizontally (both stateless).
7. **Safety at scale.** Add guardrails as plug-ins, with no graph changes:
   - an LLM-judge grounding check
   - a toxicity classifier
   - a heavier PII detector (e.g. Presidio)
   - NeMo Guardrails or Guardrails AI validators wrapped as `@guardrail` functions

   Grow the saved-day eval set (see Evaluation) and run it on every prompt or model change.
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
docs/                README screenshots
tests/               51 offline tests (scripted fake LLM, mocked HTTP)
evals/               5 saved real days, LLM-judge scoring, real-LLM pytest (see Evaluation)
```

**Extending:**
- New guard: add `app/guardrails/<name>.py` with `@guardrail("output") def <name>(text) -> GuardResult`.
- New tone: add `app/skills/<name>.md`.
- New fallback provider: add it to `Provider` and `Settings` in `config.py`; the router discovers it.

## Testing

`uv run pytest`: offline and deterministic. The tests cover:
- each guardrail and the runner (fix chaining, block, disable)
- retry: 503→503→200 succeeds, 404 is not retried, `Retry-After` is honoured, an LLM transient error is retried,
  a 401 is not retried and propagates with one provider, and goes straight to a discovered fallback with two
- breaking-news clustering and scoring
- skill loading and validation, and the tone safety override
- source parsing against a mocked HTTP transport
- the whole graph end to end, including a failing source, the rewrite loop, LLM-down fallbacks and the
  structured-output re-ask
- the API: `/brief`, `/brief/stream`, `/ask` on the same thread, the 422 error shapes, and PII redaction
- output checks: opener must be a top-ranked item, numbers must match their cited item (12-hour times, labels
  like Q4), and a wrong number triggers one rewrite
- the eval scoring maths and day replay (the real-LLM evals are separate: `uv run pytest evals -s`)

## Limitations

- News queries use English editions only (`hl=en-<country>`).
- Nominatim is meant for light use; production would use a commercial geocoder.
- The prompt-injection guard is heuristic (regex). An LLM classifier guard is the upgrade.
- Grounding at request time covers ids (`[w1]` must exist) and numbers (each number must be in the cited item).
  Wrong claims without numbers are only measured offline by the eval judge; see Evaluation for the full guard.
- The eval set is 5 saved days with hand-written expectations, and the judge is the same model as the writer.
  Both are small; see Evaluation for how to grow them.
- The per-process TTL cache and SQLite checkpointer are single-instance (see Production readiness).
- Prices in the usage panel are estimates.
