// Daily Brief frontend: vanilla JS, no build step.
const $ = (id) => document.getElementById(id);
const state = { threadId: null, sources: {}, coords: null };

const NODE_LABELS = {
  input_guard: "Checking input", resolve_location: "Finding your location", plan_queries: "Planning news searches",
  fetch_calendar: "Reading calendar", fetch_weather: "Fetching weather", fetch_news: "Fetching news",
  prioritize: "Prioritizing", route_tone: "Choosing tone", write_brief: "Writing", output_guard: "Checking brief",
};

// ---------- rendering (escape first, then a tiny Markdown subset + citation chips) ----------
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function chip(id) {
  const kind = (state.sources[id] || {}).kind || "news";
  return `<button type="button" class="chip ${kind}" data-src="${id}" title="Show source">${id}</button>`;
}

function renderMarkdown(text) {
  const lines = esc(text).split("\n");
  let html = "", inList = false;
  for (const raw of lines) {
    let line = raw.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/\[([a-z]\d+)\]/g, (_, id) => chip(id));
    const bullet = line.match(/^\s*[-*•]\s+(.*)/);
    if (bullet) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${bullet[1]}</li>`;
      continue;
    }
    if (inList) { html += "</ul>"; inList = false; }
    if (line.trim()) html += `<p>${line}</p>`;
  }
  return html + (inList ? "</ul>" : "");
}

function showSource(id) {
  const s = state.sources[id];
  const box = $("source-box");
  if (!s) { box.hidden = true; return; }
  const link = /^https?:\/\//i.test(s.url || "") ? ` <a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">Open article ↗</a>` : "";
  box.innerHTML = `<strong>[${esc(id)}] ${esc(s.label)}</strong><br>${esc(s.detail)}${link}`;
  box.hidden = false;
}

document.addEventListener("click", (e) => {
  const btn = e.target.closest(".chip");
  if (btn) showSource(btn.dataset.src);
});

function renderFinal(data) {
  state.threadId = data.thread_id;
  state.sources = data.sources;
  $("brief").classList.remove("cursor");
  $("brief").innerHTML = renderMarkdown(data.brief);
  $("progress").textContent = "";
  $("meta").textContent = [data.location, data.tone && `tone: ${data.tone.skill}`].filter(Boolean).join(" · ");
  $("errors").innerHTML = data.errors.map((e) => `<li>${esc(e.source)}: ${esc(e.message)}</li>`).join("");
  $("ranked").innerHTML = data.ranked.map((r) =>
    `<li><span class="badge ${r.priority}">${r.priority}</span>${chip(r.id)} ${esc(r.reason)}</li>`).join("");
  renderUsage(data.usage, data.guard_report, data.tone);
  $("qa-card").hidden = false;
}

function renderUsage(u, guards, tone) {
  const cost = (c) => (c == null ? "n/a" : `$${c.toFixed(4)}`);
  const models = u.models.map((m) =>
    `<tr><td>${esc(m.model)}</td><td>${m.input_tokens}</td><td>${m.output_tokens}</td><td>${cost(m.est_cost_usd)}</td></tr>`).join("");
  const nodes = Object.entries(u.node_ms).map(([n, ms]) => `<tr><td>${esc(n)}</td><td>${ms} ms</td></tr>`).join("");
  const retries = Object.entries(u.tool_retries).map(([n, c]) => `${esc(n)} ×${c}`).join(", ") || "none";
  const guardRows = (guards || []).map((g) =>
    `<tr><td>${esc(g.guard)}</td><td>${esc(g.stage)}</td><td>${esc(g.action)}</td><td>${esc(g.reason)}</td></tr>`).join("");
  $("usage").innerHTML = `
    <p>Provider <strong>${esc(u.requested_provider)}</strong> (primary model ${esc(u.primary_model)}) ·
       fallback used: <strong>${u.fallback_used ? "yes" : "no"}</strong> · est. total ${cost(u.total_est_cost_usd)}</p>
    ${tone ? `<p>Tone <strong>${esc(tone.skill)}</strong>: ${esc(tone.reason)}</p>` : ""}
    <table><tr><th>Model</th><th>In tokens</th><th>Out tokens</th><th>Est. cost</th></tr>${models}</table>
    <table><tr><th>Step</th><th>Time</th></tr>${nodes}</table>
    <p>Tool retries: ${retries}</p>
    <table><tr><th>Guardrail</th><th>Stage</th><th>Action</th><th>Reason</th></tr>
      ${guardRows || '<tr><td colspan="4">all checks passed</td></tr>'}</table>
    <p class="hint">Costs are estimates from an editable price table.</p>`;
}

// ---------- form ----------
function addEvent(ev = {}) {
  const row = $("event-row").content.firstElementChild.cloneNode(true);
  row.querySelector(".ev-start").value = ev.start || "";
  row.querySelector(".ev-title").value = ev.title || "";
  row.querySelector(".ev-loc").value = ev.location || "";
  row.querySelector(".ev-prio").checked = ev.priority === "high";
  row.querySelector(".ev-del").onclick = () => row.remove();
  $("events").appendChild(row);
}

function readEvents() {
  return [...document.querySelectorAll("#events .event")]
    .map((r) => ({
      start: r.querySelector(".ev-start").value,
      title: r.querySelector(".ev-title").value.trim(),
      location: r.querySelector(".ev-loc").value.trim() || null,
      priority: r.querySelector(".ev-prio").checked ? "high" : "normal",
    }))
    .filter((e) => e.start && e.title);
}

function payload() {
  const body = {
    location: $("location").value.trim() || null,
    interests: $("interests").value.split(",").map((s) => s.trim()).filter(Boolean),
    events: readEvents(),
    tone: $("tone").value,
    provider: $("provider").value || null,
  };
  if (state.coords) Object.assign(body, state.coords);
  return body;
}

function errorText(body) {
  if (!body) return "Request failed.";
  if (body.error === "guardrail_blocked") return `Blocked by guardrail: ${body.detail.reason || body.detail}`;
  if (Array.isArray(body.detail)) return body.detail.map((d) => d.msg).join("; ");
  return body.detail || body.error || "Request failed.";
}

async function generate(e) {
  e.preventDefault();
  $("form-error").textContent = "";
  $("go").disabled = true;
  $("brief-card").hidden = false;
  $("brief").innerHTML = "";
  $("source-box").hidden = true;
  $("answers").innerHTML = "";
  $("progress").textContent = "Starting…";
  try {
    if ($("stream").checked) await streamBrief();
    else {
      const r = await fetch("/brief", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload()) });
      const body = await r.json();
      if (!r.ok) throw new Error(errorText(body));
      renderFinal(body);
    }
  } catch (err) {
    $("form-error").textContent = err.message;
    $("progress").textContent = "";
  } finally {
    $("go").disabled = false;
  }
}

async function streamBrief() {
  // EventSource only supports GET, so read the SSE stream from fetch().
  const r = await fetch("/brief/stream", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload()) });
  if (!r.ok) throw new Error(errorText(await r.json().catch(() => null)));
  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buf = "", draft = "";
  $("brief").classList.add("cursor");
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    const frames = buf.split("\n\n");
    buf = frames.pop();
    for (const frame of frames) {
      if (!frame.startsWith("data: ")) continue;
      const ev = JSON.parse(frame.slice(6));
      if (ev.type === "status") $("progress").textContent = `${NODE_LABELS[ev.node] || ev.node}…`;
      else if (ev.type === "token") { draft += ev.text; $("brief").innerHTML = renderMarkdown(draft); }
      else if (ev.type === "reset") { draft = ""; $("progress").textContent = `Rewriting: ${ev.reason}`; }
      else if (ev.type === "final") renderFinal(ev.data);
      else if (ev.type === "error") throw new Error(ev.error === "guardrail_blocked" ? `Blocked by guardrail: ${ev.detail}` : ev.detail);
    }
  }
  $("brief").classList.remove("cursor");
}

async function ask(e) {
  e.preventDefault();
  const q = $("question").value.trim();
  if (!q || !state.threadId) return;
  const box = document.createElement("div");
  box.className = "answer";
  box.innerHTML = `<div class="q">${esc(q)}</div><div class="hint">Thinking…</div>`;
  $("answers").prepend(box);
  $("question").value = "";
  const r = await fetch("/ask", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ thread_id: state.threadId, question: q, provider: $("provider").value || null }),
  });
  const body = await r.json();
  box.lastElementChild.outerHTML = r.ok ? `<div>${renderMarkdown(body.answer)}</div>` : `<div class="error">${esc(errorText(body))}</div>`;
}

// ---------- geolocation ----------
function useMyLocation() {
  if (!navigator.geolocation) { $("geo-status").textContent = "Geolocation is not supported; type a city instead."; return; }
  $("geo-status").textContent = "Asking your browser for your location…";
  navigator.geolocation.getCurrentPosition(
    (pos) => {
      state.coords = { lat: +pos.coords.latitude.toFixed(4), lon: +pos.coords.longitude.toFixed(4) };
      $("location").value = "";
      $("location").placeholder = "Using your current location";
      const coordsText = `${state.coords.lat}, ${state.coords.lon}`;
      $("geo-status").textContent = `Using your location (${coordsText}). Looking up the city…`;
      fetch(`/locate?lat=${state.coords.lat}&lon=${state.coords.lon}`)
        .then((r) => (r.ok ? r.json() : Promise.reject()))
        .then((loc) => { if (state.coords) $("geo-status").textContent = `Using your location: ${loc.name} (${coordsText}). Typing a city clears it.`; })
        .catch(() => { if (state.coords) $("geo-status").textContent = `Using your location (${coordsText}). Typing a city clears it.`; });
    },
    () => { $("geo-status").textContent = "Location permission denied; type a city instead."; },
    { timeout: 10000, maximumAge: 600000 },
  );
}

$("location").addEventListener("input", () => {
  if (state.coords) { state.coords = null; $("geo-status").textContent = ""; $("location").placeholder = "e.g. Seattle"; }
});

// ---------- init ----------
let sampleEvents = [];
async function init() {
  const r = await fetch("/providers");
  const cfg = await r.json();
  for (const s of cfg.skills) $("tone").add(new Option(`${s.name[0].toUpperCase()}${s.name.slice(1)}`, s.name));
  for (const p of cfg.providers) $("provider").add(new Option(p, p, p === cfg.default, p === cfg.default));
  sampleEvents = cfg.sample_events;
}

$("brief-form").addEventListener("submit", generate);
$("ask-form").addEventListener("submit", ask);
$("geo-btn").addEventListener("click", useMyLocation);
$("add-event").addEventListener("click", () => addEvent());
$("sample-btn").addEventListener("click", () => { $("events").innerHTML = ""; sampleEvents.forEach(addEvent); });
init();
