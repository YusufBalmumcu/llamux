// llamux web UI. Vanilla JS, no build step — it is served straight out of the
// binary. Talks to the same HTTP API any other client would use.

const $ = (sel) => document.querySelector(sel);
const state = { models: [], catalog: [], loaded: null, history: [], abort: null };

// ---- helpers ---------------------------------------------------------------

function bytes(n) {
  if (n === null || n === undefined) return "—";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let v = n, u = 0;
  while (v >= 1024 && u < units.length - 1) { v /= 1024; u++; }
  return u === 0 ? `${n} B` : `${v.toFixed(1)} ${units[u]}`;
}

async function api(path, options) {
  const res = await fetch(path, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body?.error?.message || `HTTP ${res.status}`);
  return body;
}

const json = (body) => ({
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify(body),
});

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// ---- tabs ------------------------------------------------------------------

document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
    tab.classList.add("active");
    $(`#view-${tab.dataset.view}`).classList.add("active");
    if (tab.dataset.view === "catalog") loadCatalog();
    if (tab.dataset.view === "models") loadModels();
  });
});

// ---- status polling --------------------------------------------------------

async function poll() {
  try {
    const s = await api("/status");
    const mem = s.system.memory;
    $("#stat-ram").textContent =
      `RAM ${bytes(mem.total_bytes - mem.available_bytes)} / ${bytes(mem.total_bytes)}`;
    $("#stat-self").textContent = `llamux ${bytes(mem.orchestrator_bytes)} RSS`;

    const gpu = s.system.gpus[0];
    $("#stat-vram").textContent = gpu
      ? `VRAM ${gpu.free_vram_bytes !== null
          ? `${bytes(gpu.total_vram_bytes - gpu.free_vram_bytes)} / ${bytes(gpu.total_vram_bytes)}`
          : bytes(gpu.total_vram_bytes)} · ${gpu.name}`
      : "VRAM — (CPU only)";

    const b = s.backend;
    state.loaded = b.model_id;
    const badge = $("#loaded-model");
    if (!s.llama_server) {
      badge.textContent = "llama-server not found — see `llamux doctor`";
      badge.classList.remove("active");
      $("#stat-backend").textContent = "backend unavailable";
    } else if (b.running) {
      const ngl = b.offload ? `${b.offload.n_gpu_layers}/${b.offload.total_layers} layers on GPU` : "";
      badge.textContent = `${b.model_id} · ctx ${b.ctx_size} · ${ngl}`;
      badge.classList.add("active");
      $("#stat-backend").textContent = `backend pid ${b.pid} · up ${b.uptime_secs}s`;
    } else {
      badge.textContent = "no model loaded";
      badge.classList.remove("active");
      $("#stat-backend").textContent = "backend stopped";
    }

    renderDownloads(s.downloads);
    // A finished download adds a model, so refresh the lists once.
    if (s.model_count !== state.models.length) loadModels();
  } catch {
    $("#stat-backend").textContent = "orchestrator unreachable";
  }
}

// ---- models ----------------------------------------------------------------

async function loadModels() {
  const data = await api("/models");
  state.models = data.models;
  $("#models-dir").textContent = data.dir;

  const select = $("#model-select");
  const previous = select.value;
  select.innerHTML = "";
  if (!state.models.length) {
    select.append(new Option("no models — pull one", ""));
  }
  for (const m of state.models) select.append(new Option(m.id, m.id));
  select.value = state.loaded || previous || (state.models[0] && state.models[0].id) || "";

  const list = $("#models-list");
  list.innerHTML = "";
  if (!state.models.length) {
    list.append(el("p", "muted", "Nothing installed yet — see the Catalog tab."));
    return;
  }

  for (const m of state.models) {
    const card = el("div", `card${m.loaded ? " loaded" : ""}`);
    card.append(el("h3", null, m.id));

    const tags = el("div", "tags");
    for (const t of [
      m.family,
      m.quant,
      bytes(m.size_bytes),
      `${m.block_count} layers`,
      m.context_length ? `ctx ${m.context_length.toLocaleString()}` : null,
    ]) if (t) tags.append(el("span", "tag", t));
    tags.append(el("span", `tag${m.chat_template === "gguf-embedded" ? " ok" : ""}`,
      `template: ${m.chat_template}`));
    card.append(tags);

    if (m.source) card.append(el("div", "desc", m.source));

    const actions = el("div", "actions");
    const loadBtn = el("button", m.loaded ? null : "primary", m.loaded ? "Unload" : "Load");
    loadBtn.onclick = async () => {
      loadBtn.disabled = true;
      loadBtn.textContent = m.loaded ? "Unloading…" : "Loading…";
      try {
        await api(m.loaded ? "/models/unload" : "/models/load",
          m.loaded ? { method: "POST" } : json({ model: m.id }));
      } catch (err) {
        alert(err.message);
      }
      await poll();
      await loadModels();
    };
    actions.append(loadBtn);

    const del = el("button", "danger", "Delete");
    del.onclick = async () => {
      if (!confirm(`Delete ${m.id}? The GGUF file will be removed from disk.`)) return;
      try {
        await api(`/models/${encodeURIComponent(m.id)}`, { method: "DELETE" });
      } catch (err) {
        alert(err.message);
      }
      await loadModels();
    };
    actions.append(del);
    card.append(actions);
    list.append(card);
  }
}

// ---- catalog & downloads ---------------------------------------------------

async function loadCatalog() {
  if (!state.catalog.length) state.catalog = (await api("/models/catalog")).catalog;
  renderCatalog();
}

function renderCatalog() {
  const needle = $("#catalog-filter").value.trim().toLowerCase();
  const list = $("#catalog-list");
  list.innerHTML = "";

  for (const entry of state.catalog) {
    if (needle && !`${entry.id} ${entry.family} ${entry.name}`.toLowerCase().includes(needle)) continue;

    const card = el("div", "card");
    card.append(el("h3", null, entry.name));
    card.append(el("div", "desc", entry.description));

    const tags = el("div", "tags");
    // approx_size_gb arrives as an f32 widened to f64, so round for display.
    for (const t of [entry.family, entry.quant, `~${entry.approx_size_gb.toFixed(1)} GB`,
                     `ctx ${entry.context.toLocaleString()}`]) {
      tags.append(el("span", "tag", t));
    }
    card.append(tags);
    card.append(el("div", "muted", entry.repo));

    const actions = el("div", "actions");
    const btn = el("button", entry.installed ? null : "primary",
      entry.installed ? "Installed" : "Download");
    btn.disabled = entry.installed;
    btn.onclick = async () => {
      btn.disabled = true;
      btn.textContent = "Starting…";
      try {
        await api("/models/pull", json({ model: entry.id }));
      } catch (err) {
        alert(err.message);
        btn.disabled = false;
        btn.textContent = "Download";
      }
    };
    actions.append(btn);
    card.append(actions);
    list.append(card);
  }
}

$("#catalog-filter").addEventListener("input", renderCatalog);

$("#custom-pull").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await api("/models/pull", json({ model: $("#pull-repo").value.trim(), file: $("#pull-file").value.trim() }));
    $("#pull-repo").value = "";
    $("#pull-file").value = "";
  } catch (err) {
    alert(err.message);
  }
});

function renderDownloads(downloads) {
  const box = $("#downloads");
  box.innerHTML = "";
  for (const d of downloads || []) {
    const pct = d.total_bytes ? (d.downloaded_bytes / d.total_bytes) * 100 : 0;
    const node = el("div", `dl ${d.status}`);

    const row = el("div", "row");
    row.append(el("span", "name", d.file));
    row.append(el("span", null,
      d.status === "failed" ? d.error
      : d.status === "complete" ? "done"
      : `${bytes(d.downloaded_bytes)} / ${bytes(d.total_bytes)} · ${bytes(d.bytes_per_sec)}/s`));
    node.append(row);

    const bar = el("div", "bar");
    const fill = el("i");
    fill.style.width = `${d.status === "complete" ? 100 : pct}%`;
    bar.append(fill);
    node.append(bar);
    box.append(node);
  }
}

// ---- chat ------------------------------------------------------------------

const promptBox = $("#prompt");
promptBox.addEventListener("input", () => {
  promptBox.style.height = "auto";
  promptBox.style.height = `${Math.min(promptBox.scrollHeight, 200)}px`;
});
promptBox.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("#composer").requestSubmit();
  }
});

function addMessage(role, text) {
  $("#chat-empty")?.remove();
  const msg = el("div", `msg ${role}`);
  msg.append(el("div", "role", role === "user" ? "you" : role === "error" ? "!" : "🦙"));
  const body = el("div", "body", text);
  msg.append(body);
  $("#messages").append(msg);
  $("#messages").scrollTop = $("#messages").scrollHeight;
  return body;
}

$("#composer").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = promptBox.value.trim();
  const model = $("#model-select").value;
  if (!text) return;
  if (!model) { addMessage("error", "No model selected — install one from the Catalog tab."); return; }

  promptBox.value = "";
  promptBox.style.height = "auto";
  addMessage("user", text);
  state.history.push({ role: "user", content: text });

  const body = addMessage("assistant", "");
  body.classList.add("cursor");
  $("#send").hidden = true;
  $("#stop").hidden = false;

  const controller = new AbortController();
  state.abort = controller;
  let answer = "";

  try {
    const res = await fetch("/v1/chat/completions", {
      ...json({ model, messages: state.history, stream: true }),
      signal: controller.signal,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err?.error?.message || `HTTP ${res.status}`);
    }

    // Parse the SSE stream: events are separated by a blank line.
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let split;
      while ((split = buffer.indexOf("\n\n")) !== -1) {
        const event = buffer.slice(0, split);
        buffer = buffer.slice(split + 2);
        for (const line of event.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (payload === "[DONE]") continue;
          try {
            const delta = JSON.parse(payload).choices?.[0]?.delta?.content;
            if (delta) {
              answer += delta;
              body.textContent = answer;
              $("#messages").scrollTop = $("#messages").scrollHeight;
            }
          } catch { /* keep-alive or partial frame; ignore */ }
        }
      }
    }
    state.history.push({ role: "assistant", content: answer });
  } catch (err) {
    if (err.name !== "AbortError") {
      body.textContent = answer;
      // Running out of context is the one error a user can act on directly,
      // so explain it rather than passing llama.cpp's wording straight through.
      addMessage("error", /context size/i.test(err.message)
        ? `${err.message}\n\nThe conversation no longer fits in the context window. `
          + `Start a new chat, or load the model with a larger one: `
          + `llamux serve --ctx-size 32768`
        : err.message);
    }
  } finally {
    body.classList.remove("cursor");
    state.abort = null;
    $("#send").hidden = false;
    $("#stop").hidden = true;
    poll();
  }
});

$("#stop").addEventListener("click", () => state.abort?.abort());

// ---- boot ------------------------------------------------------------------

poll();
loadModels();
setInterval(poll, 1500);
