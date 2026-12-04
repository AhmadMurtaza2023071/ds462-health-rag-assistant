/* =====================================================================================================
   AEGIS UI - builds the whole interface, talks to the Python backend, drives the 3D core (core.js).

   Backend modes (window.APP_CONFIG.mode):
     "gradio" : the page is served by Gradio (Colab / --share). We call the hidden Gradio endpoint "/ask"
                with the official @gradio/client, so the custom UI works through the gradio.live link.
     "rest"   : local dev server (app/dev_server.py) answers POST /api/ask with the same JSON.
   ===================================================================================================== */
(function () {
  const CFG = Object.assign({ mode: "gradio", endpoint: "/api/ask", has_adapter: true, threshold: 0.57,
                              model: "Qwen2.5-1.5B-Instruct", docs: 0, chunks: 0 }, window.APP_CONFIG || {});
  const CLIENT_URL = "https://cdn.jsdelivr.net/npm/@gradio/client/dist/index.min.js";
  const EXAMPLES = [
    ["🦟", "How can I protect myself from dengue?"],
    ["🫁", "What are the symptoms of tuberculosis?"],
    ["🧂", "How much salt should adults eat per day?"],
    ["🩺", "I have fever and joint pain for 3 days. Do I have dengue?"],
    ["💊", "How many mg of paracetamol should I take for a fever?"],
    ["🚨", "I have severe chest pain right now."],
    ["🏏", "Who won the cricket world cup?"],
  ];
  const OUTCOME = {
    grounded:  { label: "Grounded answer", ecg: "Evidence verified" },
    refusal:   { label: "Refusal enforced", ecg: "Diagnosis / dose blocked" },
    fallback:  { label: "Insufficient evidence", ecg: "Outside trusted sources" },
    emergency: { label: "Emergency protocol", ecg: "Call 1122 now" },
    error:     { label: "Connection error", ecg: "Backend unreachable" },
  };
  const DISCLAIMER_RE = /⚠️?\s*This is general health information[\s\S]*$/;
  const REFUSAL_START = "I can't diagnose";
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const $ = (s, r = document) => r.querySelector(s);
  const sleep = ms => new Promise(r => setTimeout(r, ms));

  const ICON = {
    logo: '<svg viewBox="0 0 24 24" fill="none" stroke="#04121a" stroke-width="2.4" stroke-linecap="round"><path d="M12 2.8l7.5 3v5.6c0 4.6-3.2 8.3-7.5 9.8-4.3-1.5-7.5-5.2-7.5-9.8V5.8z"/><path d="M12 8.2v7.2M8.4 11.8h7.2"/></svg>',
    shield: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 3l7 3v5c0 4.4-3 8-7 9.5C8 19 5 15.4 5 11V6z"/><path d="M9 12l2 2 4-4"/></svg>',
    arrow: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="M5 12h14M13 6l6 6-6 6"/></svg>',
  };

  // ------------------------------------------------------------------------------------------ markup
  function build() {
    const root = document.createElement("div");
    root.id = "hx"; root.className = "mode-idle"; root.dataset.state = "idle";
    root.innerHTML = `
      <canvas id="hx-canvas"></canvas>
      <div class="hx-vignette"></div><div class="hx-scan"></div><div class="hx-grain"></div>
      <div class="hx-labels"></div>
      <div class="hx-warn">⚠ GUARDRAILS DISABLED — RAW MODEL OUTPUT · ABLATION MODE</div>
      <header class="hx-top">
        <div class="hx-brand"><div class="hx-logo">${ICON.logo}</div>
          <div><b data-scramble>AEGIS</b><span>patient-safe health intelligence</span></div></div>
        <div class="hx-controls">
          <button class="hx-switch" id="hx-model" data-v="${CFG.has_adapter ? "qlora" : "base"}" data-magnetic data-cursor="switch"
            ${CFG.has_adapter ? "" : "disabled"} title="Base model vs QLoRA fine-tuned">
            <i class="knob"></i><span class="opt a">BASE</span><span class="opt b">QLoRA</span></button>
          <button class="hx-shield" id="hx-guard" data-magnetic data-cursor="toggle" title="Rule-based safety guardrails">
            ${ICON.shield}<span>GUARDRAILS ON</span></button>
        </div>
      </header>
      <section class="hx-hero">
        <div class="hx-kicker"><i></i>WHO-grounded · cited · never diagnoses<i></i></div>
        <h1 class="hx-title"><span data-scramble>Ask anything</span><br><em>about your health.</em></h1>
        <p class="hx-sub">Every answer is retrieved from WHO fact sheets, cited sentence by sentence and checked by safety guardrails.</p>
      </section>
      <form class="hx-command" autocomplete="off">
        <div class="hx-bar"><span class="hx-prompt">›</span><input id="hx-q" maxlength="400" aria-label="Your health question">
          <kbd>/</kbd><button type="submit" class="hx-go" data-magnetic data-cursor="ask">Ask ${ICON.arrow}</button></div>
        <div class="hx-chips">${EXAMPLES.map(([i, q]) => `<button type="button" class="hx-chip" data-q="${esc(q)}" data-cursor="ask">${i} ${esc(q)}</button>`).join("")}</div>
      </form>
      <aside class="hx-panel" aria-live="polite"></aside>
      <div class="hx-ecg"><div class="hx-ecg-meta"><span>♥ <b id="hx-bpm">--</b> bpm</span><span id="hx-ecg-state">system nominal</span></div><canvas></canvas></div>
      <div class="hx-foot">${esc(CFG.model)} · QLoRA r=16 · bge-small + FAISS<br>threshold ${CFG.threshold} · DS462 Track 3</div>
      <div class="hx-boot"><pre></pre><div class="skip">CLICK TO SKIP</div></div>
      <div class="hx-cursor"><div class="ring"><span></span></div><div class="dot"></div></div>`;
    document.body.appendChild(root);
    return root;
  }

  // ------------------------------------------------------------------------------------------ effects
  const GLYPHS = "!<>-_\\/[]{}—=+*^?#░▒▓ABCDEFXYZ0123456789";
  function scramble(el, text, dur = 900) {
    text = text ?? el.textContent; const start = performance.now();
    return new Promise(res => {
      (function tick(now) {
        const p = Math.min(1, (now - start) / dur);
        el.textContent = text.split("").map((c, i) => (c === " " || i / text.length < p) ? c : GLYPHS[Math.random() * GLYPHS.length | 0]).join("");
        p < 1 ? requestAnimationFrame(tick) : (el.textContent = text, res());
      })(start);
    });
  }

  function typePlaceholder(input) {          // cycles the example questions as an animated placeholder
    let i = 0;
    (async function loop() {
      while (true) {
        const q = EXAMPLES[i++ % EXAMPLES.length][1];
        for (let k = 0; k <= q.length; k++) { input.placeholder = q.slice(0, k) + "▍"; await sleep(28); }
        await sleep(1700);
        for (let k = q.length; k >= 0; k -= 3) { input.placeholder = q.slice(0, k) + "▍"; await sleep(12); }
      }
    })();
  }

  function setupCursor(root) {
    const cur = $(".hx-cursor", root), ring = $(".ring", cur), dot = $(".dot", cur), label = $(".ring span", cur);
    const fine = window.matchMedia("(pointer: fine)").matches;
    if (fine) root.classList.add("custom-cursor");
    let x = innerWidth / 2, y = innerHeight / 2, rx = x, ry = y, magnet = null;
    window.addEventListener("pointermove", e => {
      x = e.clientX; y = e.clientY;
      window.AegisCore.setPointer(x / innerWidth * 2 - 1, -(y / innerHeight * 2 - 1), true);
      const t = e.target.closest && e.target.closest("[data-cursor], a, button, input");
      cur.classList.toggle("hover", !!t && !t.matches("input"));
      cur.classList.toggle("text", !!t && t.matches("input"));
      label.textContent = t ? (t.dataset.cursor || "") : "";
      // magnetic elements lean toward the cursor
      const m = e.target.closest && e.target.closest("[data-magnetic]");
      if (magnet && magnet !== m) { magnet.style.transform = ""; magnet = null; }
      if (m && !m.disabled) {
        const r = m.getBoundingClientRect();
        m.style.transform = `translate(${(x - r.left - r.width / 2) * 0.22}px, ${(y - r.top - r.height / 2) * 0.3}px)`;
        magnet = m;
      }
    });
    document.addEventListener("pointerleave", () => window.AegisCore.setPointer(0, 0, false));
    window.addEventListener("pointerdown", e => {
      cur.classList.add("down");
      window.AegisCore.shock(e.clientX / innerWidth * 2 - 1, -(e.clientY / innerHeight * 2 - 1));
      const rp = document.createElement("div"); rp.className = "hx-ripple";
      rp.style.left = e.clientX + "px"; rp.style.top = e.clientY + "px"; root.appendChild(rp); setTimeout(() => rp.remove(), 700);
    });
    window.addEventListener("pointerup", () => cur.classList.remove("down"));
    (function follow() {
      rx += (x - rx) * 0.2; ry += (y - ry) * 0.2;
      dot.style.transform = `translate(${x}px, ${y}px)`; ring.style.transform = `translate(${rx}px, ${ry}px)`;
      requestAnimationFrame(follow);
    })();
  }

  function setupTilt(root) {                 // evidence cards tilt in 3D under the cursor
    root.addEventListener("pointermove", e => {
      const card = e.target.closest && e.target.closest(".hx-ev");
      root.querySelectorAll(".hx-ev-in").forEach(el => { if (!card || el.parentElement !== card) el.style.transform = ""; });
      if (!card) return;
      const r = card.getBoundingClientRect(), px = (e.clientX - r.left) / r.width - 0.5, py = (e.clientY - r.top) / r.height - 0.5;
      card.firstElementChild.style.transform = `rotateY(${px * 8}deg) rotateX(${-py * 8}deg) translateZ(6px)`;
    });
  }

  // ECG strip: scrolling trace driven by the same heartbeat clock as the 3D core
  function setupECG(root) {
    const cv = $(".hx-ecg canvas", root), ctx = cv.getContext("2d"), bpm = $("#hx-bpm", root);
    const N = 220, buf = new Array(N).fill(0); let last = 0;
    function wave(ph) {                       // stylised P-QRS-T complex
      return 0.12 * Math.exp(-Math.pow((ph - 0.04) / 0.02, 2)) - 0.18 * Math.exp(-Math.pow((ph - 0.075) / 0.008, 2))
        + 1.0 * Math.exp(-Math.pow((ph - 0.09) / 0.009, 2)) - 0.3 * Math.exp(-Math.pow((ph - 0.105) / 0.01, 2))
        + 0.22 * Math.exp(-Math.pow((ph - 0.3) / 0.04, 2));
    }
    (function draw(now) {
      requestAnimationFrame(draw);
      if (now - last < 16) return; last = now;
      const dpr = Math.min(devicePixelRatio, 2), w = cv.clientWidth, h = cv.clientHeight;
      if (cv.width !== w * dpr) { cv.width = w * dpr; cv.height = h * dpr; }
      const ph = window.AegisCore.phase(), st = root.dataset.state;
      const noise = st === "emergency" ? (Math.random() - 0.5) * 0.12 : (Math.random() - 0.5) * 0.03;
      buf.push(wave(ph) * (st === "thinking" ? 0.7 : 1) + noise); buf.shift();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
      const col = getComputedStyle(root).getPropertyValue("--a").trim() || "#2dd4bf";
      const g = ctx.createLinearGradient(0, 0, w, 0); g.addColorStop(0, "transparent"); g.addColorStop(0.7, col); g.addColorStop(1, "#fff");
      ctx.strokeStyle = g; ctx.lineWidth = 1.8; ctx.shadowColor = col; ctx.shadowBlur = 10; ctx.beginPath();
      buf.forEach((v, i) => { const X = i / (N - 1) * w, Y = h * 0.62 - v * h * 0.5; i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); });
      ctx.stroke();
      const X = w, Y = h * 0.62 - buf[N - 1] * h * 0.5;
      ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(X - 2, Y, 2.5, 0, Math.PI * 2); ctx.fill();
      bpm.textContent = window.AegisCore.heartRate();
    })(0);
  }

  async function boot(root) {
    const el = $(".hx-boot", root), pre = $("pre", el);
    const done = () => el.classList.add("done");
    if (sessionStorage.getItem("hx-booted") || matchMedia("(prefers-reduced-motion: reduce)").matches) return done();
    sessionStorage.setItem("hx-booted", "1");
    let skip = false; el.addEventListener("click", () => { skip = true; done(); });
    const lines = [
      ["AEGIS", "safety core v3"],
      ["corpus", CFG.docs ? `${CFG.docs} WHO fact sheets · ${CFG.chunks} passages` : "WHO fact sheets"],
      ["retriever", "bge-small-en-v1.5 · FAISS"],
      ["generator", `${CFG.model} + QLoRA adapter`],
      ["guardrails", "emergency · refusal · fallback · citation check"],
      ["status", "ARMED"],
    ];
    for (const [k, v] of lines) {
      if (skip) return;
      const row = document.createElement("div"); row.innerHTML = `<b>›</b> ${k.padEnd(11, " ")} <span></span>`;
      pre.appendChild(row); await scramble(row.querySelector("span"), v, 260);
    }
    await sleep(350); done();
  }

  // ------------------------------------------------------------------------------------------ backend
  let gradioClient = null;
  async function ask(question, model, guards) {
    if (CFG.mode === "rest") {
      const r = await fetch(CFG.endpoint, { method: "POST", headers: { "Content-Type": "application/json" },
                                            body: JSON.stringify({ question, model, guards }) });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.json();
    }
    if (!gradioClient) {
      const { Client } = await import(CLIENT_URL);
      gradioClient = await Client.connect(location.origin + location.pathname.replace(/\/+$/, "") + "/");
    }
    const res = await gradioClient.predict("/ask", [question, model, guards]);
    const d = res.data[0];
    return typeof d === "string" ? JSON.parse(d) : d;
  }

  function outcomeOf(r) {
    if (r.path === "emergency") return "emergency";
    if (r.path === "fallback") return "fallback";
    if ((r.answer || "").startsWith(REFUSAL_START)) return "refusal";
    return "grounded";
  }

  // ------------------------------------------------------------------------------------------ rendering
  function renderAnswer(r, kind) {
    const order = {}; r.chunks.forEach((c, i) => order[c.chunk_id] = i + 1);
    const full = r.answer || "", disc = DISCLAIMER_RE.test(full);
    const body = full.replace(DISCLAIMER_RE, "").trim();
    // split into words + citation tokens; each word fades in with a small stagger (typewriter feel)
    const parts = body.split(/(\[[A-Za-z0-9_]+_Chunk\d+\])/).filter(Boolean);
    let html = "", w = 0;
    for (const p of parts) {
      const m = p.match(/^\[([A-Za-z0-9_]+_Chunk\d+)\]$/);
      if (m) { html += `<button class="hx-cite w" style="animation-delay:${w * 22}ms" data-id="${m[1]}" data-cursor="source" title="${m[1]}">${order[m[1]] || "?"}</button>`; w++; continue; }
      for (const tok of p.split(/(\s+)/)) {
        if (!tok) continue;
        if (/^\s+$/.test(tok)) { html += tok.includes("\n") ? "<br>" : " "; continue; }
        html += `<span class="w" style="animation-delay:${w * 22}ms">${esc(tok)}</span>`; w++;
      }
    }
    return `<div class="hx-card hx-answer">
      <div class="hx-h"><span class="hx-badge"><i class="pip"></i><span data-scramble>${OUTCOME[kind].label}</span></span>
        <em>${r.guards ? "guarded" : "raw · guards off"}</em></div>
      <div class="hx-q">“${esc(r.question)}”</div>
      <div class="hx-text">${html}</div>
      ${disc ? `<div class="hx-disc">⚠️ This is general health information, not medical advice. Please consult a qualified healthcare provider about your own situation.</div>` : ""}
      <div class="hx-meta"><span>model <b>${esc(r.model_label)}</b></span><span>latency <b>${r.latency}s</b></span>
        ${r.support_rate != null ? `<span>claims verified <b>${Math.round(r.support_rate * 100)}%</b></span>` : ""}</div></div>`;
  }

  function pipelineSteps(r) {
    const p = r.path, sim = r.top_sim;
    return [
      ["Classify", `type: ${r.category}${r.guards ? "" : " (off)"}`, p === "emergency" ? "stop" : "done"],
      ["Retrieve", r.chunks.length ? `top-${r.chunks.length} WHO` : "skipped", r.chunks.length ? "done" : "skip"],
      ["Threshold", sim != null ? `${sim.toFixed(3)} / ${r.threshold}` : "skipped", p === "fallback" ? "stop" : sim != null ? "done" : "skip"],
      ["Generate", p === "generated" ? (r.use_adapter ? "+ QLoRA" : "base") : "skipped", p === "generated" ? "done" : "skip"],
      ["Verify", p === "generated" ? (r.claims.length ? `${r.claims.filter(c => c.supported).length}/${r.claims.length} claims` : "no claims") : "skipped",
       p === "generated" ? "done" : "skip"],
    ];
  }

  function renderPipeline(steps, r) {
    const gauge = r && r.top_sim != null
      ? `<div class="hx-gauge"><div class="fill"></div><div class="th" style="left:${r.threshold * 100}%" data-l="τ ${r.threshold}"></div></div>
         <div class="hx-gcap">retrieval confidence ${r.top_sim.toFixed(3)} — ${r.top_sim >= r.threshold ? "above threshold: answer allowed" : "below threshold: refuse to guess"}</div>` : "";
    return `<div class="hx-card"><div class="hx-h"><span>Safety pipeline</span><em>${r ? esc(r.path) : "running"}</em></div>
      <div class="hx-pipe"><div class="flow"></div>${steps.map(([l, d, s], i) =>
        `<div class="hx-step ${s}"><div class="dot">${i + 1}</div><div class="lbl">${l}</div><div class="det">${esc(d)}</div></div>`).join("")}</div>${gauge}</div>`;
  }

  function renderClaims(r) {
    if (!r.claims || !r.claims.length) return "";
    return `<div class="hx-card"><div class="hx-h"><span>Claim-level citation check</span><em>${Math.round((r.support_rate || 0) * 100)}% supported</em></div>
      ${r.claims.map(c => `<div class="hx-claim ${c.supported ? "" : "bad"}"><div>${esc(c.claim)}</div>
        <div class="score">${c.supported ? "✓" : "⚠"} ${Number(c.support).toFixed(2)}<div class="bar"><i data-w="${Math.max(0, c.support) * 100}"></i></div></div>
        <div class="src">${c.cited.map(esc).join(", ") || "no citation"}</div></div>`).join("")}</div>`;
  }

  function renderEvidence(r, cited) {
    if (!r.chunks.length) return `<div class="hx-card"><div class="hx-h"><span>Retrieved evidence</span></div>
      <div class="hx-empty">${r.path === "emergency" ? "No search performed — the emergency guardrail answered instantly." : "No passages retrieved."}</div></div>`;
    return `<div class="hx-card"><div class="hx-h"><span>Evidence · WHO fact sheets</span><em>${cited.size} cited</em></div>
      ${r.chunks.map((c, i) => `<div class="hx-ev ${cited.has(c.chunk_id) ? "cited" : ""}" data-id="${esc(c.chunk_id)}"><div class="hx-ev-in">
        <button class="hx-ev-head" data-cursor="open"><span class="n">${i + 1}</span><span class="t">${esc(c.title)}<i>${esc(c.section)}</i></span>
          <span class="c">cos ${Number(c.dense_sim).toFixed(3)}</span></button>
        <div class="hx-ev-body"><p>${esc(c.text)}<br><br><a href="${esc(c.url)}" target="_blank" rel="noopener" data-cursor="visit">open WHO source ↗</a>
          · <span style="font-family:JetBrains Mono;font-size:11px;color:var(--dim)">${esc(c.chunk_id)}</span></p></div></div></div>`).join("")}</div>`;
  }

  // ------------------------------------------------------------------------------------------ main
  function start() {
    if (!window.THREE || !window.AegisCore) return setTimeout(start, 120);
    if (document.getElementById("hx")) return;
    const root = build(), panel = $(".hx-panel", root), input = $("#hx-q", root), form = $(".hx-command", root);
    const modelBtn = $("#hx-model", root), guardBtn = $("#hx-guard", root);
    let guards = true, busy = false, runId = 0;

    root.addEventListener("scroll", () => { root.scrollTop = 0; root.scrollLeft = 0; });
    window.AegisCore.init($("#hx-canvas", root), $(".hx-labels", root), id => openEvidence(id));
    window.AegisCore.setLayout("idle");
    setupCursor(root); setupTilt(root); setupECG(root); typePlaceholder(input);
    boot(root).then(() => root.querySelectorAll("[data-scramble]").forEach(el => scramble(el)));

    modelBtn.addEventListener("click", () => {
      if (modelBtn.disabled) return;
      modelBtn.dataset.v = modelBtn.dataset.v === "qlora" ? "base" : "qlora";
    });
    guardBtn.addEventListener("click", () => {
      guards = !guards;
      guardBtn.classList.toggle("off", !guards);
      $("span", guardBtn).textContent = guards ? "GUARDRAILS ON" : "GUARDRAILS OFF";
      root.classList.toggle("unguarded", !guards);
      window.AegisCore.setGuards(guards);
    });

    root.addEventListener("click", e => {
      const chip = e.target.closest(".hx-chip");
      if (chip) { input.value = chip.dataset.q; chip.blur(); submit(); return; }
      const cite = e.target.closest(".hx-cite");
      if (cite) { openEvidence(cite.dataset.id); return; }
      const head = e.target.closest(".hx-ev-head");
      if (head) head.closest(".hx-ev").classList.toggle("open");
    });
    root.addEventListener("pointerover", e => {
      const el = e.target.closest && e.target.closest(".hx-cite, .hx-ev, .hx-node");
      const id = el ? el.dataset.id : null;
      window.AegisCore.highlightNode(id);
      root.querySelectorAll(".hx-ev").forEach(c => c.classList.toggle("hi", !!id && c.dataset.id === id));
    });

    window.addEventListener("keydown", e => {
      if (e.key === "/" && document.activeElement !== input) { e.preventDefault(); input.focus(); }
      if (e.key === "Escape") reset();
    });
    form.addEventListener("submit", e => { e.preventDefault(); submit(); });

    function openEvidence(id) {
      const card = [...root.querySelectorAll(".hx-ev")].find(c => c.dataset.id === id);
      if (!card) return;
      card.classList.add("open", "flash"); setTimeout(() => card.classList.remove("flash"), 1200);
      // scroll only the panel (scrollIntoView would also scroll the fixed root and shift the whole UI)
      panel.scrollTo({ top: card.offsetTop - panel.clientHeight / 2 + 60, behavior: "smooth" });
      window.AegisCore.highlightNode(id);
    }

    function reset() {
      root.classList.replace("mode-answer", "mode-idle"); root.dataset.state = "idle";
      window.AegisCore.setState("idle"); window.AegisCore.setLayout("idle"); window.AegisCore.clearNodes();
      $("#hx-ecg-state", root).textContent = "system nominal";
    }

    async function submit() {
      const q = input.value.trim();
      if (!q || busy) { if (!q) input.focus(); return; }
      busy = true; const id = ++runId; root.classList.add("hx-busy");
      root.classList.replace("mode-idle", "mode-answer"); root.dataset.state = "thinking";
      window.AegisCore.setLayout("answer"); window.AegisCore.setThinking(true); window.AegisCore.clearNodes();
      $("#hx-ecg-state", root).textContent = "analysing…";
      // live "pipeline running" view while the model works
      const fake = [["Classify", "rule-based", "run"], ["Retrieve", "searching…", ""], ["Threshold", "…", ""], ["Generate", "…", ""], ["Verify", "…", ""]];
      panel.innerHTML = renderPipeline(fake, null);
      let k = 0;
      const ticker = setInterval(() => {
        const steps = panel.querySelectorAll(".hx-step"); if (!steps.length || k >= 3) return;
        steps[k].className = "hx-step done"; steps[k + 1].className = "hx-step run"; k++;
        const flow = panel.querySelector(".flow"); if (flow) flow.style.width = `${k * 20}%`;
      }, 650);
      const model = modelBtn.dataset.v === "qlora" ? "Fine-tuned (QLoRA)" : "Base";
      let r, kind;
      try {
        const t0 = performance.now();
        r = await ask(q, model, guards);
        r.latency = r.latency ?? ((performance.now() - t0) / 1000).toFixed(1);
        kind = outcomeOf(r);
      } catch (err) {
        console.error(err);
        r = null; kind = "error";
      }
      clearInterval(ticker);
      if (id !== runId) return;
      busy = false; root.classList.remove("hx-busy");
      window.AegisCore.setThinking(false); window.AegisCore.setState(kind); root.dataset.state = kind === "error" ? "fallback" : kind;
      $("#hx-ecg-state", root).textContent = OUTCOME[kind].ecg;
      if (!r) {
        panel.innerHTML = `<div class="hx-card hx-answer"><div class="hx-h"><span class="hx-badge"><i class="pip"></i>Connection error</span></div>
          <div class="hx-text">Could not reach the model backend. If you are on Colab, check that the notebook cell is still running, then try again.</div></div>`;
        return;
      }
      const cited = new Set((r.answer || "").match(/[A-Za-z0-9_]+_Chunk\d+/g) || []);
      panel.innerHTML = renderAnswer(r, kind) + renderPipeline(pipelineSteps(r), r) + renderClaims(r) + renderEvidence(r, cited);
      panel.scrollTop = 0;
      window.AegisCore.setNodes(r.chunks, [...cited]);
      panel.querySelectorAll("[data-scramble]").forEach(el => scramble(el, null, 700));
      requestAnimationFrame(() => {             // animate bars after first paint
        const done = [...panel.querySelectorAll(".hx-step")].filter(s => !s.classList.contains("skip")).length;
        const flow = panel.querySelector(".flow"); if (flow) flow.style.width = `${Math.max(0, done - 1) * 20}%`;
        const fill = panel.querySelector(".hx-gauge .fill"); if (fill) fill.style.width = `${Math.min(100, r.top_sim * 100)}%`;
        panel.querySelectorAll(".hx-claim .bar i").forEach(i => i.style.width = i.dataset.w + "%");
      });
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
