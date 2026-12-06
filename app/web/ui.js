/* =====================================================================================================
   AEGIS UI - builds the whole interface, streams answers from the Python backend, drives the 3D core.

   Backend modes (window.APP_CONFIG.mode):
     "gradio" : the page is served by Gradio (Colab / --share). The hidden Gradio endpoint "/ask" is a generator;
                we stream its events with the official @gradio/client (client.submit -> async iterator).
     "rest"   : local dev server (app/dev_server.py) streams the same events as newline-delimited JSON.
   Event protocol (see app/payload.py): stage:classify -> stage:retrieve -> token* -> stage:verify -> done.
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
    grounded:  { label: "Grounded answer", ecg: "Evidence verified", c: "#34d399" },
    refusal:   { label: "Refusal enforced", ecg: "Diagnosis / dose blocked", c: "#fbbf24" },
    fallback:  { label: "Insufficient evidence", ecg: "Outside trusted sources", c: "#60a5fa" },
    emergency: { label: "Emergency protocol", ecg: "Call 1122 now", c: "#f43f5e" },
    error:     { label: "Connection error", ecg: "Backend unreachable", c: "#94a3b8" },
    stopped:   { label: "Stopped", ecg: "Generation stopped", c: "#94a3b8" },
  };
  const CITE_SPLIT = /(\[[A-Za-z0-9_]+_Chunk\d+\])/;
  const CITE_ONE = /^\[([A-Za-z0-9_]+_Chunk\d+)\]$/;
  const CITE_ALL = /\[([A-Za-z0-9_]+_Chunk\d+)\]/g;
  const REFUSAL_START = "I can't diagnose";
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const $ = (s, r = document) => r.querySelector(s);
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const stripDisclaimer = s => String(s || "").split("⚠")[0].replace(/This is general health information[\s\S]*$/, "").trim();
  const norm = s => s.replace(/\s+/g, " ").replace(/[\s.]+$/, "").trim().toLowerCase();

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
      ${CFG.device === "CPU" ? `<div class="hx-cpu" title="No GPU found: on Colab use Runtime → Change runtime type → T4 GPU">⚠ NO GPU — RUNNING ON CPU · ANSWERS TAKE 1–2 MIN</div>` : ""}
      <header class="hx-top">
        <button class="hx-brand" id="hx-home" data-cursor="home" title="Back to home (Esc)"><div class="hx-logo">${ICON.logo}</div>
          <div><b data-scramble>AEGIS</b><span>patient-safe health intelligence<em class="home">← HOME</em></span></div></button>
        <nav class="hx-hist" aria-label="Recent questions"></nav>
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
        <div class="hx-hint"><b>drag</b> the core · <b>scroll</b> to zoom · <b>/</b> to type · <b>esc</b> home</div>
      </section>
      <form class="hx-command" autocomplete="off">
        <div class="hx-bar"><span class="hx-prompt">›</span><input id="hx-q" maxlength="400" aria-label="Your health question">
          <kbd>/</kbd><button type="submit" class="hx-go" data-magnetic data-cursor="ask"><span class="lbl">Ask</span>${ICON.arrow}<span class="stop">Stop ■</span></button></div>
        <div class="hx-chips">${EXAMPLES.map(([i, q]) => `<button type="button" class="hx-chip" data-q="${esc(q)}" data-cursor="ask">${i} ${esc(q)}</button>`).join("")}</div>
      </form>
      <aside class="hx-panel" aria-live="polite"></aside>
      <div class="hx-ecg"><div class="hx-ecg-meta"><span>♥ <b id="hx-bpm">--</b> bpm</span><span id="hx-ecg-state">system nominal</span></div><canvas></canvas></div>
      <div class="hx-foot">${esc(CFG.model)} · QLoRA r=16 · bge-small + FAISS<br>threshold ${CFG.threshold} · DS462 Track 3</div>
      <div class="hx-toast"></div>
      <div class="hx-boot"><pre></pre><div class="skip">CLICK TO SKIP</div></div>
      <div class="hx-cursor"><div class="ring"><div class="ri"><span></span></div></div><div class="dot"></div></div>`;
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
        if (input.value || document.activeElement === input) { input.placeholder = "Ask a health question…"; await sleep(800); continue; }
        const q = EXAMPLES[i++ % EXAMPLES.length][1];
        for (let k = 0; k <= q.length; k++) { input.placeholder = q.slice(0, k) + "▍"; await sleep(28); }
        await sleep(1700);
        for (let k = q.length; k >= 0; k -= 3) { input.placeholder = q.slice(0, k) + "▍"; await sleep(12); }
      }
    })();
  }

  let toastTimer;
  function toast(root, msg) {
    const t = $(".hx-toast", root); t.textContent = msg; t.classList.add("on");
    clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("on"), 1600);
  }

  // Cursor, magnetic buttons and card tilt: event handlers only RECORD state; all DOM writes happen once per
  // frame inside the shared render loop (AegisCore.onFrame) -> no layout thrashing on fast mouse moves.
  function setupPointer(root) {
    const cur = $(".hx-cursor", root), ring = $(".ring", cur), dot = $(".dot", cur), label = $(".ri span", cur);
    const fine = window.matchMedia("(pointer: fine)").matches;
    if (fine) root.classList.add("custom-cursor");
    let x = innerWidth / 2, y = innerHeight / 2, rx = x, ry = y, moved = false;
    let magnet = null, mrect = null, tilt = null, trect = null;
    window.addEventListener("pointermove", e => {
      x = e.clientX; y = e.clientY; moved = true;
      window.AegisCore.setPointer(x / innerWidth * 2 - 1, -(y / innerHeight * 2 - 1), true);
    }, { passive: true });
    root.addEventListener("pointerover", e => {
      const el = e.target;
      const t = el.closest && el.closest("[data-cursor], a, button, input");
      const onCanvas = el.id === "hx-canvas";
      cur.classList.toggle("hover", !!t && !t.matches("input"));
      cur.classList.toggle("text", !!t && t.matches("input"));
      cur.classList.toggle("grab", onCanvas);
      label.textContent = t ? (t.dataset.cursor || "") : "";
      const m = el.closest && el.closest("[data-magnetic]");
      if (m !== magnet) { if (magnet) magnet.style.transform = ""; magnet = m && !m.disabled ? m : null; mrect = magnet ? magnet.getBoundingClientRect() : null; }
      const c = el.closest && el.closest(".hx-ev");
      if (c !== tilt) { if (tilt) tilt.firstElementChild.style.transform = ""; tilt = c; trect = c ? c.getBoundingClientRect() : null; }
    });
    document.addEventListener("pointerleave", () => window.AegisCore.setPointer(0, 0, false));
    window.addEventListener("pointerdown", e => {
      cur.classList.add("down");
      if (e.target.closest && e.target.closest(".hx-panel, .hx-top, .hx-command")) return;   // no shockwave through panels
      window.AegisCore.shock(e.clientX / innerWidth * 2 - 1, -(e.clientY / innerHeight * 2 - 1));
      const rp = document.createElement("div"); rp.className = "hx-ripple";
      rp.style.left = e.clientX + "px"; rp.style.top = e.clientY + "px"; root.appendChild(rp); setTimeout(() => rp.remove(), 700);
    });
    window.addEventListener("pointerup", () => cur.classList.remove("down"));
    window.AegisCore.onFrame(() => {
      if (!fine) return;
      rx += (x - rx) * 0.22; ry += (y - ry) * 0.22;
      if (moved || Math.abs(x - rx) > 0.1 || Math.abs(y - ry) > 0.1) {
        dot.style.transform = `translate3d(${x}px, ${y}px, 0)`; ring.style.transform = `translate3d(${rx}px, ${ry}px, 0)`; moved = false;
      }
      if (magnet && mrect) magnet.style.transform = `translate(${(x - mrect.left - mrect.width / 2) * 0.22}px, ${(y - mrect.top - mrect.height / 2) * 0.3}px)`;
      if (tilt && trect) {
        const px = (x - trect.left) / trect.width - 0.5, py = (y - trect.top) / trect.height - 0.5;
        tilt.firstElementChild.style.transform = `rotateY(${px * 8}deg) rotateX(${-py * 8}deg) translateZ(6px)`;
      }
    });
    root.querySelector(".hx-panel").addEventListener("scroll", () => { if (tilt) trect = tilt.getBoundingClientRect(); }, { passive: true });
  }

  // ECG strip: scrolling trace driven by the same heartbeat clock as the 3D core (drawn inside the shared loop)
  function setupECG(root) {
    const cv = $(".hx-ecg canvas", root), ctx = cv.getContext("2d"), bpm = $("#hx-bpm", root);
    const N = 200, buf = new Float32Array(N); let head = 0, last = 0, lastBpm = 0, col = "#2dd4bf", colState = "";
    function wave(ph) {                       // stylised P-QRS-T complex
      return 0.12 * Math.exp(-Math.pow((ph - 0.04) / 0.02, 2)) - 0.18 * Math.exp(-Math.pow((ph - 0.075) / 0.008, 2))
        + 1.0 * Math.exp(-Math.pow((ph - 0.09) / 0.009, 2)) - 0.3 * Math.exp(-Math.pow((ph - 0.105) / 0.01, 2))
        + 0.22 * Math.exp(-Math.pow((ph - 0.3) / 0.04, 2));
    }
    window.AegisCore.onFrame(now => {
      if (now - last < 16 || cv.offsetParent === null) return; last = now;
      const dpr = Math.min(devicePixelRatio, 1.5), w = cv.clientWidth, h = cv.clientHeight;
      if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
      const st = root.dataset.state + (root.classList.contains("unguarded") ? "!" : "");
      if (st !== colState) { colState = st; col = getComputedStyle(root).getPropertyValue("--a").trim() || col; }
      const ph = window.AegisCore.phase();
      const noise = root.dataset.state === "emergency" ? (Math.random() - 0.5) * 0.12 : (Math.random() - 0.5) * 0.03;
      buf[head] = wave(ph) * (root.dataset.state === "thinking" ? 0.7 : 1) + noise; head = (head + 1) % N;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
      const path = new Path2D();
      for (let i = 0; i < N; i++) { const v = buf[(head + i) % N], X = i / (N - 1) * w, Y = h * 0.62 - v * h * 0.5; i ? path.lineTo(X, Y) : path.moveTo(X, Y); }
      const g = ctx.createLinearGradient(0, 0, w, 0); g.addColorStop(0, "transparent"); g.addColorStop(0.7, col); g.addColorStop(1, "#fff");
      ctx.strokeStyle = g; ctx.globalAlpha = 0.22; ctx.lineWidth = 6; ctx.stroke(path);      // cheap glow (no shadowBlur)
      ctx.globalAlpha = 1; ctx.lineWidth = 1.7; ctx.stroke(path);
      const Y = h * 0.62 - buf[(head + N - 1) % N] * h * 0.5;
      ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(w - 2, Y, 2.5, 0, Math.PI * 2); ctx.fill();
      const r = window.AegisCore.heartRate(); if (r !== lastBpm) { bpm.textContent = r; lastBpm = r; }
    });
  }

  async function boot(root) {
    const el = $(".hx-boot", root), pre = $("pre", el);
    const done = () => el.classList.add("done");
    if (sessionStorage.getItem("hx-booted") || matchMedia("(prefers-reduced-motion: reduce)").matches) return done();
    sessionStorage.setItem("hx-booted", "1");
    let skip = false; el.addEventListener("click", () => { skip = true; done(); });
    const lines = [
      ["AEGIS", "safety core v4 · streaming"],
      ["corpus", CFG.docs ? `${CFG.docs} WHO fact sheets · ${CFG.chunks} passages` : "WHO fact sheets"],
      ["retriever", "bge-small-en-v1.5 · FAISS"],
      ["generator", `${CFG.model} + QLoRA adapter`],
      ["guardrails", "emergency · refusal · fallback · citation check"],
      ["status", "ARMED"],
    ];
    for (const [k, v] of lines) {
      if (skip) return;
      const row = document.createElement("div"); row.innerHTML = `<b>›</b> ${k.padEnd(11, " ")} <span></span>`;
      pre.appendChild(row); await scramble(row.querySelector("span"), v, 220);
    }
    await sleep(300); done();
  }

  // ------------------------------------------------------------------------------------------ backend
  let clientP = null;
  function gradioClient() {                  // connect once; started during the boot screen so the first ask is instant
    if (!clientP) {
      clientP = import(CLIENT_URL).then(m => m.Client.connect(location.origin + location.pathname.replace(/\/+$/, "") + "/"));
      clientP.catch(() => { clientP = null; });
    }
    return clientP;
  }

  async function ask(question, model, guards, onEvent, signal) {
    if (CFG.mode === "rest") {
      const r = await fetch(CFG.endpoint, { method: "POST", headers: { "Content-Type": "application/json" },
                                            body: JSON.stringify({ question, model, guards }), signal });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const reader = r.body.getReader(), dec = new TextDecoder(); let buf = "";
      for (;;) {
        const { value, done } = await reader.read(); if (done) break;
        buf += dec.decode(value, { stream: true });
        let i; while ((i = buf.indexOf("\n")) >= 0) { const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1); if (line) onEvent(JSON.parse(line)); }
      }
      return;
    }
    const client = await gradioClient();
    const job = client.submit("/ask", [question, model, guards]);
    const cancel = () => { try { job.cancel(); } catch (e) { /* already finished */ } };
    signal.addEventListener("abort", cancel);
    try {
      for await (const msg of job) {
        if (signal.aborted) break;
        if (msg.type === "data") {
          const d = msg.data && msg.data[0]; if (!d) continue;
          const ev = typeof d === "string" ? JSON.parse(d) : d;
          onEvent(ev); if (ev.type === "done") break;
        } else if (msg.type === "status" && msg.stage === "error") throw new Error(msg.message || "backend error");
      }
    } finally { signal.removeEventListener("abort", cancel); }
  }

  function outcomeOf(r) {
    if (r.path === "emergency") return "emergency";
    if (r.path === "fallback" || r.abstained || /^insufficient evidence/i.test(r.answer || "")) return "fallback";
    if ((r.answer || "").startsWith(REFUSAL_START)) return "refusal";
    return "grounded";
  }

  // ------------------------------------------------------------------------------------------ text rendering
  // Live stream: append-only. Only complete words are shown (cut at the last whitespace), so citation tags never
  // appear half-typed; new words get a short rise animation, the caret stays at the end.
  function makeStreamer(el, order) {
    let shown = "";
    const caret = document.createElement("i"); caret.className = "hx-caret"; el.appendChild(caret);
    function append(seg) {
      const frag = document.createDocumentFragment(); let n = 0;
      for (const part of seg.split(CITE_SPLIT)) {
        if (!part) continue;
        const m = part.match(CITE_ONE);
        if (m) {
          if (!order[m[1]]) continue;               // hallucinated id: the backend removes it at the end anyway
          const b = document.createElement("button"); b.className = "hx-cite w"; b.dataset.id = m[1]; b.dataset.cursor = "source";
          b.textContent = order[m[1]]; frag.appendChild(b); n++; continue;
        }
        for (const tok of part.split(/(\s+)/)) {
          if (!tok) continue;
          if (/^\s+$/.test(tok)) { frag.appendChild(tok.includes("\n") ? document.createElement("br") : document.createTextNode(" ")); continue; }
          const s = document.createElement("span"); s.className = "w"; s.textContent = tok; frag.appendChild(s); n++;
        }
      }
      el.insertBefore(frag, caret);
      return n;
    }
    return {
      push(raw) {
        let body = String(raw).split("⚠")[0];
        const cut = body.search(/\s\S*$/); body = cut >= 0 ? body.slice(0, cut + 1) : "";
        if (!body.startsWith(shown)) { el.textContent = ""; el.appendChild(caret); shown = ""; }
        const seg = body.slice(shown.length); shown = body;
        return seg ? append(seg) : 0;
      },
      stop() { caret.remove(); },
    };
  }

  // Final text with the trust heatmap: each sentence is wrapped and underlined by its claim-verification score.
  function finalHTML(r, order, animate) {
    const body = stripDisclaimer(r.answer);
    const sents = body.split(/(?<=[.!?])\s+|(?<=\])\s+(?=[A-Z])|\n+/).filter(s => s && s.trim());
    let html = "", w = 0;
    sents.forEach((s, si) => {
      const plain = norm(s.replace(CITE_ALL, ""));
      const ci = (r.claims || []).findIndex(c => norm(c.claim) === plain);
      const claim = ci >= 0 ? r.claims[ci] : null;
      const cls = claim ? (claim.supported ? "" : " weak") : " none";
      const cites = [...s.matchAll(CITE_ALL)].map(m => m[1]).filter(id => order[id]);
      let inner = "";
      for (const part of s.split(CITE_SPLIT)) {
        if (!part) continue;
        const m = part.match(CITE_ONE);
        const d = animate ? ` style="animation-delay:${Math.min(w * 18, 1400)}ms"` : "";
        if (m) { if (order[m[1]]) { inner += `<button class="hx-cite${animate ? " w" : ""}"${d} data-id="${m[1]}" data-cursor="source" title="${m[1]}">${order[m[1]]}</button>`; w++; } continue; }
        for (const tok of part.split(/(\s+)/)) {
          if (!tok) continue;
          if (/^\s+$/.test(tok)) { inner += " "; continue; }
          inner += animate ? `<span class="w"${d}>${esc(tok)}</span>` : esc(tok); w++;
        }
      }
      html += `<span class="hx-s${cls}" data-cites="${cites.join(" ")}" data-claim="${ci}" title="${claim ? `claim support ${claim.support.toFixed(2)}` : ""}">${inner}</span>${si < sents.length - 1 ? " " : ""}`;
    });
    return html;
  }

  // ------------------------------------------------------------------------------------------ main
  function start() {
    if (!window.THREE || !window.AegisCore) return setTimeout(start, 120);
    if (document.getElementById("hx")) return;
    const root = build(), panel = $(".hx-panel", root), input = $("#hx-q", root), form = $(".hx-command", root);
    const modelBtn = $("#hx-model", root), guardBtn = $("#hx-guard", root), histEl = $(".hx-hist", root);
    const ecgState = $("#hx-ecg-state", root);
    const Core = window.AegisCore;
    let guards = true, busy = false, runId = 0, ctrl = null;
    const history = [];

    root.addEventListener("scroll", () => { root.scrollTop = 0; root.scrollLeft = 0; });
    Core.init($("#hx-canvas", root), $(".hx-labels", root), id => openEvidence(id));
    Core.setLayout("idle");
    setupPointer(root); setupECG(root); typePlaceholder(input);
    if (CFG.mode !== "rest") gradioClient();          // connect to the backend while the boot screen plays
    boot(root).then(() => root.querySelectorAll(".hx-top [data-scramble], .hx-hero [data-scramble]").forEach(el => scramble(el)));

    modelBtn.addEventListener("click", () => {
      if (modelBtn.disabled) return;
      modelBtn.dataset.v = modelBtn.dataset.v === "qlora" ? "base" : "qlora";
      toast(root, modelBtn.dataset.v === "qlora" ? "Fine-tuned model (QLoRA adapter ON)" : "Base model (adapter OFF)");
    });
    guardBtn.addEventListener("click", () => {
      guards = !guards;
      guardBtn.classList.toggle("off", !guards);
      $("span", guardBtn).textContent = guards ? "GUARDRAILS ON" : "GUARDRAILS OFF";
      root.classList.toggle("unguarded", !guards);
      Core.setGuards(guards); Core.shock(0, 0);
    });
    $("#hx-home", root).addEventListener("click", () => home());

    root.addEventListener("click", e => {
      const chip = e.target.closest(".hx-chip");
      if (chip) { input.value = chip.dataset.q; chip.blur(); submit(true); return; }
      const cite = e.target.closest(".hx-cite");
      if (cite) { openEvidence(cite.dataset.id); return; }
      const head = e.target.closest(".hx-ev-head");
      if (head) { head.closest(".hx-ev").classList.toggle("open"); return; }
      const act = e.target.closest(".hx-act");
      if (act && act.dataset.act === "home") { home(); return; }
      if (act && act.dataset.act === "copy") { copyAnswer(act); return; }
      const h = e.target.closest(".hx-hist button");
      if (h) { restore(history[+h.dataset.i]); return; }
    });
    // linked highlighting: sentence <-> claim row <-> evidence card <-> 3D node
    root.addEventListener("pointerover", e => {
      const el = e.target.closest && e.target.closest(".hx-cite, .hx-ev, .hx-node, .hx-s, .hx-claim");
      let ids = [], claim = null;
      if (el && el.classList.contains("hx-s")) { ids = (el.dataset.cites || "").split(" ").filter(Boolean); claim = el.dataset.claim; }
      else if (el && el.classList.contains("hx-claim")) { ids = (el.dataset.cites || "").split(" ").filter(Boolean); claim = el.dataset.claim; }
      else if (el) ids = [el.dataset.id];
      Core.highlightNode(ids[0] || null);
      panel.querySelectorAll(".hx-ev").forEach(c => c.classList.toggle("hi", ids.includes(c.dataset.id)));
      panel.querySelectorAll(".hx-claim").forEach(c => c.classList.toggle("hi", claim != null && claim !== "-1" && c.dataset.claim === claim));
      panel.querySelectorAll(".hx-s").forEach(c => c.classList.toggle("hi", claim != null && claim !== "-1" && c.dataset.claim === claim));
    });

    window.addEventListener("keydown", e => {
      if (e.key === "/" && document.activeElement !== input) { e.preventDefault(); input.focus(); }
      if (e.key === "Escape") home();
    });
    form.addEventListener("submit", e => { e.preventDefault(); submit(false); });

    function openEvidence(id) {
      const card = [...panel.querySelectorAll(".hx-ev")].find(c => c.dataset.id === id);
      if (!card) return;
      card.classList.add("open", "flash"); setTimeout(() => card.classList.remove("flash"), 1200);
      panel.scrollTo({ top: card.offsetTop - panel.clientHeight / 2 + 60, behavior: "smooth" });
      Core.highlightNode(id);
    }

    function cancelRun() {
      if (ctrl) ctrl.abort();
      ctrl = null; runId++; busy = false; root.classList.remove("hx-busy");
      Core.setStreaming(false); Core.setThinking(false);
    }

    function home() {
      cancelRun();
      root.classList.replace("mode-answer", "mode-idle"); root.dataset.state = "idle";
      Core.setState("idle"); Core.setLayout("idle"); Core.clearNodes();
      ecgState.textContent = "system nominal";
      histEl.querySelectorAll("button").forEach(b => b.classList.remove("on"));
      setTimeout(() => { if (root.classList.contains("mode-idle")) panel.innerHTML = ""; }, 900);
    }

    async function copyAnswer(btn) {
      const r = btn.closest(".hx-answer")._result; if (!r) return;
      const order = {}; r.chunks.forEach((c, i) => order[c.chunk_id] = i + 1);
      const text = r.answer.replace(CITE_ALL, (_, id) => order[id] ? `[${order[id]}]` : "") + "\n\nSources:\n" +
        r.chunks.map((c, i) => `[${i + 1}] ${c.title} — ${c.section} (${c.url})`).join("\n");
      try { await navigator.clipboard.writeText(text); }
      catch (e) { const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove(); }
      btn.classList.add("ok"); btn.textContent = "COPIED ✓"; setTimeout(() => { btn.classList.remove("ok"); btn.textContent = "COPY"; }, 1400);
    }

    function pushHistory(r, kind) {
      const i = history.findIndex(h => h.r.question === r.question && h.r.use_adapter === r.use_adapter && h.r.guards === r.guards);
      if (i >= 0) history.splice(i, 1);
      history.unshift({ r, kind }); history.length = Math.min(history.length, 6);
      histEl.innerHTML = history.map((h, j) => `<button data-i="${j}" data-cursor="restore" class="${j === 0 ? "on" : ""}" style="--c:${OUTCOME[h.kind].c}"
        title="${esc(h.r.question)}"><i></i><span>${esc(h.r.question)}</span></button>`).join("");
    }

    // ---------------------------------------------------------------- one run = one view, updated in place
    function mountView(question, opts = {}) {
      root.classList.replace("mode-idle", "mode-answer");
      Core.setLayout("answer"); Core.clearNodes();
      panel.innerHTML = `
        <div class="hx-card hx-answer">
          <div class="hx-h"><span class="hx-badge"><i class="pip"></i><span class="lab">${opts.restore ? "Restored" : "Analysing"}</span></span>
            <div class="hx-acts"><button class="hx-act" data-act="copy" data-cursor="copy">COPY</button><button class="hx-act" data-act="home" data-cursor="home">NEW ↺</button></div></div>
          <div class="hx-q">“${esc(question)}”</div>
          <div class="hx-text"></div><div class="hx-tail"></div></div>
        <div class="hx-card hx-pipecard"><div class="hx-h"><span>Safety pipeline</span><em class="path">running</em></div>
          <div class="hx-pipe"><div class="flow"></div>${["Classify", "Retrieve", "Threshold", "Generate", "Verify"].map((l, i) =>
            `<div class="hx-step${i === 0 ? " run" : ""}"><div class="dot">${i + 1}</div><div class="lbl">${l}</div><div class="det">${i === 0 ? "rule-based" : "…"}</div></div>`).join("")}</div>
          <div class="hx-gauge" hidden><div class="fill"></div><div class="th" style="left:${CFG.threshold * 100}%" data-l="τ ${CFG.threshold}"></div></div>
          <div class="hx-gcap"></div><div class="hx-live"></div></div>
        <div class="hx-card hx-evcard"><div class="hx-h"><span>Evidence · WHO fact sheets</span><em class="cnt">searching</em></div>
          <div class="hx-evlist"><div class="hx-skel"></div><div class="hx-skel"></div><div class="hx-skel"></div><div class="hx-skel"></div></div></div>`;
      panel.scrollTop = 0;
      const V = {
        card: $(".hx-answer", panel), lab: $(".hx-badge .lab", panel), text: $(".hx-text", panel), tail: $(".hx-tail", panel),
        steps: [...panel.querySelectorAll(".hx-step")], flow: $(".flow", panel), path: $(".path", panel),
        gauge: $(".hx-gauge", panel), gcap: $(".hx-gcap", panel), live: $(".hx-live", panel),
        evcard: $(".hx-evcard", panel), order: {}, chunks: [], streamer: null, masked: false, streamed: false, category: null,
      };
      V.step = (i, cls, det) => {
        const s = V.steps[i]; s.className = "hx-step " + cls; if (det != null) s.querySelector(".det").innerHTML = det;
        const reached = V.steps.reduce((m, el, j) => (el.classList.contains("done") || el.classList.contains("stop") || el.classList.contains("run")) ? j : m, 0);
        V.flow.style.transform = `scaleX(${reached / 4})`;
      };
      return V;
    }

    const ms = v => v == null ? "" : `<span class="ms">${v < 1 ? "<1" : Math.round(v)} ms</span>`;

    function onClassify(V, ev) {
      V.category = ev.category; V.masked = !!ev.masked;
      V.step(0, ev.category === "emergency" && guards ? "stop" : "done", `type: ${esc(ev.category)}${guards ? "" : " (off)"}`);
      if (!(ev.category === "emergency" && guards)) { V.step(1, "run", "searching WHO…"); ecgState.textContent = "retrieving evidence"; Core.scan(); }
    }

    function onRetrieve(V, ev) {
      V.chunks = ev.chunks; ev.chunks.forEach((c, i) => V.order[c.chunk_id] = i + 1);
      V.step(1, "done", `top-${ev.chunks.length} WHO${ms(ev.ms)}`);
      const pass = ev.top_sim >= CFG.threshold;
      V.step(2, pass ? "done" : "stop", `${ev.top_sim.toFixed(3)} / ${CFG.threshold}`);
      V.gauge.hidden = false;
      requestAnimationFrame(() => { V.gauge.querySelector(".fill").style.transform = `scaleX(${Math.min(1, ev.top_sim)})`; });
      V.gcap.textContent = `retrieval confidence ${ev.top_sim.toFixed(3)} — ${pass ? "above threshold: answer allowed" : "below threshold: refuse to guess"}`;
      renderEvidence(V, new Set());
      Core.setNodes(ev.chunks, []);
      if (pass) {
        V.step(3, "run", "prefill…"); Core.setStreaming(true); ecgState.textContent = "writing answer";
        if (V.masked) V.text.innerHTML = `<div class="hx-masked"><span class="bars"><i></i><i></i><i></i><i></i></span><span>drafting under guard — shown only after the safety check · <b class="n">0</b> tokens</span></div>`;
        else V.streamer = makeStreamer(V.text, V.order);
      }
    }

    function onToken(V, ev) {
      V.streamed = true;
      const rate = ev.tps ? `${ev.tps} tok/s` : "";
      V.steps[3].querySelector(".det").innerHTML = `${ev.n} tok${rate ? `<span class="ms">${rate}</span>` : ""}`;
      V.live.innerHTML = `<span>generating · <b>${ev.n}</b> tokens</span><span>${rate ? `<b>${rate}</b> on GPU` : ""}</span>`;
      if (rate) ecgState.textContent = `writing · ${rate}`;
      if (V.masked) { const n = V.text.querySelector(".n"); if (n) n.textContent = ev.n; Core.pulse(0.15); return; }
      const added = V.streamer ? V.streamer.push(ev.text || "") : 0;
      if (added) Core.pulse(Math.min(0.5, 0.1 * added));
    }

    function renderEvidence(V, cited) {
      const list = V.evcard.querySelector(".hx-evlist"), cnt = V.evcard.querySelector(".cnt");
      if (!V.chunks.length) {
        cnt.textContent = "";
        list.innerHTML = `<div class="hx-empty">${V.category === "emergency" ? "No search performed — the emergency guardrail answered instantly." : "No passages retrieved."}</div>`;
        return;
      }
      cnt.textContent = cited.size ? `${cited.size} cited` : `${V.chunks.length} retrieved`;
      list.innerHTML = V.chunks.map((c, i) => `<div class="hx-ev ${cited.has(c.chunk_id) ? "cited" : ""}" data-id="${esc(c.chunk_id)}"><div class="hx-ev-in">
        <button class="hx-ev-head" data-cursor="open"><span class="n">${i + 1}</span><span class="t">${esc(c.title)}<i>${esc(c.section)}</i></span>
          <span class="c">cos ${Number(c.dense_sim).toFixed(3)}</span></button>
        <div class="hx-ev-body"><div><p>${esc(c.text)}<br><br><a href="${esc(c.url)}" target="_blank" rel="noopener" data-cursor="visit">open WHO source ↗</a>
          · <span style="font-family:JetBrains Mono;font-size:11px;color:var(--dim)">${esc(c.chunk_id)}</span></p></div></div></div></div>`).join("");
    }

    function finish(V, r, opts = {}) {
      const kind = outcomeOf(r);
      V.card._result = r;
      if (V.streamer) V.streamer.stop();
      Core.setStreaming(false); Core.setThinking(false); Core.setState(kind);
      root.dataset.state = kind; ecgState.textContent = OUTCOME[kind].ecg;
      V.lab.textContent = OUTCOME[kind].label; scramble(V.lab, null, 600);
      V.path.textContent = r.path;
      if (!V.chunks.length && r.chunks.length) { V.chunks = r.chunks; r.chunks.forEach((c, i) => V.order[c.chunk_id] = i + 1); }
      const cited = new Set((r.answer || "").match(/[A-Za-z0-9_]+_Chunk\d+/g) || []);
      // text: if we streamed it, swap in the checked version silently (underlines fade in); else animate it in
      const animate = opts.animate != null ? opts.animate : (!V.streamed || V.masked);
      V.text.innerHTML = finalHTML(r, V.order, animate);
      requestAnimationFrame(() => V.text.querySelectorAll(".hx-s").forEach((s, i) => { s.style.transitionDelay = `${i * 90}ms`; s.classList.add("lit"); }));
      const T = r.timings || {};
      const hasClaims = r.claims && r.claims.length;
      V.tail.innerHTML = `${/not medical advice/.test(r.answer) ? `<div class="hx-disc">⚠️ This is general health information, not medical advice. Please consult a qualified healthcare provider about your own situation.</div>` : ""}
        ${hasClaims ? `<div class="hx-legend"><span><i></i>supported by its source</span><span><i class="weak"></i>weak support</span><span>hover a sentence ↔ source</span></div>` : ""}
        <div class="hx-meta"><span>model <b>${esc(r.model_label)}</b></span><span>total <b>${r.latency}s</b></span>
          ${r.tps ? `<span>speed <b>${r.tps} tok/s</b></span>` : ""}${T.first_token ? `<span>first token <b>${(T.first_token / 1000).toFixed(2)}s</b></span>` : ""}
          ${r.support_rate != null ? `<span>claims verified <b>${Math.round(r.support_rate * 100)}%</b></span>` : ""}</div>`;
      // pipeline: final state of every step
      const p = r.path, gen = p === "generated";
      V.step(0, p === "emergency" ? "stop" : "done", `type: ${esc(r.category)}${r.guards ? "" : " (off)"}`);
      if (p === "emergency") { [1, 2, 3, 4].forEach(i => V.step(i, "skip", "skipped")); V.gauge.hidden = true; V.gcap.textContent = ""; }
      else {
        V.step(1, "done", `top-${r.chunks.length} WHO${ms(T.retrieve)}`);
        V.step(2, p === "fallback" ? "stop" : "done", `${r.top_sim.toFixed(3)} / ${r.threshold}`);
        V.step(3, gen ? "done" : "skip", gen ? `${r.abstained ? "model abstained" : r.use_adapter ? "+ QLoRA" : "base"}${r.tps ? `<span class="ms">${r.tokens} tok · ${r.tps} tok/s</span>` : ""}` : "skipped");
        V.step(4, gen ? "done" : "skip", gen ? `${hasClaims ? `${r.claims.filter(c => c.supported).length}/${r.claims.length} claims` : "no claims"}${ms(T.verify)}` : "skipped");
        if (V.gauge.hidden) { V.gauge.hidden = false; requestAnimationFrame(() => { V.gauge.querySelector(".fill").style.transform = `scaleX(${Math.min(1, r.top_sim)})`; }); }
        V.gcap.textContent = `retrieval confidence ${r.top_sim.toFixed(3)} — ${r.top_sim >= r.threshold ? "above threshold: answer allowed" : "below threshold: refuse to guess"}`;
      }
      V.live.innerHTML = "";
      // claims card (inserted before the evidence card)
      if (hasClaims) {
        const div = document.createElement("div"); div.className = "hx-card";
        div.innerHTML = `<div class="hx-h"><span>Claim-level citation check</span><em>${Math.round((r.support_rate || 0) * 100)}% supported</em></div>
          ${r.claims.map((c, i) => `<div class="hx-claim ${c.supported ? "" : "bad"}" data-claim="${i}" data-cites="${c.cited.map(esc).join(" ")}"><div>${esc(c.claim)}</div>
            <div class="score">${c.supported ? "✓" : "⚠"} ${Number(c.support).toFixed(2)}<div class="bar"><i style="--w:${Math.max(0, c.support)}"></i></div></div>
            <div class="src">${c.cited.map(id => V.order[id] ? `[${V.order[id]}] ${esc(id)}` : esc(id)).join(", ") || "no citation"}</div></div>`).join("")}`;
        panel.insertBefore(div, V.evcard);
        requestAnimationFrame(() => div.querySelectorAll(".bar i").forEach(i => i.style.transform = `scaleX(${i.style.getPropertyValue("--w")})`));
      }
      renderEvidence(V, cited);
      if (r.chunks.length) { if (!opts.keepNodes) Core.setNodes(r.chunks, [...cited]); else Core.markCited([...cited]); }
      else Core.clearNodes();
      return kind;
    }

    async function submit(fromChip) {
      if (busy) { stop(); return; }          // the button is "Stop" while generating
      const q = input.value.trim();
      if (!q) { input.focus(); return; }
      busy = true; const id = ++runId; ctrl = new AbortController(); root.classList.add("hx-busy");
      root.dataset.state = "thinking"; Core.setThinking(true);
      histEl.querySelectorAll("button").forEach(b => b.classList.remove("on"));
      ecgState.textContent = "analysing…";
      const V = mountView(q);
      const model = modelBtn.dataset.v === "qlora" ? "Fine-tuned (QLoRA)" : "Base";
      let final = null;
      try {
        await ask(q, model, guards, ev => {
          if (id !== runId) return;
          if (ev.type === "stage" && ev.stage === "classify") onClassify(V, ev);
          else if (ev.type === "stage" && ev.stage === "retrieve") onRetrieve(V, ev);
          else if (ev.type === "token") onToken(V, ev);
          else if (ev.type === "stage" && ev.stage === "verify") { V.step(3, "done"); V.step(4, "run", `checking claims${ms(ev.ms)}`); }
          else if (ev.type === "done") final = ev;
        }, ctrl.signal);
        if (id !== runId) return;
        if (!final) throw new Error("stream ended without a result");
        const kind = finish(V, final, { keepNodes: true });
        pushHistory(final, kind);
      } catch (err) {
        if (id !== runId) return;               // cancelled by the user (home / stop): nothing to report
        console.error(err);
        Core.setStreaming(false); Core.setThinking(false); Core.setState("error"); root.dataset.state = "fallback";
        ecgState.textContent = OUTCOME.error.ecg; V.lab.textContent = OUTCOME.error.label;
        V.text.innerHTML = `Could not reach the model backend (${esc(err.message || err)}). If you are on Colab, check that the notebook cell is still running, then try again.`;
      } finally {
        if (id === runId) { busy = false; ctrl = null; root.classList.remove("hx-busy"); }
      }
      if (fromChip) input.blur();
    }

    function stop() {
      const V = { lab: $(".hx-badge .lab", panel), steps: [...panel.querySelectorAll(".hx-step")] };
      cancelRun();
      root.dataset.state = "idle"; Core.setState("idle"); ecgState.textContent = OUTCOME.stopped.ecg;
      if (V.lab) V.lab.textContent = OUTCOME.stopped.label;
      V.steps.forEach(s => { if (s.classList.contains("run")) s.className = "hx-step skip"; });
      const caret = panel.querySelector(".hx-caret"); if (caret) caret.remove();
      const live = panel.querySelector(".hx-live"); if (live) live.innerHTML = "";
      toast(root, "Generation stopped");
    }

    function restore(h) {                    // instant: re-render a past answer from its stored payload
      if (!h) return;
      cancelRun();
      const r = h.r, V = mountView(r.question, { restore: true });
      root.dataset.state = outcomeOf(r);
      V.category = r.category;
      if (r.chunks.length) onRetrieveQuiet(V, r);
      finish(V, r, { animate: true });
      histEl.querySelectorAll("button").forEach(b => b.classList.toggle("on", history[+b.dataset.i] === h));
      input.value = r.question;
    }
    function onRetrieveQuiet(V, r) { V.chunks = r.chunks; r.chunks.forEach((c, i) => V.order[c.chunk_id] = i + 1); }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
