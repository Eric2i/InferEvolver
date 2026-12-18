/* InferEvolver page: the race replay in the hero, the charts, tables and tooltips. Data: window.EVO (assets/data.js).
   The glass over the race is optional: assets/glass.js upgrades the pills when WebGL works, and it
   listens for the canvas's "race:paint" event to re-render the glass after each repaint. */
(() => {
  "use strict";
  const E = window.EVO;
  const S1 = "#2a78d6", S2 = "#d55181", INK = "#1d1d1f", INK3 = "#86868b";
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const fx = (v, d = 1) => Number(v).toFixed(d);
  const NS = "http://www.w3.org/2000/svg";

  /* ------------------------------------------------------------------ tooltip */
  const tip = $("tip");
  function showTip(html, x, y) {
    tip.innerHTML = html;
    tip.hidden = false;
    const r = tip.getBoundingClientRect();
    let left = x + 14, top = y + 14;
    if (left + r.width > innerWidth - 8) left = x - r.width - 14;
    if (top + r.height > innerHeight - 8) top = y - r.height - 14;
    tip.style.left = Math.max(8, left) + "px";
    tip.style.top = Math.max(8, top) + "px";
  }
  const hideTip = () => { tip.hidden = true; };
  function bindTip(el, html) {
    el.addEventListener("pointermove", (e) => showTip(typeof html === "function" ? html() : html, e.clientX, e.clientY));
    el.addEventListener("pointerleave", hideTip);
    el.addEventListener("focus", () => { const r = el.getBoundingClientRect(); showTip(typeof html === "function" ? html() : html, r.left + r.width / 2, r.bottom); });
    el.addEventListener("blur", hideTip);
  }
  const sw = (c, ring) => ring ? `<i style="width:9px;height:9px;border-radius:50%;display:inline-block;box-shadow:inset 0 0 0 2px ${c}"></i>`
                               : `<i style="width:9px;height:9px;border-radius:2px;display:inline-block;background:${c}"></i>`;

  /* ------------------------------------------------------------------ race */
  const GLOSS = {
    code: "Implement an LRU cache class in Python with O(1) get and put; give the full code and a short explanation.",
    math: "An arithmetic sequence has S₅ = 35 and S₁₀ = 120. Find the first term, the common difference and S₂₀, with the derivation.",
    zh_write: "Write a prose piece of about 300 characters on a spring rain in a small town south of the Yangtze.",
    science: "Why is the sky blue, and red at sunset? Explain the physics for high-school readers.",
    translate: "Translate into English a paragraph on what AI changes and the risks it brings.",
  };
  const race = (() => {
    const stage = $("race-stage"), cv = $("race-canvas"), ctx = cv.getContext("2d");
    const tabs = $("race-tabs"), promptEl = $("race-prompt");
    const pv = { llama: $("v-llama"), evo: $("v-evo") }, ps = { llama: $("s-llama"), evo: $("s-evo") };
    const ENG = [{ k: "llama", name: "llama.cpp", short: "llama.cpp", c: S2 }, { k: "evo", name: "InferEvolver engine", short: "InferEvolver", c: S1 }];
    let MONO = '13px ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, "PingFang SC", "Noto Sans Mono CJK SC", monospace';
    let LH = 19.5, PAD = 16, IN = 18;
    const HOLD = 2600;
    let BOT = 120;   // the newest line stays above the pills
    let W = 0, H = 0, dpr = 1, cur = 0, t0 = 0, tNow = 0, raf = 0, playing = false, visible = true, auto = !reduce;
    let lastPill = 0, pausedAt = null;
    const widths = new Map();
    let st = null;   // per-engine layout state for the current domain

    E.race.forEach((d, i) => {
      const b = document.createElement("button");
      b.type = "button"; b.role = "tab"; b.setAttribute("aria-selected", i === 0);
      b.innerHTML = `${esc(d.domain)}<small>${fx(d.ratio, 2)}× faster</small>`;
      b.addEventListener("click", () => { auto = false; select(i, true); });
      tabs.appendChild(b);
    });

    function cw(ch) {
      let w = widths.get(ch);
      if (w === undefined) { w = ctx.measureText(ch).width; widths.set(ch, w); }
      return w;
    }
    function fresh() {
      const d = E.race[cur];
      const o = {};
      for (const e of ENG) o[e.k] = { run: d[e.k], idx: 0, lines: [""], w: 0, done: false };
      return o;
    }
    function maxW() { return (W - PAD * 3) / 2 - IN * 2; }
    function push(s, text) {   // append text to an engine's wrapped lines (word wrap, char wrap for long words / CJK)
      const mw = maxW();
      for (const ch of text) {
        if (ch === "\n") { s.lines.push(""); s.w = 0; continue; }
        const w = cw(ch);
        if (s.w + w > mw && s.lines[s.lines.length - 1].length) {
          const line = s.lines[s.lines.length - 1];
          const sp = line.lastIndexOf(" ");
          if (ch !== " " && sp > 0 && sp > line.length - 24 && /[\x00-\x7f]/.test(ch)) {
            const head = line.slice(0, sp), tail = line.slice(sp + 1);
            s.lines[s.lines.length - 1] = head;
            s.lines.push(tail);
            s.w = [...tail].reduce((a, c) => a + cw(c), 0);
          } else { s.lines.push(""); s.w = 0; }
          if (ch === " ") continue;
        }
        s.lines[s.lines.length - 1] += ch; s.w += w;
      }
    }
    function advance(t) {   // feed every chunk that has arrived by time t (ms since the request)
      for (const e of ENG) {
        const s = st[e.k], ch = s.run.chunks;
        while (s.idx < ch.length && ch[s.idx][0] <= t) { push(s, ch[s.idx][1]); s.idx++; }
        s.done = s.idx >= ch.length;
      }
    }
    function resize() {
      const r = stage.getBoundingClientRect();
      dpr = Math.min(2, window.devicePixelRatio || 1);
      W = r.width; H = r.height;
      const pill = document.getElementById("pill-l").getBoundingClientRect();
      BOT = Math.max(40, r.bottom - pill.top - PAD + 12);
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const narrow = W < 640;
      PAD = narrow ? 10 : 16; IN = narrow ? 12 : 18; LH = narrow ? 16 : 19.5;
      MONO = MONO.replace(/^\d+px/, narrow ? "11px" : "13px");
      ctx.font = MONO; widths.clear();
      if (st) { const t = tNow; st = fresh(); advance(t); }
      paint();
    }
    function rr(x, y, w, h, r) { ctx.beginPath(); ctx.roundRect(x, y, w, h, r); }
    function paint() {
      if (!st) return;
      ctx.fillStyle = "#f5f5f7"; ctx.fillRect(0, 0, W, H);
      const colW = (W - PAD * 3) / 2;
      ENG.forEach((e, k) => {
        const s = st[e.k], x = PAD + k * (colW + PAD), y = PAD, h = H - PAD * 2;
        ctx.fillStyle = "#ffffff"; rr(x, y, colW, h, 16); ctx.fill();
        // header: who, then the clock
        ctx.fillStyle = e.c; ctx.beginPath(); ctx.arc(x + IN + 4.5, y + 26, 4.5, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = INK; ctx.font = '600 13px -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif';
        ctx.fillText(colW < 300 ? e.short : e.name, x + IN + 16, y + 30.5);
        const ch = s.run.chunks, first = ch[0][0], last = ch[ch.length - 1][0];
        let clock;
        if (s.done) clock = colW < 300 ? `${fx(last / 1000, 2)} s` : `done · ${fx(last / 1000, 2)} s`;
        else if (tNow < first) clock = "prefill";
        else clock = `${fx(tNow / 1000, 2)} s`;
        ctx.font = '12px ui-monospace, "SF Mono", Menlo, Consolas, monospace'; ctx.fillStyle = INK3; ctx.textAlign = "right";
        ctx.fillText(clock, x + colW - IN, y + 30.5); ctx.textAlign = "left";
        // progress through this engine's own answer
        const frac = s.idx / ch.length;
        ctx.fillStyle = "#ececf0"; rr(x + IN, y + 44, colW - IN * 2, 3, 1.5); ctx.fill();
        if (frac > 0) { ctx.fillStyle = e.c; rr(x + IN, y + 44, Math.max(3, (colW - IN * 2) * frac), 3, 1.5); ctx.fill(); }
        // the text, newest line at the bottom of the window once it fills up
        ctx.font = MONO; ctx.fillStyle = INK;
        const top = y + 70, bottom = y + h - BOT, rows = Math.max(1, Math.floor((bottom - top) / LH));
        const L = s.lines, start = Math.max(0, L.length - rows);
        ctx.save(); rr(x, y + 52, colW, h - 52, 16); ctx.clip();
        for (let i = start; i < L.length; i++) ctx.fillText(L[i], x + IN, top + (i - start) * LH + 13);
        if (!s.done && tNow >= first) {   // caret in the engine's colour
          const cx = x + IN + Math.min(s.w, maxW()), cy = top + (L.length - 1 - start) * LH;
          ctx.fillStyle = e.c; ctx.fillRect(cx + 1, cy + 1, 7, 15);
        }
        if (start > 0) {   // fade the lines scrolling out at the top
          const g = ctx.createLinearGradient(0, y + 52, 0, top + 18);
          g.addColorStop(0, "rgba(255,255,255,1)"); g.addColorStop(1, "rgba(255,255,255,0)");
          ctx.fillStyle = g; ctx.fillRect(x, y + 52, colW, top + 18 - (y + 52));
        }
        ctx.restore();
      });
      cv.dispatchEvent(new Event("race:paint"));
    }
    function pills(force) {
      const now = performance.now();
      if (!force && now - lastPill < 120) return;
      lastPill = now;
      for (const e of ENG) {
        const s = st[e.k], ch = s.run.chunks, first = ch[0][0];
        if (s.done) {
          pv[e.k].textContent = fx(s.run.decode, 0);
          ps[e.k].textContent = `${s.run.tokens} tokens · first token ${fx(s.run.ttft, 2)} s`;
        } else if (s.idx >= 8) {
          const rate = (s.idx - 1) / ((tNow - first) / 1000);
          pv[e.k].textContent = fx(rate, 0);
          ps[e.k].textContent = `${s.idx} tokens · ${fx(tNow / 1000, 2)} s`;
        } else {
          pv[e.k].textContent = "0";
          ps[e.k].textContent = tNow < first ? "prefill" : `${s.idx} tokens`;
        }
      }
    }
    const endT = () => Math.max(...ENG.map((e) => { const c = E.race[cur][e.k].chunks; return c[c.length - 1][0]; }));
    function frame(now) {
      raf = 0;
      if (!playing || !visible) return;
      tNow = now - t0;
      advance(tNow);
      paint(); pills(false);
      if (tNow > endT()) {
        pills(true);
        if (tNow > endT() + HOLD) {
          if (auto) { select((cur + 1) % E.race.length, true); return; }
          playing = false; return;
        }
      }
      raf = requestAnimationFrame(frame);
    }
    function play() {
      st = fresh(); tNow = 0; t0 = performance.now(); playing = true; pausedAt = null;
      if (!raf) raf = requestAnimationFrame(frame);
    }
    function finish() {   // reduced motion: show the end state at once
      st = fresh(); tNow = endT(); advance(tNow); paint(); pills(true); playing = false;
    }
    function select(i, go) {
      cur = i;
      [...tabs.children].forEach((b, j) => b.setAttribute("aria-selected", j === i));
      const d = E.race[i], g = GLOSS[d.id];
      const p = d.prompt.split("\n")[0];
      promptEl.innerHTML = `<b>Prompt</b> ${esc(p)}${g ? ` <span>(${esc(g)})</span>` : ""}`;
      if (go && !reduce) play(); else finish();
    }
    $("replay").addEventListener("click", () => { auto = false; play(); });
    new ResizeObserver(() => resize()).observe(stage);
    new IntersectionObserver((ents) => {
      const v = ents[0].isIntersecting;
      if (v === visible) return;
      visible = v;
      if (!v) { pausedAt = performance.now(); }
      else if (playing) { if (pausedAt) t0 += performance.now() - pausedAt; pausedAt = null; if (!raf) raf = requestAnimationFrame(frame); }
    }, { threshold: 0.05 }).observe(stage);
    document.fonts && document.fonts.ready.then(() => { widths.clear(); if (st) resize(); });
    select(0, true);
    return { canvas: cv, stage };
  })();
  window.EvoRace = race;

  /* ------------------------------------------------------------------ horizontal bar pairs */
  function hbars(el, rows, vmax) {
    el.classList.add("pre");
    for (const r of rows) {
      const row = document.createElement("div");
      row.className = "hrow"; row.tabIndex = 0;
      row.innerHTML = `<span class="hlab">${esc(r.label)}</span>
        <span class="hpair">
          <span class="hbar a"><i style="width:${(r.a / vmax) * 88}%"></i>${fx(r.a, 1)}</span>
          <span class="hbar b"><i style="width:${(r.b / vmax) * 88}%"></i>${fx(r.b, 1)}</span>
        </span>
        <span class="hratio">${fx(r.a / r.b, 2)}×</span>`;
      row.setAttribute("aria-label", r.aria);
      bindTip(row, r.tip);
      el.appendChild(row);
    }
    const io = new IntersectionObserver((ents) => {
      if (ents[0].isIntersecting) { el.classList.remove("pre"); io.disconnect(); }
    }, { threshold: 0.3 });
    io.observe(el);
  }

  const Q = E.q4;
  hbars($("q4-bars"), Q.domains.map((d) => ({
    label: d.domain, a: d.evo, b: d.llama,
    aria: `${d.domain}: InferEvolver ${fx(d.evo)} tok/s, llama.cpp ${fx(d.llama)} tok/s, ${fx(d.ratio, 2)}×`,
    tip: `<b>${esc(d.domain)}</b> · ${fx(d.ratio, 2)}×<br>
      <span class="k">${sw(S1)} InferEvolver ${fx(d.evo)} tok/s</span> · <span class="k">${sw(S2)} llama.cpp ${fx(d.llama)}</span>
      <small>Drafts accepted ${Math.round(d.accept * 100)}% · first token ${fx(d.ttft_evo, 2)} s vs ${fx(d.ttft_llama, 2)} s</small>
      <small>Output tokens ${d.tokens_evo} vs ${d.tokens_llama} · first run ${fx(d.cold_evo)} vs ${fx(d.cold_llama)} tok/s</small>`,
  })), 600);

  /* Qwen4 quality benchmarks */
  (() => {
    const t = $("q4-qtable");
    const sc = (v, n) => `${v} <small>${fx(v / n * 100)}%</small>`;
    t.innerHTML = `<thead><tr><th>Benchmark</th><th>Problems</th><th>llama.cpp solved</th><th>InferEvolver solved</th><th>McNemar p</th></tr></thead><tbody>${
      Q.quality.map((q) => `<tr><th>${esc(q.set)}</th><td>${q.n}</td><td>${sc(q.llama[0], q.n)}</td><td>${sc(q.evo[0], q.n)}</td><td>${fx(q.p, 3)}</td></tr>`).join("")
    }</tbody>`;
  })();

  /* ------------------------------------------------------------------ svg helpers */
  function el(tag, attrs, parent, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function svgBox(container, w, h, label) {
    const s = el("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": label });
    container.appendChild(s);
    return s;
  }
  function nearestTip(svg, pts, html) {   // hover anywhere on the plot: the nearest point within reach
    svg.addEventListener("pointermove", (e) => {
      const r = svg.getBoundingClientRect(), vb = svg.viewBox.baseVal;
      const x = (e.clientX - r.left) / r.width * vb.width, y = (e.clientY - r.top) / r.height * vb.height;
      let best = null, bd = 1e9;
      for (const p of pts) { const d = Math.hypot(p.x - x, (p.y - y) * 0.6); if (d < bd) { bd = d; best = p; } }
      pts.forEach((p) => p.dot && p.dot.setAttribute("r", p.r));
      if (best && bd < 40) { best.dot && best.dot.setAttribute("r", best.r + 2); showTip(html(best), e.clientX, e.clientY); }
      else hideTip();
    });
    svg.addEventListener("pointerleave", () => { pts.forEach((p) => p.dot && p.dot.setAttribute("r", p.r)); hideTip(); });
  }

  /* ------------------------------------------------------------------ progress plot
     Speed over the run in hours. o.points: {x, y, lo?, hi? (a range bar), ...}, which the engine line steps
     through; o.refs: llama.cpp and the NTP bound, a line at lo or a band from lo to hi. */
  function progress(box, o) {
    const w = 1000, h = 380, x0 = 56, x1 = 960, y0 = 330, y1 = 40;
    const X = (v) => x0 + v / o.xmax * (x1 - x0), Y = (v) => y0 - (v - o.ymin) / (o.ymax - o.ymin) * (y0 - y1);
    const s = svgBox(box, w, h, o.aria);
    for (const v of o.yticks) { el("line", { class: "grid", x1: x0, x2: x1, y1: Y(v), y2: Y(v) }, s); el("text", { class: "ax", x: x0 - 10, y: Y(v) + 4, "text-anchor": "end" }, s, v); }
    o.xticks.forEach((v, i) => el("text", { class: "ax", x: X(v), y: y0 + 22, "text-anchor": "middle" }, s, i === o.xticks.length - 1 ? `${v} h` : v));
    el("text", { class: "ax", x: x0 - 10, y: y1 - 14, "text-anchor": "end" }, s, "tok/s");
    // references, labelled at the right end where no point sits
    for (const r of o.refs) {
      if (r.hi !== undefined) el("rect", { x: x0, y: Y(r.hi), width: x1 - x0, height: Y(r.lo) - Y(r.hi), fill: r.color, opacity: 0.16 }, s);
      else el("line", r.dash ? { x1: x0, x2: x1, y1: Y(r.lo), y2: Y(r.lo), stroke: r.color, "stroke-width": 1.5, "stroke-dasharray": "5 5" }
        : { x1: x0, x2: x1, y1: Y(r.lo), y2: Y(r.lo), stroke: r.color, "stroke-width": 2 }, s);
      el("text", { x: x1 - 4, y: Y(r.lo) + 17, "text-anchor": "end" }, s, r.label);
    }
    // the engine line: a step at every version
    const st = o.points;
    let d = `M${X(st[0].x)} ${Y(st[0].y)}`;
    for (const p of st.slice(1)) d += ` H${X(p.x)} V${Y(p.y)}`;
    const path = el("path", { d, fill: "none", stroke: S1, "stroke-width": 2, "stroke-linejoin": "round" }, s);
    if (!reduce) {
      const io = new IntersectionObserver((ents) => {
        if (!ents[0].isIntersecting) return;
        io.disconnect();
        const len = path.getTotalLength();
        path.style.strokeDasharray = len; path.style.strokeDashoffset = len;
        path.getBoundingClientRect();
        path.style.transition = "stroke-dashoffset 1.6s cubic-bezier(.3,.6,.2,1)"; path.style.strokeDashoffset = 0;
      }, { threshold: 0.3 });
      io.observe(box);
    }
    const pts = o.points.map((p) => ({ d: p, x: X(p.x), y: Y(p.y), r: 4.5 }));
    for (const q of pts) {
      if (q.d.hi !== undefined) el("rect", { x: q.x - 5, y: Y(q.d.hi), width: 10, height: Math.max(4, Y(q.d.lo) - Y(q.d.hi)), rx: 4, fill: S1, opacity: 0.3 }, s);
      // with o.href every point is a link: a halo marks the one under the pointer
      const g = o.href ? el("a", { href: o.href(q.d), target: "_blank", rel: "noopener", "aria-label": o.linkLabel(q.d) }, s) : s;
      if (o.href) q.a = g;
      q.dot = el("circle", { cx: q.x, cy: q.y, r: q.r, fill: S1, stroke: "#f5f5f7", "stroke-width": 2, class: "pt" }, g);
    }
    for (const l of o.labels || []) el("text", { x: X(l.x) + (l.dx || 0), y: Y(l.y) + (l.dy || 0), "text-anchor": l.anchor || "start", class: l.bold ? "lab-b" : "" }, s, l.text);
    if (!o.href) { nearestTip(s, pts, (q) => o.tip(q.d)); return null; }

    // the marked point is redrawn on top (v7 and v8 sit 7 minutes apart), with a soft halo
    const hl = el("g", { class: "hl", "pointer-events": "none" }, s);
    const hlHalo = el("circle", { r: 13.5, class: "halo" }, hl), hlDot = el("circle", { r: 6.5, fill: S1, stroke: "#f5f5f7", "stroke-width": 2 }, hl);

    // linked points: hover shows the tip and a "click" line, a click opens o.href; touch needs a second tap
    let cur = null, armed = null, kind = "mouse";
    const mark = (q) => {
      if (cur === q) return;
      cur = q;
      hl.classList.toggle("on", !!q);
      if (q) for (const c of [hlHalo, hlDot]) { c.setAttribute("cx", q.x); c.setAttribute("cy", q.y); }
      s.style.cursor = q ? "pointer" : "";
      o.onMark && o.onMark(q ? pts.indexOf(q) : -1);
    };
    const tipAt = (q, foot) => {
      const r = q.dot.getBoundingClientRect();
      showTip(o.tip(q.d) + (foot ? `<span class="go">${foot}</span>` : ""), r.left + r.width / 2, r.top + r.height / 2);
    };
    const nearest = (e) => {
      const r = s.getBoundingClientRect(), vb = s.viewBox.baseVal;
      const x = (e.clientX - r.left) / r.width * vb.width, y = (e.clientY - r.top) / r.height * vb.height;
      let best = null, bd = 1e9;
      for (const p of pts) { const d = Math.hypot(p.x - x, (p.y - y) * 0.6); if (d < bd) { bd = d; best = p; } }
      return bd < 40 ? best : null;
    };
    const foot = (q) => `${kind === "mouse" ? "Click" : "Tap again"} to open the ${esc(q.d.v.tag)} commit on GitHub ↗`;
    s.addEventListener("pointerdown", (e) => { kind = e.pointerType || "mouse"; });
    s.addEventListener("pointermove", (e) => {
      if (e.pointerType !== "mouse") return;
      kind = "mouse";
      const q = nearest(e); mark(q);
      if (q) showTip(o.tip(q.d) + `<span class="go">${foot(q)}</span>`, e.clientX, e.clientY); else hideTip();
    });
    s.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") { mark(null); hideTip(); } });
    s.addEventListener("click", (e) => {
      const a = e.target.closest && e.target.closest("a");
      const q = a ? pts.find((p) => p.a === a) : e.detail === 0 ? null : nearest(e);
      if (a) e.preventDefault();
      if (!q) { if (kind !== "mouse") { mark(null); hideTip(); armed = null; } return; }
      if (kind !== "mouse" && e.detail !== 0 && armed !== q) { armed = q; mark(q); tipAt(q, foot(q)); return; }
      armed = null;
      window.open(o.href(q.d), "_blank", "noopener");
    });
    for (const q of pts) {
      q.a.addEventListener("focus", () => { mark(q); tipAt(q, `Press Enter to open the ${esc(q.d.v.tag)} commit on GitHub ↗`); });
      q.a.addEventListener("blur", () => { mark(null); hideTip(); });
    }
    return { pts, mark, tipAt };
  }

  /* Qwen4: one point per tagged version (plain decoding until v4, then MTP drafts: a bar over the five prompts).
     Every point, and every tag under the chart, opens that version's commit in the engine repository. */
  (() => {
    const hrs = E.q4_hours, R4 = E.q4_refs;
    const REPO = "https://github.com/Eric2i/InferEvolver-Qwen4-35B-A3B-RTX5080";
    const commit = (v) => `${REPO}/commit/${v.tag}`;
    const pts = Q.ladder.map((v) => ({ v, x: hrs[v.tag], y: v.mtp ? (v.mtp[0] + v.mtp[1]) / 2 : v.plain, lo: v.mtp ? v.mtp[0] : undefined, hi: v.mtp ? v.mtp[1] : undefined }));
    const f0 = pts[0], fl = pts[pts.length - 1], m4 = pts.find((p) => p.v.mtp);
    const rail = $("q4-tags");
    const chips = [];
    const plot = progress($("q4-ladder"), {
      xmax: 24, xticks: [0, 6, 12, 18, 24], ymin: 0, ymax: 600, yticks: [0, 200, 400, 600],
      aria: `Decode speed of each tagged version of the Qwen4-35B-A3B engine: ${f0.v.plain} tok/s at v0, ${fl.v.mtp[0]}–${fl.v.mtp[1]} tok/s with MTP drafts at v10, against llama.cpp at ${R4.llama_bench[0]}–${R4.llama_bench[1]} tok/s and a theoretical NTP (next-token prediction) bound of ${R4.roofline_tok_s} tok/s. Each point links to that version's commit.`,
      refs: [{ lo: R4.llama_bench[0], hi: R4.llama_bench[1], color: S2, label: `llama.cpp ${R4.llama_bench[0]}–${R4.llama_bench[1]}` },
             { lo: R4.roofline_tok_s, color: INK3, dash: true, label: `theoretical NTP bound ≈${R4.roofline_tok_s}` }],
      points: pts,
      labels: [{ x: f0.x, y: f0.y, dx: 18, dy: 4, text: `v0 · ${f0.v.plain}, correct` },
               { x: m4.x, y: m4.v.mtp[0], dx: 10, dy: 22, text: "v4 · MTP drafts" },
               { x: fl.x, y: fl.v.mtp[1], dx: -12, dy: -2, anchor: "end", bold: true, text: `v10 · ${fl.v.mtp[0]}–${fl.v.mtp[1]}` }],
      tip: (p) => `<b>${esc(p.v.tag)}</b> · ${fx(p.x, 1)} h after v0<br>${p.v.mtp
        ? `<span class="k">${sw(S1)} MTP ${p.v.mtp[0]}–${p.v.mtp[1]} tok/s</span>${p.v.plain ? ` · plain ${p.v.plain}` : ""}`
        : `<span class="k">${sw(S1)} ${p.v.plain} tok/s</span>, plain decoding`}<small>${esc(p.v.note)}</small>`,
      href: (p) => commit(p.v),
      linkLabel: (p) => `${p.v.tag}: open its commit on GitHub`,
      onMark: (i) => chips.forEach((c, j) => c.classList.toggle("on", j === i)),
    });
    // the tag rail under the chart: one link per version; hovering a tag lights its point
    rail.insertAdjacentHTML("beforeend", `<span class="tags-label"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>Every version on GitHub</span>`);
    plot.pts.forEach((q, i) => {
      const a = document.createElement("a");
      a.className = "tag"; a.href = commit(q.d.v); a.target = "_blank"; a.rel = "noopener"; a.textContent = q.d.v.tag;
      a.setAttribute("aria-label", `${q.d.v.tag}: open its commit on GitHub`);
      const on = () => { plot.mark(q); plot.tipAt(q); }, off = () => { plot.mark(null); hideTip(); };
      a.addEventListener("pointerenter", on); a.addEventListener("pointerleave", off);
      a.addEventListener("focus", on); a.addEventListener("blur", off);
      rail.appendChild(a); chips.push(a);
    });
  })();

  /* ------------------------------------------------------------------ Qwen4 table */
  (() => {
    const t = $("q4-table");
    t.innerHTML = `<thead><tr><th>Domain</th><th>llama.cpp tok/s</th><th>InferEvolver tok/s</th><th>Speedup</th><th>First token, s <small>llama.cpp / InferEvolver</small></th><th>First run <small>llama.cpp / InferEvolver</small></th><th>Output tokens <small>llama.cpp / InferEvolver</small></th><th>Drafts accepted</th></tr></thead><tbody>${
      Q.domains.map((d) => `<tr><th>${esc(d.domain)}</th><td>${fx(d.llama)}</td><td>${fx(d.evo)}</td><td><b>${fx(d.ratio, 2)}×</b></td><td>${fx(d.ttft_llama, 2)} / ${fx(d.ttft_evo, 2)}</td><td>${fx(d.cold_llama)} / ${fx(d.cold_evo)}</td><td>${d.tokens_llama} / ${d.tokens_evo}</td><td>${Math.round(d.accept * 100)}%</td></tr>`).join("")
    }<tr><th>Geometric mean</th><td>${fx(Q.geomean_llama)}</td><td>${fx(Q.geomean_evo)}</td><td><b>${fx(Q.geomean_ratio, 2)}×</b></td><td></td><td></td><td></td><td></td></tr></tbody>`;
  })();

  /* copy BibTeX */
  $("copy-bib").addEventListener("click", async (e) => {
    try { await navigator.clipboard.writeText($("bib").textContent); e.target.textContent = "Copied"; }
    catch { e.target.textContent = "Select and copy"; }
    setTimeout(() => { e.target.textContent = "Copy"; }, 1600);
  });
})();
