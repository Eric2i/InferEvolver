/* The recipe as a loop. Every frame is a function of one clock (render(t)), so the figure can pause, replay, rest on
   its final state (reduced motion, no autoplay) and be captured frame by frame.
   Data: the Qwen4-35B-A3B run's tagged versions (window.EVO.q4.ladder: plain tok/s, from v4 on the MTP range over five
   prompts) and one change that was measured slower and reverted (docs/journal.md, between v6 and v7: 379 -> 354 tok/s on the
   code prompt). The code lines are from each version's own diff. */
(() => {
  "use strict";
  const fig = document.getElementById("rl");
  if (!fig) return;
  const $ = (id) => document.getElementById(id);
  const MAX = 560;                                    // right end of the speed scale, tok/s
  const L = Object.fromEntries(window.EVO.q4.ladder.map((v) => [v.tag, v.mtp || [v.plain, v.plain]]));
  const X = window.EVO.q4.geomean_ratio.toFixed(2);

  // d: seconds. The first two rounds and the reverted one run slowly enough to read, the rest go by quickly.
  const R = [
    { tag: "v0", d: 5.2, idea: "A correct engine first", code: ["for (int j = 0; j < 32; ++j)", "  s += w[j] * x[j];"] },
    { tag: "v1", d: 5.0, idea: "Int8 kernels, repacked weights", code: ["int s = __dp4a(w0.x, a0.x, 0);", "s = __dp4a(w0.y, a0.y, s);", "s = __dp4a(w0.z, a0.z, s);"] },
    { tag: "v2", d: 2.6, idea: "Expert cache in VRAM", code: ["LayerCache &c = cache_[il];", "c.owner[k] = e;", "c.slot_of[e] = k;"] },
    { tag: "v3", d: 1.9, idea: "Weights into L2 ahead of time", code: ["asm volatile(", "  \"prefetch.global.L2 [%0];\"", "  ::\"l\"(c + off));"] },
    { tag: "v4", d: 1.9, idea: "Draft tokens with the MTP head", code: ["d = eng.mtp_draft(m, 2, pos + 1);", "eng.rollback_one();"] },
    { tag: "v5", d: 1.5, idea: "A 2-bit output head for drafts", code: ["proxy_build(lm_head_, px_.p, st_);", "int mtp_chain(int token, int pos);"] },
    { tag: "v6", d: 1.5, idea: "Batched verify kernels", code: ["for (int t = 0; t < T; ++t) {", "sc[t] = rsqrtf(ss / E + EPS);"] },
    { tag: "new", d: 5.0, lost: true, base: [379, 379], v: [354, 354], q: "On the code prompt", idea: "Fuse two expert kernels", code: ["const uint8_t *down = nullptr;", "down = ep.down;", "if (!down) return;"] },
    { tag: "v7", d: 1.4, idea: "Trim the small kernels", code: ["const int mk =", "  __reduce_max_sync(0xffffffffu, key);"] },
    { tag: "v8", d: 1.3, idea: "Replay records for the state", code: ["R[t * GDN_RW + j] = k[t][j];", "s[r] = __fmul_rn(s[r], gdec);"] },
    { tag: "v9", d: 1.4, idea: "Up to 4 verified tokens per step", code: ["gate.saw(T - 1, cn);", "p *= gate.q(T - 1, cn);"] },
    { tag: "v10", d: 1.9, idea: "Coherent expert-cache reads", code: ["sum += __expf(logits[i] - top);", "*conf = 1.f / sum;"] },
  ];
  // Both engines' answers to the English prompt open with these tokens (window.EVO.race).
  const TOK = ["The", "envelope", "arrived"];
  // Parts of a round, as fractions of it. The puck moves between the steps and is under the card during one.
  const AT = { out: [0, .07], s0: [.06, .25], a: [.25, .30], s1: [.29, .49], b: [.49, .54], s2: [.53, .71], c: [.71, .76], s3: [.75, .93], back: [.93, 1] };
  const LEAD = 0.5, TAIL = 1.6;
  let acc = LEAD, cur = null;
  for (const r of R) {
    r.t0 = acc; acc += r.d; r.t1 = acc;
    r.v = r.v || L[r.tag]; r.prev = cur; r.from = r.base || (cur && cur.v);
    if (!r.lost) cur = r;
  }
  const KEPT = R.filter((r) => !r.lost), MISS = R.find((r) => r.lost), LAST = KEPT[KEPT.length - 1];
  const END = acc + TAIL;

  const clamp = (x) => Math.min(1, Math.max(0, x));
  const inv = ([a, b], x) => clamp((x - a) / (b - a));
  const ease = (x) => x * x * (3 - 2 * x);
  const out = (x) => 1 - Math.pow(1 - x, 3);
  const mix = (a, b, p) => a + (b - a) * p;
  const pct = (v) => (v / MAX) * 100;
  const range = (v) => (v[0] === v[1] ? `${v[0]}` : `${v[0]}–${v[1]}`);
  const text = (el, s) => { if (el._s !== s) { el._s = s; el.textContent = s; } };
  const html = (el, s) => { if (el._s !== s) { el._s = s; el.innerHTML = s; } };

  /* ------------------------------------------------------------ static parts */
  $("rl-toks").innerHTML = ["llama.cpp", "engine"].map((n, i) => `<div class="${i ? "mine" : ""}"><span>${n}</span>${TOK.map((t) => `<b>${t}</b>`).join("")}</div>`).join("");
  const mine = [...fig.querySelectorAll(".rl-toks .mine b")], code = [$("rl-c0"), $("rl-c1"), $("rl-c2")];
  const steps = [0, 1, 2, 3].map((s) => fig.querySelector(`.rl-step[data-s="${s}"]`));
  $("rl-llama").style.cssText = `left:${pct(122)}%;width:${pct(19)}%`; $("rl-llamat").style.left = `${pct(131.5)}%`;
  $("rl-cap").style.left = $("rl-capt").style.left = `${pct(310)}%`;

  // The engine: one isometric plate per kept version, older ones paler. Units are those of its 174 x 172 viewBox.
  const E = { x: 87, y: 86, pitch: 8, h: 5.8, a: 44, r: 14 };
  const plan = (a, r) => {                            // a rounded square of half-side a, seen from above at 30 degrees
    const pts = [];
    for (let c = 0; c < 4; c++) for (let i = 0; i <= 12; i++) {
      const w = (c * 90 + i * 7.5) * Math.PI / 180, cx = (c === 0 || c === 3 ? 1 : -1) * (a - r), cy = (c < 2 ? 1 : -1) * (a - r);
      const u = cx + r * Math.cos(w), v = cy + r * Math.sin(w);
      pts.push([(u - v) * .866, (u + v) * .5]);
    }
    return pts;
  };
  const poly = (p) => "M" + p.map(([x, y]) => `${x.toFixed(2)} ${y.toFixed(2)}`).join("L") + "Z";
  const face = plan(E.a, E.r), xs = face.map((p) => p[0]), xl = Math.min(...xs), xr = Math.max(...xs);
  const front = face.filter(([x, y]) => y >= 0).sort((p, q) => p[0] - q[0]);
  const wall = `M${xl} 0L` + front.map(([x, y]) => `${x.toFixed(2)} ${(y + E.h).toFixed(2)}`).join("L") + `L${xr} 0Z`;
  const grad = (id, dir, stops) => `<linearGradient id="${id}" ${dir}>${stops.map(([o, c]) => `<stop offset="${o}" stop-color="${c}"/>`).join("")}</linearGradient>`;
  const H = 'x1="0" x2="1" y1="0" y2="0"', V = 'x1=".2" x2=".8" y1="0" y2="1"';
  $("rl-stack").innerHTML = `<defs>${
    grad("rl-w0", H, [[0, "#c3d9f4"], [.44, "#d9e8fa"], [.5, "#eef5fd"], [.56, "#b3cef0"], [1, "#9dbfe9"]])}${
    grad("rl-w1", H, [[0, "#2f7edb"], [.44, "#4a93e6"], [.5, "#79b2f1"], [.56, "#2069c2"], [1, "#1a5bab"]])}${
    grad("rl-t0", V, [[0, "#f3f8fe"], [1, "#d6e6f9"]])}${grad("rl-t1", V, [[0, "#7db5f3"], [1, "#2a78d6"]])}${
    grad("rl-dg", V, [[0, "#ffffff"], [1, "#d3e5fb"]])}
    <radialGradient id="rl-sh"><stop offset="0" stop-color="#1c3f6b" stop-opacity=".3"/><stop offset=".6" stop-color="#1c3f6b" stop-opacity=".13"/><stop offset="1" stop-color="#1c3f6b" stop-opacity="0"/></radialGradient></defs>
    <ellipse id="rl-shade" rx="92" ry="50" fill="url(#rl-sh)"/><path class="foot" id="rl-foot" d="${poly(face)}" transform="translate(${E.x} ${E.y})"/>` +
    KEPT.map(() => `<g><path d="${wall}" fill="url(#rl-w0)"/><path d="${poly(face)}" fill="url(#rl-t0)"/><g><path d="${wall}" fill="url(#rl-w1)"/><path d="${poly(face)}" fill="url(#rl-t1)"/></g><path class="rim" d="${poly(plan(E.a - .6, E.r - .6))}" opacity=".55"/></g>`).join("") +
    `<path id="rl-die" d="${poly(plan(19, 6))}" fill="url(#rl-dg)"/>`;
  const plates = [...$("rl-stack").querySelectorAll(":scope > g")];
  const past = KEPT.slice(0, -1).map((r) => { const i = document.createElement("i"); i.style.left = `${pct(r.v[1])}%`; $("rl-past").append(i); return i; });
  // the fans: textures and their mapping onto the render, as in assets/gpu.js
  const FANS = [[17.642, 31.681, 25.853, 48.582, [.954, -.0346, -.0346, 1.0494]], [46.883, 27.09, 24.507, 46.053, [.9385, -.0374, -.0374, 1.0671]], [74.018, 24.676, 22.972, 43.169, [.9213, -.039, -.039, 1.0871]]];
  const fans = FANS.map(([l, t, w, h, m], i) => {
    const s = document.createElement("span"), a = document.createElement("i"), b = document.createElement("i");
    s.className = "rl-fan";
    s.style.cssText = `left:${l}%;top:${t}%;width:${w}%;height:${h}%;transform:matrix(${m},0,0)`;
    a.style.backgroundImage = `url(assets/gpu-fan-${i + 1}.webp)`; b.style.backgroundImage = `url(assets/gpu-fan-${i + 1}-blur.webp)`;
    s.append(a, b); $("rl-gpu").append(s);
    return { s, a, b };
  });

  /* ------------------------------------------------------------ tracks, from the laid-out boxes */
  const loop = $("rl-loop"), svg = $("rl-wires"), NS = "http://www.w3.org/2000/svg";
  let T = {}, puck, feeds = [];
  const box = (el) => {
    let x = 0, y = 0;
    for (let e = el; e && e !== loop; e = e.offsetParent) { x += e.offsetLeft; y += e.offsetTop; }
    return { l: x, t: y, r: x + el.offsetWidth, b: y + el.offsetHeight, x: x + el.offsetWidth / 2, y: y + el.offsetHeight / 2 };
  };
  function path(cls, d) { const p = document.createElementNS(NS, "path"); p.setAttribute("class", cls); p.setAttribute("d", d); svg.append(p); return p; }
  function draw() {
    svg.replaceChildren();
    const [p, w, c, m] = steps.map(box), e = box($("rl-engine")), md = box(fig.querySelector(".rl-model > img")), g = box($("rl-gpu"));
    const wide = md.r < p.l, IN = 14, r = 16, gap = wide ? 11 : 9;
    const line = (d, at = .5) => { const tr = path("track", d), gl = path("glow", d), len = tr.getTotalLength(); 
      // a chevron along the way, so the direction reads on a still frame too
      const q = tr.getPointAtLength(len * at), q2 = tr.getPointAtLength(len * at + 1), dir = Math.atan2(q2.y - q.y, q2.x - q.x) * 180 / Math.PI;
      if (len > 60) path("dir", "M-4 -6L3 0L-4 6").setAttribute("transform", `translate(${q.x} ${q.y}) rotate(${dir})`);
      return { tr, gl, len };
    };
    const mid = (p.b + m.t) / 2;                                   // the two lanes run level with the space between the cards
    feeds = wide
      ? [path("feed", `M${md.r + 12} ${p.y}H${p.l}`), path("feed", `M${g.r + 8} ${m.y}H${m.l}`)]
      : [path("feed", `M${p.x} ${md.b + 7}V${p.t}`), path("feed", `M${m.x} ${g.t - 5}V${m.b}`)];
    const top = wide ? p.t + 30 : p.y, bot = wide ? m.b - 30 : m.y;
    const core = e.l + (e.r - e.l) * .3;                          // under the plates, so a short stack is reached too
    T = {
      out: line(`M${core} ${mid - gap}H${p.x + r}Q${p.x} ${mid - gap} ${p.x} ${mid - gap - r}V${p.b - IN}`),
      a: line(`M${p.r - IN} ${top}H${w.l + IN}`),
      b: line(`M${w.x} ${w.b - IN}V${c.t + IN}`),
      c: line(`M${c.l + IN} ${bot}H${m.r - IN}`),
      back: line(`M${m.x} ${m.t + IN}V${mid + gap + r}Q${m.x} ${mid + gap} ${m.x + r} ${mid + gap}H${core}`, wide ? .5 : .13),
    };
    puck = document.createElementNS(NS, "circle"); puck.setAttribute("class", "puck"); puck.setAttribute("r", 8); svg.append(puck);
    // the way down for a change that lost: from the Measure card to its speed on the scale
    const sc = $("rl-scale"), a = loop.getBoundingClientRect(), s = sc.getBoundingClientRect();
    T.fall = { x0: m.r - 40 + a.left - s.left, y0: m.b - 12 + a.top - s.top, x1: MISS.v[0] / MAX * s.width, y1: 43 };
  }

  /* ------------------------------------------------------------ one frame */
  function render(t) {
    t = Math.min(END, Math.max(0, t));
    const r = R.find((q) => t < q.t1) || R[R.length - 1], over = t >= r.t1, started = t >= r.t0;
    const u = over ? 1 : started ? (t - r.t0) / r.d : 0;
    const on = (k) => (over || !started ? 0 : ease(inv([AT[k][0], AT[k][0] + .025], u)) * (1 - ease(inv([AT[k][1] - .01, AT[k][1] + .02], u))));
    const lit = [on("s0"), on("s1"), on("s2"), on("s3")];
    steps.forEach((s, i) => s.style.setProperty("--on", lit[i].toFixed(3)));
    fig.classList.toggle("rest", over);

    // the engine: the last version whose round is over
    let k = -1; KEPT.forEach((q, i) => { if (t >= q.t1) k = i; });
    const now = KEPT[k], age = now ? t - now.t1 : 0;

    // 1 propose: the change, the current speed, and a dashed guess
    const p0 = inv([AT.s0[0], AT.s0[0] + .11], u), idea = r.idea;
    text($("rl-idea"), idea.slice(0, Math.ceil(idea.length * p0)));
    const cap = Math.max(r.v[1], r.from ? r.from[1] : 0) * 1.08, base = r.from ? r.from[1] / cap : 0;
    const guess = ease(inv([AT.s0[0] + .08, AT.s0[1] - .03], u)) * Math.max(.22, r.lost ? .2 : r.v[1] / cap - base);
    $("rl-now").style.width = `${base * 78}%`;
    $("rl-guess").style.cssText = `width:${guess * 78}%;opacity:${guess > .02 ? 1 : 0}`;

    // 2 write
    const all = r.code.join("\n"), n = Math.round(all.length * inv([AT.s1[0], AT.s1[1] - .025], u)), lines = all.slice(0, n).split("\n");
    code.forEach((c, i) => {
      const s = (n ? lines[i] || "" : "").replace(/&/g, "&amp;").replace(/</g, "&lt;");
      html(c, s + (lit[1] > .3 && n < all.length && i === lines.length - 1 ? '<i class="car"></i>' : ""));
    });

    // 3 check: the engine's tokens appear one by one under llama.cpp's
    const p2 = inv([AT.s2[0] + .02, AT.s2[1] - .035], u) * TOK.length;
    mine.forEach((b, i) => { const q = clamp((p2 - i) * 2); b.style.opacity = q; b.style.transform = `translateY(${(1 - out(q)) * 6}px)`; });

    // 4 measure: both run on the card, then the verdict
    const go = inv([AT.s3[0] + .02, AT.s3[1] - .06], u), W = 56;
    text($("rl-mq"), r.q || (r.from ? "Is it faster on your GPU?" : "How fast is it on your GPU?"));
    text($("rl-an"), r.from ? r.prev.tag : ""); text($("rl-bn"), r.tag);
    const bar = (el, num, v) => {
      const q = v ? out(go) : 0;
      el.style.width = `${q * (v ? v[1] / cap : 0) * W}%`;
      text(num, v && go >= 1 ? range(v) : "");   // only measured numbers are ever shown
    };
    bar($("rl-ab"), $("rl-av"), r.from); bar($("rl-bb"), $("rl-bv"), r.v);
    const said = go >= 1;
    $("rl-bb").classList.toggle("lost", !!r.lost && said);
    const vd = $("rl-verdict"), vp = inv([AT.s3[1] - .06, AT.s3[1] - .02], u);
    text(vd, r.lost ? "reverted" : "kept"); vd.classList.toggle("no", !!r.lost);
    vd.style.opacity = said ? vp : 0; vd.style.transform = `scale(${mix(.8, 1, out(vp))})`;

    // the puck and the light behind it
    let seen = false;
    for (const key of ["out", "a", "b", "c", "back"]) {
      const q = inv(AT[key], u), S = T[key];
      const live = !over && started && u >= AT[key][0] && u < AT[key][1] && !(key === "back" && r.lost);
      const head = ease(q) * S.len, after = clamp((u - AT[key][1]) / .06), tail = live ? Math.max(0, head - 90) : S.len;
      const len = live ? head - tail : 0;
      S.gl.style.strokeDasharray = `${len} ${S.len * 2}`; S.gl.style.strokeDashoffset = -tail; S.gl.style.opacity = live ? 1 - after : 0;
      if (live) { const pt = S.tr.getPointAtLength(head); puck.setAttribute("cx", pt.x); puck.setAttribute("cy", pt.y); seen = true; }
    }
    puck.style.opacity = seen ? 1 : 0;
    feeds.forEach((f, i) => { f.style.opacity = mix(.45, 1, lit[i ? 3 : 0]); f.style.stroke = lit[i ? 3 : 0] > .5 ? "var(--s1)" : ""; f.style.strokeDashoffset = -((t * 30) % 9) * (lit[i ? 3 : 0] > .02 ? 1 : 0); });

    // the fans turn only while the card measures; each run ends on a whole turn, where the still image takes over
    const w0 = r.t0 + (AT.s3[0]) * r.d, w1 = r.t0 + (AT.s3[1] + .05) * r.d, f = clamp((t - w0) / (w1 - w0)), spin = started && f > 0 && f < 1;
    const ang = 360 * Math.max(2, Math.round((w1 - w0) * 3)) * ease(f), fast = clamp(4 * f * (1 - f) * 1.3 - .25);
    for (const { s, a, b } of fans) { s.style.visibility = spin ? "visible" : "hidden"; a.style.transform = b.style.transform = `rotate(${ang}deg)`; b.style.opacity = fast; }

    // the core
    const pop = now && t < LAST.t1 + 1 ? Math.sin(clamp(age / .45) * Math.PI) : 0;
    const land = now ? out(clamp(age / .5)) : 0, count = now ? k + land : 0, base0 = E.y + count * E.pitch / 2;
    let top = E.y;
    plates.forEach((g, i) => {
      const q = i < k ? 1 : i === k ? land : 0, y = base0 - i * E.pitch - E.h - (1 - q) * 30;
      g.setAttribute("transform", `translate(${E.x} ${y.toFixed(2)})`); g.style.opacity = q;
      g.children[2].style.opacity = i > k ? 0 : Math.max(0, 1 - (count - 1 - i) / 6);
      if (i === k) top = y;
    });
    const die = $("rl-die"), shade = $("rl-shade");
    die.setAttribute("transform", `translate(${E.x} ${top.toFixed(2)})`); die.style.opacity = land;
    shade.setAttribute("cx", E.x); shade.setAttribute("cy", base0 + 8); shade.style.opacity = now ? (k ? 1 : land) : 0;
    $("rl-foot").style.opacity = $("rl-empty").style.opacity = k > 0 ? 0 : 1 - land;
    const ver = $("rl-ver"), fin = now === LAST && age > .55;
    html(ver, !now ? "" : fin ? `<b>${X}×</b>llama.cpp` : now.tag);
    ver.style.top = `${(top - 41) * $("rl-engine").offsetWidth / 174 - 40}px`; ver.style.opacity = now ? 1 : 0; ver.style.transform = `scale(${1 + .1 * (fin ? Math.sin(clamp((age - .55) / .4) * Math.PI) : pop)})`;

    // the scale
    const mv = ease(clamp(age / .55)), a = now && now.prev ? now.prev.v : [0, 0], b = now ? now.v : [0, 0];
    const lo = mix(a[0], b[0], mv), hi = mix(a[1], b[1], mv), mark = $("rl-mark");
    mark.style.cssText = `left:calc(${pct(lo)}% - 7px);width:calc(${pct(hi - lo)}% + 14px);opacity:${now ? 1 : 0}`;
    const lab = $("rl-label");
    html(lab, now ? `<b>${range(b)}</b> ${now.tag}` : "");
    const half = (lab.offsetWidth / 2 / $("rl-scale").offsetWidth) * 100;
    lab.style.left = `${Math.min(100 - half, Math.max(half, pct((lo + hi) / 2)))}%`;
    past.forEach((el, i) => { el.style.opacity = i < k ? .5 : 0; });

    // the change that lost falls onto the scale and stays there as a hollow ring
    const fall = clamp((t - (MISS.t0 + AT.s3[1] * MISS.d)) / .75), F = T.fall, drop = $("rl-drop");
    drop.style.opacity = fall > 0 ? 1 : 0;
    drop.style.left = `${mix(F.x0, F.x1, ease(fall))}px`; drop.style.top = `${mix(F.y0, F.y1, fall * fall)}px`;
  }

  /* ------------------------------------------------------------ clock and controls */
  const btn = $("rl-btn");
  let t = END, raf = 0, last = 0, held = false, begun = false;
  const label = () => text(btn, raf ? "Pause" : t >= END ? "Replay" : "Play");
  function tick(ts) {
    t += Math.min(.1, (ts - last) / 1000); last = ts;
    render(t);
    raf = t < END ? requestAnimationFrame(tick) : 0;
    if (!raf) label();
  }
  function play() { if (raf) return; if (t >= END) t = 0; begun = true; last = performance.now(); raf = requestAnimationFrame(tick); label(); }
  function stop() { cancelAnimationFrame(raf); raf = 0; label(); }
  btn.addEventListener("click", () => { if (raf) { held = true; stop(); } else { held = false; play(); } });
  draw(); render(t); label();
  new ResizeObserver(() => { draw(); render(t); }).observe(loop);
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches && !/[?&]still/.test(location.search))
    new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) { if (raf) stop(); }
      else if (!held && (!begun || t < END)) play();
    }, { threshold: .35 }).observe(fig);
  fig.recipe = { render: (x) => { t = x; held = true; stop(); render(x); }, END, R };
})();
