/* The recipe: a model and a GPU (the inputs, stacked) feed InferEvolver, which writes a CUDA engine.
   The wires are drawn into #rc-wires from the laid-out positions (and redrawn when the stage resizes): one branch from
   each input merging into a trunk that enters the chamber, and one wire from the chamber to the engine. Wide screens
   flow left to right; narrow ones top to bottom.
   One cycle: the inputs feed the chamber; while it works the GPU's fans spin (GPUFans, assets/gpu.js) and the badge
   by the engine counts up to the measured speed-up over llama.cpp (window.EVO.q4.geomean_ratio), the engine's glow
   rising with it; then the engine is done. Only the final number is a measurement: the count is a reveal. It plays
   only while on screen. With reduced motion, or without JS, the page shows the finished state written in the HTML. */
(() => {
  "use strict";
  const fig = document.getElementById("recipe");
  if (!fig) return;
  const stage = document.getElementById("rc-stage"), svg = document.getElementById("rc-wires");
  const xEl = document.getElementById("rc-x");
  const q = (s) => fig.querySelector(s);
  const modelImg = q(".rc-model img"), evoImg = q(".rc-evo img"), engineImg = q(".rc-engine img"), gpuImg = q(".rc-gpu .gpu");
  const fans = window.GPUFans && gpuImg ? window.GPUFans.attach(gpuImg) : null;
  const gpuBox = fans ? fans.wrap : gpuImg;
  const PURPLE = "#615ced", GREEN = "#76b900", BLUE = "#0071e3";

  /* ---------------------------------------------------------------- wires */
  // Layout box relative to the stage (offsets ignore transforms, so the floating animation does not move the wires).
  function box(el) {
    let x = 0, y = 0;
    for (let e = el; e && e !== stage; e = e.offsetParent) { x += e.offsetLeft; y += e.offsetTop; }
    return { l: x, t: y, r: x + el.offsetWidth, b: y + el.offsetHeight, cx: x + el.offsetWidth / 2, cy: y + el.offsetHeight / 2 };
  }
  const NS = "http://www.w3.org/2000/svg";
  function add(cls, d, color, isHead) {
    const p = document.createElementNS(NS, "path");
    p.setAttribute("class", `${isHead ? "head" : "w"} ${cls}`);
    p.setAttribute("d", d);
    p.setAttribute(isHead ? "fill" : "stroke", color);
    svg.appendChild(p);
  }
  const headRight = (x, y) => `M${x - 11} ${y - 6.5}L${x} ${y}L${x - 11} ${y + 6.5}Z`;
  const headDown = (x, y) => `M${x - 6.5} ${y - 11}L${x} ${y}L${x + 6.5} ${y - 11}Z`;
  function draw() {
    svg.replaceChildren();
    const m = box(modelImg), g = box(gpuBox), e = box(evoImg), n = box(engineImg);
    if (e.l > Math.max(m.r, g.r)) {
      // left to right: each input's right side curves into a trunk level with the chamber's centre
      const T = { x: e.l - 14, y: e.cy };
      const M = { x: Math.max(m.r, g.r) + (T.x - Math.max(m.r, g.r)) * 0.58, y: T.y };
      for (const [b, c] of [[m, PURPLE], [g, GREEN]]) {
        const S = { x: b.r + 12, y: b.cy }, k = (M.x - S.x) * 0.55;
        add("in", `M${S.x} ${S.y}C${S.x + k} ${S.y} ${M.x - k} ${M.y} ${M.x} ${M.y}`, c);
      }
      add("in", `M${M.x} ${M.y}L${T.x - 12} ${T.y}`, BLUE);
      add("in", headRight(T.x, T.y), BLUE, true);
      // chamber to engine: one level line, halfway between the two images' centres (they differ in height)
      const y2 = (e.cy + n.cy) / 2, x2 = n.l - 14;
      add("out", `M${e.r + 14} ${y2}L${x2 - 12} ${y2}`, GREEN);
      add("out", headRight(x2, y2), GREEN, true);
    } else {
      // top to bottom: each input's label bottom curves into a trunk above the chamber
      const mi = box(q(".rc-model")), gi = box(q(".rc-gpu")), ei = box(q(".rc-evo"));
      const sy = Math.max(mi.b, gi.b) + 10, T = { x: e.cx, y: e.t - 12 };
      const M = { x: T.x, y: sy + (T.y - sy) * 0.55 };
      for (const [b, c] of [[m, PURPLE], [g, GREEN]]) {
        const S = { x: b.cx, y: sy }, k = (M.y - S.y) * 0.6;
        add("in", `M${S.x} ${S.y}C${S.x} ${S.y + k} ${M.x} ${M.y - k} ${M.x} ${M.y}`, c);
      }
      add("in", `M${M.x} ${M.y}L${T.x} ${T.y - 12}`, BLUE);
      add("in", headDown(T.x, T.y), BLUE, true);
      const S2 = { x: e.cx, y: ei.b + 12 }, T2 = { x: n.cx, y: n.t - 12 };
      add("out", `M${S2.x} ${S2.y}L${T2.x} ${T2.y - 12}`, GREEN);
      add("out", headDown(T2.x, T2.y), GREEN, true);
    }
  }
  draw();
  new ResizeObserver(draw).observe(stage);

  /* ---------------------------------------------------------------- the cycle */
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const X = (window.EVO && window.EVO.q4 && window.EVO.q4.geomean_ratio) || 2.34;
  xEl.textContent = `${X.toFixed(2)}×`;
  function show(p) {
    xEl.textContent = `${(X * p).toFixed(2)}×`;
    engineImg.style.setProperty("--p", (0.12 + 0.88 * p).toFixed(3));
  }
  function phase(p) {
    fig.classList.remove("feed", "evolve", "done");
    if (p) fig.classList.add(p);
  }

  // One run at a time: bumping `run` makes every pending wait of the old run throw, which ends its loop.
  let run = 0;
  const wait = (ms, id) => new Promise((ok, stop) => setTimeout(() => (id === run ? ok() : stop()), ms));
  const count = (ms, id) => new Promise((ok, stop) => {
    const t0 = performance.now();
    const step = (now) => {
      if (id !== run) return stop();
      const t = Math.min(1, (now - t0) / ms);
      show(1 - Math.pow(1 - t, 2.2));          // ease out: quick gains first, then the long tail
      t < 1 ? requestAnimationFrame(step) : ok();
    };
    requestAnimationFrame(step);
  });
  async function play(id) {
    try {
      for (;;) {
        phase("feed"); fans && fans.setTarget(0.5);
        await wait(450, id);                    // let the badge fade out before it resets to zero
        show(0);
        await wait(1050, id);
        phase("evolve"); fans && fans.setTarget(1);
        await count(4600, id);
        phase("done"); fans && fans.setTarget(0);
        await wait(3200, id);
        phase(null);
        await wait(600, id);
      }
    } catch { /* superseded */ }
  }
  new IntersectionObserver(([en]) => {
    run++;
    if (en.isIntersecting) { fig.classList.add("on"); play(run); }
    else { fig.classList.remove("on"); phase(null); fans && fans.setTarget(0); show(1); }
  }, { threshold: 0.3 }).observe(fig);
})();
