/* The GPU's spinning fans. GPUFans.attach(img) wraps a copy of the GPU render (assets/gpu.webp) and lays a rotor over
   each fan: a front-on texture (assets/gpu-fan-N.webp, cut from the render by build/gpu_fans.py) turning inside a box
   that a CSS matrix() maps onto the fan's ellipse, so the spin follows the card's perspective. The hub caps stay in
   the base image. A motion-blurred copy fades in at speed, and the rotors stop on a whole turn so they line up with
   the still image, which shows again at rest.
   The subtitle's GPU spins up as the pointer comes near (or on a tap) and its wind blows the words after it away;
   the recipe drives its own GPU (assets/recipe.js). */
(() => {
  "use strict";
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;

  // From build/gpu_fans.py: each rotor's box in % of the image, and the 2x2 map from its circle to the fan's ellipse.
  const FANS = [{"l": 17.642, "t": 31.681, "w": 25.853, "h": 48.582, "m": [0.954, -0.0346, -0.0346, 1.0494]}, {"l": 46.883, "t": 27.09, "w": 24.507, "h": 46.053, "m": [0.9385, -0.0374, -0.0374, 1.0671]}, {"l": 74.018, "t": 24.676, "w": 22.972, "h": 43.169, "m": [0.9213, -0.039, -0.039, 1.0871]}];
  const MAX = 1500;   // deg/s at full speed
  const BRAKE = 700;  // deg/s², the hardest the coast-down may brake to stop on a whole turn
  const smooth = (e0, e1, x) => { const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0))); return t * t * (3 - 2 * t); };

  function attach(img) {
    const wrap = document.createElement("span");
    wrap.className = "gpu-wrap";
    img.replaceWith(wrap);
    wrap.appendChild(img);
    const ctl = { wrap, setTarget() {}, kick() {} };
    if (reduce) return ctl;

    const sharp = [], blur = [];
    FANS.forEach((f, i) => {
      const box = document.createElement("span");
      box.className = "gpu-fan";
      box.style.cssText = `left:${f.l}%;top:${f.t}%;width:${f.w}%;height:${f.h}%;transform:matrix(${f.m.join(",")},0,0)`;
      const a = document.createElement("i"), b = document.createElement("i");
      a.style.backgroundImage = `url(assets/gpu-fan-${i + 1}.webp)`;
      b.style.backgroundImage = `url(assets/gpu-fan-${i + 1}-blur.webp)`;
      b.className = "blur";
      box.append(a, b);
      wrap.appendChild(box);
      sharp.push(a); blur.push(b);
    });

    let angle = 0, speed = 0, want = 0, kickUntil = 0, mark = null, brake = 0, last = 0, raf = 0;
    function draw() {
      const r = `rotate(${angle % 360}deg)`, o = smooth(350, 1000, speed);
      for (const e of sharp) e.style.transform = r;
      for (const e of blur) { e.style.transform = r; e.style.opacity = o; }
    }
    function tick(now) {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      const target = Math.max(want, now < kickUntil ? MAX : 0);
      if (target > 0) {
        mark = null;
        speed += (target - speed) * (1 - Math.exp(-dt / (target > speed ? 0.35 : 0.6)));
        angle += speed * dt;
      } else {
        if (mark === null) {
          // brake evenly to the first whole turn the fans can reach without braking harder than BRAKE
          mark = Math.ceil((angle + speed * speed / (2 * BRAKE)) / 360) * 360;
          brake = mark > angle ? speed * speed / (2 * (mark - angle)) : 0;
        }
        speed = Math.sqrt(2 * brake * (mark - angle));
        angle += speed * dt;
        if (speed < 4 || angle >= mark - 0.25) { angle = 0; speed = 0; mark = null; }
      }
      draw();
      const on = speed > 0 || target > 0;
      wrap.classList.toggle("spinning", on);
      raf = on ? requestAnimationFrame(tick) : 0;
    }
    function wake() { if (!raf) { last = performance.now(); raf = requestAnimationFrame(tick); } }
    ctl.setTarget = (v) => { want = Math.max(0, Math.min(1, v)) * MAX; if (want > 0) wake(); };
    ctl.kick = (ms) => { kickUntil = performance.now() + ms; wake(); };
    ctl.level = () => speed / MAX;
    return ctl;
  }
  window.GPUFans = { attach };

  // The subtitle: spin with the pointer's distance from the card, and let the fans' wind blow the words after it.
  const img = document.querySelector(".subtitle .gpu");
  if (!img) return;
  const sub = attach(img);
  if (reduce) return;
  const wind = blower(document.querySelector(".subtitle .blow"), sub);
  const NEAR = 170;   // px from the card where the fans start to turn
  addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch") return;
    const r = sub.wrap.getBoundingClientRect();
    const d = Math.hypot(Math.max(r.left - e.clientX, 0, e.clientX - r.right), Math.max(r.top - e.clientY, 0, e.clientY - r.bottom));
    sub.setTarget(1 - smooth(0, NEAR, d));
    if (d < NEAR) wind.wake();
  }, { passive: true });
  document.documentElement.addEventListener("pointerleave", () => sub.setTarget(0));
  sub.wrap.addEventListener("pointerdown", (e) => { if (e.pointerType !== "mouse") { sub.kick(2400); wind.wake(); } });

  /* The wind. Each letter of the words after the card leans with the fans' speed (more the nearer it is) and flutters;
     once the speed passes the letter's own threshold (lowest for the nearest letters) it is blown off along a curve,
     spinning and fading, and when the speed drops back it retraces the curve to its place. A screen reader gets the
     sentence from a hidden copy. */
  function blower(text, fan) {
    if (!text) return { wake() {} };
    const words = text.textContent;
    const hidden = document.createElement("span");
    hidden.className = "vh";
    hidden.textContent = words;
    const shown = document.createElement("span");
    shown.setAttribute("aria-hidden", "true");
    const letters = [];
    const split = (into, str) => {
      for (const part of str.split(/(\s+)/)) {
        if (!part) continue;
        if (/^\s+$/.test(part)) { into.appendChild(document.createTextNode(" ")); continue; }
        const w = document.createElement("span");
        w.className = "bw";
        for (const ch of part) {
          const c = document.createElement("span");
          c.className = "bl";
          c.textContent = ch;
          w.appendChild(c);
          letters.push({ el: c, b: 0 });
        }
        into.appendChild(w);
      }
    };
    for (const n of [...text.childNodes]) {
      if (n.nodeType === Node.TEXT_NODE) split(shown, n.textContent);
      else { const keep = n.cloneNode(false); split(keep, n.textContent); shown.appendChild(keep); }
    }
    text.replaceChildren(hidden, shown);

    const rnd = (a, b) => a + Math.random() * (b - a);
    function measure() {
      // rest positions, taken while every letter is in place
      const c = fan.wrap.getBoundingClientRect();
      const ds = letters.map((L) => {
        const r = L.el.getBoundingClientRect();
        L.dx = (r.left + r.right) / 2 - c.right; L.dy = (r.top + r.bottom) / 2 - (c.top + c.bottom) / 2;
        return Math.hypot(Math.max(L.dx, 0), L.dy);
      });
      const order = ds.map((d, i) => [d, i]).sort((a, b) => a[0] - b[0]);
      order.forEach(([d, i], rank) => {
        const L = letters[i];
        L.reach = Math.max(0.3, 1 - d / 900);                           // how hard the wind leans it
        L.th = 0.5 + 0.45 * rank / Math.max(1, letters.length - 1) + rnd(-0.04, 0.04);  // speed that blows it off
        const ux = L.dx + 160, uy = L.dy * 0.6 - 50, n = Math.hypot(ux, uy);
        L.ux = ux / n; L.uy = uy / n;
        L.dist = rnd(520, 940); L.lift = rnd(30, 110); L.spin = (Math.random() < 0.5 ? -1 : 1) * rnd(240, 620);
        L.ph = rnd(0, 6.283); L.fr = rnd(7, 13);
      });
    }
    let raf = 0, last = 0, fresh = true;
    function frame(now) {
      const dt = Math.min(0.05, (now - last) / 1000), t = now / 1000;
      last = now;
      const w = fan.level();
      let busy = w > 0.002;
      for (const L of letters) {
        L.b = w > L.th ? Math.min(1, L.b + dt * 2.4 * (w - L.th) / 0.5) : Math.max(0, L.b - dt * 1.3);
        if (L.b > 0) busy = true;
        const lean = w * L.reach, e = L.b * L.b;
        const rot = (24 * lean + Math.sin(t * L.fr + L.ph) * 7 * lean) * (1 - L.b) + L.spin * e;
        const x = L.ux * L.dist * e + 5 * lean, y = L.uy * L.dist * e - L.lift * Math.sin(L.b * Math.PI);
        L.el.style.transform = busy || L.b > 0 ? `translate(${x.toFixed(1)}px,${y.toFixed(1)}px) rotate(${rot.toFixed(1)}deg)` : "";
        L.el.style.opacity = L.b > 0.45 ? (1 - smooth(0.45, 0.95, L.b)).toFixed(3) : "";
      }
      if (busy) raf = requestAnimationFrame(frame);
      else { raf = 0; fresh = true; for (const L of letters) { L.el.style.transform = ""; L.el.style.opacity = ""; } }
    }
    return {
      wake() {
        if (raf) return;
        if (fresh) { measure(); fresh = false; }
        last = performance.now();
        raf = requestAnimationFrame(frame);
      },
    };
  }
})();
