/* Liquid glass over the race (WebGL, liquidglass). The stage is the root: it holds the race canvas and, as direct
   children, the two stat pills. The canvas is not marked data-dynamic; site.js fires "race:paint"
   after each repaint and the glass re-renders only then, so an idle stage costs nothing. Without WebGL, or if
   anything here fails, the pills keep their frosted CSS glass. */
const stage = document.getElementById("race-stage");
const canvas = document.getElementById("race-canvas");

function webglOK() {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch { return false; }
}

async function start() {
  if (!stage || !canvas || !webglOK()) return;
  if (document.fonts) await document.fonts.ready;
  const { LiquidGlass } = await import("./vendor/liquidglass.js");
  // Drop the CSS glass first: the library captures each pill's content as it is styled at init.
  stage.classList.add("lg");
  let inst;
  try {
    inst = await LiquidGlass.init({ root: stage, glassElements: stage.querySelectorAll(":scope > .glass") });
  } catch (err) {
    stage.classList.remove("lg");
    throw err;
  }
  canvas.addEventListener("race:paint", () => inst.markChanged(canvas));
  inst.markChanged();
}

start().catch((err) => console.warn("InferEvolver: liquid glass unavailable, using CSS glass.", err));
