const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const nodePath = require("node:path");

const path = process.env.TEXT_SIZE_LIB ||
  nodePath.resolve(__dirname, "../../../../academic-hub/academic_notes/Excalidraw/Lib/text-size-lib.js");
if (!fs.existsSync(path)) throw new Error("Set TEXT_SIZE_LIB to the text-size-lib.js path");
const T = vm.runInNewContext(fs.readFileSync(path, "utf8") + "\n;TEXTSIZE;", {}, {filename: path});

// A white w x h image; each band is [y0, height] drawn black across x in [x0, x1).
function image(w, h, bands, x0 = 100, x1 = w - 100) {
  const g = new Uint8Array(w * h).fill(255);
  for (const [y, bh] of bands) for (let r = y; r < y + bh && r < h; r++) g.fill(0, r * w + x0, r * w + x1);
  return g;
}
const near = (a, b, tol) => assert.ok(a !== null && Math.abs(a - b) <= tol, `${a} != ${b} (+-${tol})`);
const lines = (n, bh = 24, y0 = 100, gap = 20) => Array.from({length: n}, (_, i) => [y0 + i * (bh + gap), bh]);

test("body lines of 24 px set the estimate; a larger title does not", () => {
  const r = T.estimateTextBandPx(image(1000, 750, [[30, 40], ...lines(6)]), 1000, 750);
  near(r.px, 24, 1);
});

test("a footer strip of small text is ignored", () => {
  const r = T.estimateTextBandPx(image(1000, 750, [...lines(6), [720, 8]]), 1000, 750);
  near(r.px, 24, 1);
});

test("a tall figure block is not counted as text", () => {
  const r = T.estimateTextBandPx(image(1000, 750, [[60, 300], ...lines(3, 24, 400)]), 1000, 750);
  near(r.px, 24, 1);
});

test("a blank slide has no estimate", () => {
  const r = T.estimateTextBandPx(image(1000, 750, []), 1000, 750);
  assert.equal(r.px, null);
});

test("a slide with only a footer has no estimate", () => {
  const r = T.estimateTextBandPx(image(1000, 750, [[720, 8]]), 1000, 750);
  assert.equal(r.px, null);
});

test("the estimate scales with the image size", () => {
  const bands = lines(6).map(([y, h]) => [2 * y, 2 * h]);
  const r = T.estimateTextBandPx(image(2000, 1500, bands), 2000, 1500);
  near(r.px, 48, 2);
});
