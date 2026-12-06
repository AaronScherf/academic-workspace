const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const nodePath = require("node:path");

const path = process.env.LAYOUT_LIB ||
  nodePath.resolve(__dirname, "../../../../academic-hub/academic_notes/Excalidraw/Lib/layout-lib.js");
if (!fs.existsSync(path)) throw new Error("Set LAYOUT_LIB to the layout-lib.js path");
const L = vm.runInNewContext(fs.readFileSync(path, "utf8") + "\n;LAYOUT;", {}, {filename: path});
const plain = (v) => JSON.parse(JSON.stringify(v));
const near = (a, b, tol = 0.01) => assert.ok(Math.abs(a - b) <= tol, `${a} != ${b}`);
const stroke = (id, x, y, w = 20, h = 20) => ({id, x, y, width: w, height: h});

test("page ratio is US letter landscape", () => near(L.RATIO, 11 / 8.5, 1e-9));

const slide = {x: 0, y: 0, width: 435, height: 327};
test("classifyInk: none when there is no ink", () => assert.equal(L.classifyInk(slide, []).kind, "none"));

test("classifyInk: strokes mostly inside the slide are on_slide", () => {
  const r = plain(L.classifyInk(slide, [stroke("a", 100, 100), stroke("b", 300, 200)]));
  assert.equal(r.kind, "on_slide"); assert.deepEqual(r.onSlide, ["a", "b"]); assert.deepEqual(r.rest, []);
});

test("classifyInk: a neat box right of the slide, no bigger than the slide, is beside", () => {
  const r = plain(L.classifyInk(slide, [stroke("a", 100, 100), stroke("r1", 460, 20, 200, 150), stroke("r2", 500, 200, 150, 100)]));
  assert.equal(r.kind, "beside"); assert.deepEqual(r.rest, ["r1", "r2"]); assert.deepEqual(r.onSlide, ["a"]);
});

test("classifyInk: ink below or wider than the slide is complex", () => {
  assert.equal(L.classifyInk(slide, [stroke("r", 460, 20, 900, 100)]).kind, "complex");
  assert.equal(L.classifyInk(slide, [stroke("d", 50, 400, 300, 200)]).kind, "complex");
});

test("wordsFor converts pixels to inches and divides by area per word", () => {
  // a 4 x 6 in column on an 11 in wide page at 11 pt: 24 / 0.12 = 200 words
  near(L.wordsFor(400, 600, 1100), 200, 0.5);
  assert.ok(L.wordsFor(400, 600, 1100, {pt: 14}) < L.wordsFor(400, 600, 1100));
});

// ---- touching-stroke helpers (moved from Split Frames) ----
const fd = (id, x, y, w, h) => ({id, type: "freedraw", x, y, width: w, height: h});

test("buildAdjacency links strokes whose boxes touch or come within 8 px", () => {
  const els = [fd("a", 0, 0, 20, 20), fd("b", 25, 0, 20, 20), fd("c", 100, 0, 20, 20)];
  assert.deepEqual(plain(L.buildAdjacency(els)), [[1], [0], []]);
});

test("sidesAt: a stroke spanning the cut follows its touching neighbours", () => {
  const els = [fd("e1", 1500, 580, 20, 40), fd("e2", 1530, 585, 25, 35), fd("rad", 1495, 590, 131, 110)];
  assert.deepEqual(plain(L.sidesAt(els, L.buildAdjacency(els), 640)), ["U", "U", "U"]);
});

test("sidesAt: neighbours on both sides fall back to the stroke's own centre", () => {
  const els = [fd("above", 0, 600, 20, 60), fd("below", 0, 680, 20, 60), fd("mid", 5, 650, 10, 40)];
  assert.deepEqual(plain(L.sidesAt(els, L.buildAdjacency(els), 668)), ["U", "L", "L"]);
});

test("cutCost counts touching pairs placed on different sides", () => {
  const els = [fd("a", 0, 0, 20, 20), fd("b", 25, 0, 20, 20), fd("c", 50, 0, 20, 20)];
  const adj = L.buildAdjacency(els);
  assert.equal(L.cutCost(adj, ["U", "U", "L"]), 1);
  assert.equal(L.cutCost(adj, ["U", "U", "U"]), 0);
});

// ---- planPages ----
// A block of small strokes on a 30 px grid (20 px strokes, 10 px apart, so none touch).
const block = (prefix, x0, y0, cols, rows, limit = Infinity) => {
  const out = [];
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols && out.length < limit; c++)
    out.push(stroke(`${prefix}-${r}-${c}`, x0 + c * 30, y0 + r * 30));
  return out;
};
const slide3 = {x: -212, y: 42, width: 435, height: 327};
// slide 3 of scratch_new: 213 strokes beside the slide (reaching 1.27u right of it), 787 below
const slide3Ink = () => [...block("band", 240, 50, 18, 12, 213), ...block("low", -243, 390, 80, 20, 787)];
const noOverlap = (pages) => pages.every((a, i) => pages.every((b, j) => j <= i ||
  a.frame.y + a.frame.h <= b.frame.y || b.frame.y + b.frame.h <= a.frame.y ||
  a.frame.x + a.frame.w <= b.frame.x || b.frame.x + b.frame.w <= a.frame.x));
const idsOf = (plan, kind) => plain(plan.pages).filter(pg => pg.kind === kind).flatMap(pg => pg.strokeIds);

// ---- canvas scale (design 2026-11-23) ----
const P = L.PAPER_LETTER;
const sl = (textPx, w = 400, h = 300) => ({widthPx: w, heightPx: h, textPx});

test("pageFrameSize: letter ratio and w * s is 792 pt", () => {
  const f = L.pageFrameSize(0.5);
  near(f.w / f.h, 11 / 8.5, 1e-9); near(f.w * 0.5, 792, 1e-6); near(f.margin * 0.5, 18, 1e-6);
});

test("chooseCanvasScale: equal slides get SLIDE_BAND_PT / textPx", () => {
  const r = L.chooseCanvasScale([sl(30), sl(30), sl(30)]);
  near(r.s, L.SLIDE_BAND_PT / 30, 1e-9);
  assert.ok(r.perSlide.every(p => !p.under));
});

test("chooseCanvasScale: the 80th percentile of the per-slide scales; smaller text is under target", () => {
  const r = L.chooseCanvasScale([sl(20), sl(30), sl(30), sl(30), sl(60)]);
  near(r.s, L.SLIDE_BAND_PT / 30, 1e-9);
  assert.equal(r.perSlide[0].under, true);
  assert.equal(r.perSlide[4].under, false);
});

test("chooseCanvasScale: slides with no text are skipped; with none at all the cap is used", () => {
  near(L.chooseCanvasScale([sl(null), sl(30)]).s, L.chooseCanvasScale([sl(30)]).s, 1e-9);
  const none = L.chooseCanvasScale([sl(null), sl(null)]);
  assert.ok(Number.isFinite(none.s) && none.s > 0);
  assert.equal(none.perSlide[0].s, null);
});

test("chooseCanvasScale: tiny text is clamped to the cap and reported under target", () => {
  const r = L.chooseCanvasScale([sl(1), sl(1)]);
  assert.ok(r.s < L.SLIDE_BAND_PT / 1);
  assert.equal(r.perSlide[0].clamped, r.s);
  assert.equal(r.perSlide[0].under, true);
});

// ---- fixed-size pages ----
const inFrame = (f, b) => b.x >= f.x - 1e-6 && b.y >= f.y - 1e-6 &&
  b.x + b.width <= f.x + f.w + 1e-6 && b.y + b.height <= f.y + f.h + 1e-6;
const applyMoves = (strokes, plan) => {
  const mv = new Map(plain(plan.moves).map(m => [m.id, m]));
  return strokes.map(s => { const m = mv.get(s.id); return m ? {...s, x: m.x, y: m.y, width: s.width * m.scale, height: s.height * m.scale} : s; });
};

test("planPages: 4:3 and 16:9 slides get frames of the same size, slide unscaled and inside", () => {
  const a = L.planPages({x: 0, y: 0, width: 400, height: 300}, [], {s: 1});
  const b = L.planPages({x: 50, y: 900, width: 640, height: 360}, [], {s: 1});
  const fa = a.pages[0].frame, fb = b.pages[0].frame;
  near(fa.w, fb.w, 1e-6); near(fa.h, fb.h, 1e-6); near(fa.w, 792, 1e-6);
  assert.equal(a.slideScale, 1); assert.equal(b.slideScale, 1);
  assert.ok(inFrame(fa, {x: 0, y: 0, width: 400, height: 300}));
  assert.ok(inFrame(fb, {x: 50, y: 900, width: 640, height: 360}));
});

test("planPages: ink beside the slide stays, card slot is below slide and ink, inside the frame", () => {
  const slide = {x: 0, y: 0, width: 400, height: 300};
  const ink = block("b", 420, 20, 6, 8);            // 170 x 230 px box right of the slide
  const plan = L.planPages(slide, ink, {s: 1});
  assert.equal(plan.pages.length, 1); assert.equal(plan.moves.length, 0);
  const slot = plan.pages[0].cardSlot;
  assert.ok(slot && slot.h > 0 && slot.y >= 300 && slot.y >= 20 + 230);
  assert.ok(inFrame(plan.pages[0].frame, {x: slot.x, y: slot.y, width: slot.w, height: slot.h}));
});

test("planPages: a second run on its own output has nothing to move", () => {
  const slide = {x: 0, y: 0, width: 400, height: 300};
  const ink = [...block("on", 40, 40, 3, 3), ...block("b", 420, 20, 6, 8)];
  const plan = L.planPages(slide, ink, {s: 1});
  const again = L.planPages(slide, applyMoves(ink, plan), {s: 1});
  assert.equal(again.moves.length, 0);
});

const cluster = (prefix, x0, y0, cols = 8, rows = 5) => block(prefix, 0, 0, cols, rows)
  .map(s => ({...s, x: x0 + s.x / 30 * 14, y: y0 + s.y / 30 * 14, width: 12, height: 12}));   // 110 x 68 px, one group
const heavySlide = {x: 0, y: 0, width: 400, height: 300};
const heavy = () => [0, 1, 2, 3, 4, 5, 6, 7].flatMap(i => cluster("c" + i, 420 + i * 260, 40));
const allInFrames = (plan, ink) => {
  const byId = new Map(applyMoves(ink, plan).map(s => [s.id, s]));
  plan.pages.forEach(pg => pg.strokeIds.forEach(id => assert.ok(inFrame(pg.frame, byId.get(id)), id)));
  assert.equal(plan.pages.flatMap(pg => pg.strokeIds).length, ink.length);
};

test("planPages: wide ink keeps what fits beside the slide; the rest goes to equal-size ink pages", () => {
  const ink = heavy(), plan = L.planPages(heavySlide, ink, {s: 1});
  assert.ok(plan.pages[0].strokeIds.length >= 40, "at least the nearest group stays with the slide");
  assert.ok(plan.pages.length >= 2 && plan.pages.length <= 3, "pages " + plan.pages.length);
  plan.pages.forEach(pg => { near(pg.frame.w, plan.pages[0].frame.w, 1e-6); near(pg.frame.h, plan.pages[0].frame.h, 1e-6); });
  assert.ok(noOverlap(plan.pages));
  allInFrames(plan, ink);
});

test("planPages: ink never shrinks below 70%", () => {
  const plan = L.planPages(heavySlide, heavy(), {s: 1});
  assert.ok(plan.moves.every(m => m.scale >= L.MIN_INK_SCALE - 1e-9 && m.scale <= 1));
  assert.equal(L.MIN_INK_SCALE, 0.7);
});

test("planPages: a group of strokes is never split across pages", () => {
  const ink = heavy(), plan = L.planPages(heavySlide, ink, {s: 1});
  for (let i = 0; i < 8; i++) {
    const pages = plan.pages.filter(pg => pg.strokeIds.some(id => id.startsWith("c" + i + "-")));
    assert.equal(pages.length, 1, "group c" + i);
  }
});

test("planPages: ink a bit too wide for the column shrinks instead of moving to its own page", () => {
  const ink = cluster("w", 410, 40, 27, 5);                       // 376 px wide; column is about 340 px at s = 1
  const plan = L.planPages(heavySlide, ink, {s: 1});
  assert.equal(plan.pages.length, 1);
  assert.ok(plan.moves.length === ink.length && plan.moves[0].scale < 1 && plan.moves[0].scale >= 0.7);
  allInFrames(plan, ink);
});

test("planPages: ink partly below the slide does not push all of it to ink pages", () => {
  const ink = [...cluster("r", 420, 40), ...cluster("low", 420, 330, 3, 2)];
  const plan = L.planPages(heavySlide, ink, {s: 1});
  assert.equal(plan.pages.length, 1);
  allInFrames(plan, ink);
});

test("planPages: a small leftover group does not get a page of its own", () => {
  const ink = [...heavy(), ...cluster("tiny", 420 + 8 * 260 + 900, 900, 2, 2)];
  const plan = L.planPages(heavySlide, ink, {s: 1});
  assert.ok(plan.pages.filter(pg => pg.kind === "ink").every(pg => pg.strokeIds.length >= 30),
    plan.pages.map(pg => pg.strokeIds.length).join(","));
  allInFrames(plan, ink);
});

test("chooseCanvasScale: the slide takes at most 60% of the printable width", () => {
  const r = L.chooseCanvasScale([sl(1, 600, 450)]);
  near(r.s * 600, 0.6 * 10.5 * 72, 0.5);
});

test("planPages: a slide too large for the page gets an exception scale and a warning, and fits", () => {
  const slide = {x: 0, y: 0, width: 400, height: 700};
  const plan = L.planPages(slide, [], {s: 1});
  assert.ok(plan.slideScale < 1);
  assert.ok(plan.warnings.length >= 1);
  assert.ok(inFrame(plan.pages[0].frame, {x: 0, y: 0, width: 400 * plan.slideScale, height: 700 * plan.slideScale}));
});

// ---- a sliver of ink is not worth a page of its own ----
const overlap = (a, b) => a.x < b.x + b.width - 1e-6 && a.x + a.width > b.x + 1e-6 &&
  a.y < b.y + b.height - 1e-6 && a.y + a.height > b.y + 1e-6;
const farTiny = () => [...cluster("near", 420, 40), ...cluster("tiny", 2600, 40, 4, 3)];

test("planPages: a sliver of leftover ink goes into free space beside the slide, not onto its own page", () => {
  const ink = farTiny(), plan = L.planPages(heavySlide, ink, {s: 1});
  assert.equal(plan.pages.length, 1);
  allInFrames(plan, ink);
  assert.ok(plan.moves.every(m => m.scale >= L.MIN_INK_SCALE - 1e-9));
  const moved = applyMoves(ink, plan), tiny = moved.filter(s => s.id.startsWith("tiny")), near_ = moved.filter(s => s.id.startsWith("near"));
  assert.ok(tiny.every(s => s.x >= 400 - 1e-6), "right of the slide");
  assert.ok(tiny.every(s => s.y + s.height <= plan.pages[0].cardSlot.y + 1e-6), "above the card space");
  assert.ok(tiny.every(a => near_.every(b => !overlap(a, b))), "not on top of other ink");
});

test("planPages: rescued ink does not shrink the card space", () => {
  const withTiny = L.planPages(heavySlide, farTiny(), {s: 1});
  const without = L.planPages(heavySlide, cluster("near", 420, 40), {s: 1});
  near(withTiny.pages[0].cardSlot.h, without.pages[0].cardSlot.h, 1e-6);
});

test("planPages: a sliver with no free space keeps its page and is reported", () => {
  const wall = block("wall", 402, 0, 11, 10);                       // fills the column down to the slide's bottom
  const ink = [...wall, ...cluster("tiny", 2600, 40, 4, 3)];
  const plan = L.planPages(heavySlide, ink, {s: 1});
  assert.equal(plan.pages.length, 2);
  assert.ok(plan.warnings.some(w => w.includes("no free space")), plan.warnings.join(";"));
  allInFrames(plan, ink);
});
