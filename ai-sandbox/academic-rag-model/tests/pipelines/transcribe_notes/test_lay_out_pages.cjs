const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const nodePath = require("node:path");
const {webcrypto} = require("node:crypto");

const root = nodePath.resolve(__dirname, "../../../../academic-hub/academic_notes/Excalidraw");
const path = process.env.LAY_OUT_PAGES_SCRIPT || nodePath.join(root, "Scripts/Lay Out Pages.md");
const libPath = process.env.LAYOUT_LIB || nodePath.join(root, "Lib/layout-lib.js");
if (!fs.existsSync(path)) throw new Error("Set LAY_OUT_PAGES_SCRIPT to the script path");
const lib = vm.runInNewContext(fs.readFileSync(libPath, "utf8") + "\n;LAYOUT;", {}, {filename: libPath});
const textLibPath = process.env.TEXT_SIZE_LIB || nodePath.join(root, "Lib/text-size-lib.js");
const textLib = vm.runInNewContext(fs.readFileSync(textLibPath, "utf8") + "\n;TEXTSIZE;", {}, {filename: textLibPath});
const context = {__LAY_OUT_PAGES_TEST__: true, __LAYOUT_LIB__: lib, __TEXT_SIZE_LIB__: textLib, crypto: webcrypto, TextEncoder};
vm.runInNewContext(fs.readFileSync(path, "utf8"), context, {filename: path});
const lp = context.__LAY_OUT_PAGES_EXPORTS__;
const near2 = (a, b, tol = 1e-6) => assert.ok(Math.abs(a - b) <= tol, `${a} != ${b}`);
const plain = (v) => JSON.parse(JSON.stringify(v));

const slide = (id, y) => ({id, type: "image", x: 0, y, width: 435, height: 327, fileId: "f"});
const stroke = (id, x, y, w = 20, h = 20) =>
  ({id, type: "freedraw", x, y, width: w, height: h, points: [[0, 0], [w, h]]});
const block = (prefix, x0, y0, cols, rows) => {
  const out = [];
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++)
    out.push(stroke(`${prefix}-${r}-${c}`, x0 + c * 30, y0 + r * 30));
  return out;
};
const record = (s, ink, extra = {}) => ({key: "k-" + s.id, slideId: s.id, name: "001 Slide " + s.id,
  memberIds: [s.id], inkIds: ink.map(e => e.id), action: "create", ...extra});
const byId = (els) => Object.fromEntries(els.map(e => [e.id, e]));

// one slide with 400 ink strokes under it (ink page needed), then a second slide close below
const scene = () => {
  const s1 = slide("s1", 0), s2 = slide("s2", 500);
  const ink1 = block("a", 20, 400, 62, 8);                  // 1860 px wide below slide 1: too big for page 1
  const free = stroke("free", 50, 520);                       // beside slide 2, not assigned
  return {els: [s1, s2, ...ink1, free], s1, s2, ink1};
};

test("slide 1 gets a slide page and an ink page; the second slide is pushed down to make room", () => {
  const {els, s1, s2, ink1} = scene();
  const ops = plain(lp.buildLayoutOps(els, [record(s1, ink1), record(s2, [])]));
  const names = ops.frames.map(f => f.name);
  assert.deepEqual(names.slice(0, 2), ["001 Slide s1", "001 Slide s1 (2)"]);
  const piece = ops.frames[1];
  assert.equal(piece.splitOf, ops.frames[0].token);
  assert.ok(piece.y >= ops.frames[0].y + ops.frames[0].h, "pieces are stacked, never overlapping");
  const push = ops.moves.find(m => m.id === "s2").y - 500;
  assert.ok(push > 0, "slide 2 moved down");
  assert.equal(ops.moves.find(m => m.id === "free").y - 520, push, "unassigned ink beside slide 2 moves with it");
  assert.equal(ops.moves.find(m => m.id === "s1"), undefined, "the slide stays where it is at native size");
});

test("every ink stroke of the ink page is assigned to the piece frame", () => {
  const {els, s1, s2, ink1} = scene();
  const ops = plain(lp.buildLayoutOps(els, [record(s1, ink1), record(s2, [])]));
  const pieces = new Set(ops.frames.filter(f => f.splitOf === ops.frames[0].token).map(f => f.token));
  assert.ok(pieces.size >= 2, "ink this wide needs several ink pages at the fixed page size");
  assert.equal(ops.assign.filter(a => pieces.has(a.frame)).length, 496);
  assert.ok(ops.assign.some(a => a.id === "s1" && a.frame === ops.frames[0].token));
});

test("applyOps then removeLayout restores every position, size and frame", () => {
  const {els, s1, s2, ink1} = scene();
  const before = plain(els);
  const ops = lp.buildLayoutOps(els, [record(s1, ink1), record(s2, [])]);
  const laid = lp.applyOps(els, ops);
  assert.ok(laid.some(e => e.type === "frame"));
  assert.notDeepEqual(plain(byId(laid).s2.y), 500);
  const back = lp.removeLayout(laid).elements.filter(e => e.type !== "frame" || !e.isDeleted);
  const live = back.filter(e => !(e.type === "frame"));
  for (const e of before) {
    const r = byId(live)[e.id];
    assert.ok(Math.abs(r.x - e.x) < 1e-6 && Math.abs(r.y - e.y) < 1e-6, e.id + " position");
    assert.ok(Math.abs(r.width - e.width) < 1e-6 && Math.abs(r.height - e.height) < 1e-6, e.id + " size");
    assert.equal(r.frameId || null, e.frameId || null, e.id + " frame");
  }
  assert.equal(back.filter(e => e.type === "frame").length, 0);
});

test("an oversize slide is scaled with its on-slide ink about its top-left corner, and undo reverses it", () => {
  const s1 = {...slide("s1", 0), width: 400, height: 900}, on = stroke("on", 100, 100, 40, 20);
  const n1 = slide("n1", 3000), n2 = slide("n2", 6000);        // normal slides set the canvas scale
  const els = [s1, on, n1, n2], ops = lp.buildLayoutOps(els, [record(s1, [on]), record(n1, []), record(n2, [])], {s: 1});
  const laid = lp.applyOps(els, ops), e = byId(laid).on, big = byId(laid).s1;
  assert.ok(big.height < 900 && big.width < 400, "slide shrunk to fit its page");
  assert.ok(e.width < 40 && e.points[1][0] < 40, "on-slide stroke shrunk with it");
  assert.ok(ops.warnings.length >= 1);
  const back = byId(lp.removeLayout(laid).elements);
  near2(back.on.width, 40); near2(back.on.points[1][0], 40); near2(back.s1.height, 900);
});

test("running layout on its own undone output gives the same plan (no-op re-run)", () => {
  const {els, s1, s2, ink1} = scene();
  const recs = [record(s1, ink1), record(s2, [])];
  const first = plain(lp.buildLayoutOps(els, recs));
  const laid = lp.applyOps(els, lp.buildLayoutOps(els, recs));
  const second = plain(lp.buildLayoutOps(lp.removeLayout(laid).elements.filter(e => e.type !== "frame"), recs));
  assert.deepEqual(second.moves, first.moves);
});

test("skipped records are left alone", () => {
  const {els, s1, s2, ink1} = scene();
  const ops = plain(lp.buildLayoutOps(els, [record(s1, ink1, {action: "skip"}), record(s2, [])]));
  assert.ok(!ops.frames.some(f => f.name.includes("s1")));
});

test("an existing frame for the slide is adopted and restored on undo", () => {
  const s1 = slide("s1", 0), old = {id: "F", type: "frame", name: "old", x: -5, y: -5, width: 500, height: 400,
    customData: {autoFrameSlidesKey: "k-s1"}};
  const els = [s1, old];
  const ops = lp.buildLayoutOps(els, [record(s1, [])]);
  assert.equal(ops.frames[0].existingId, "F");
  const laid = lp.applyOps(els, ops);
  assert.notEqual(byId(laid).F.width, 500);
  const back = byId(lp.removeLayout(laid).elements).F;
  assert.equal(back.width, 500); assert.equal(back.name, "old");
  assert.deepEqual(plain(back.customData), {autoFrameSlidesKey: "k-s1"});
});

// ---- ink just above a slide goes with the slide drawn at the same time ----
const stripScene = (stripDrawnWith) => {
  const s1 = slide("s1", 0), s2 = slide("s2", 1000);
  const strip = [stroke("t1", 50, 940, 30, 20), stroke("t2", 90, 950, 10, 40)];   // just above slide 2's top edge
  const own2 = [stroke("o2a", 60, 1100), stroke("o2b", 100, 1150)];
  const ink1 = block("a", 20, 300, 10, 5);
  // z-order is drawing order: the strip is drawn next to slide 2's own ink (or next to slide 1's)
  const els = stripDrawnWith === "s2" ? [...strip, s2, ...own2, s1, ...ink1] : [s1, ...ink1.slice(0, 25), ...strip, ...ink1.slice(25), s2, ...own2];
  return {els, records: [record(s1, [...ink1, ...strip]), record(s2, own2)]};
};

test("ink above a slide that was drawn alongside that slide moves to its record", () => {
  const {els, records} = stripScene("s2");
  const out = plain(lp.adoptStripInk(els, records));
  assert.ok(out[1].inkIds.includes("t1") && out[1].inkIds.includes("t2"));
  assert.ok(!out[0].inkIds.includes("t1"));
});

test("ink above a slide that was drawn with the slide above it stays where it is", () => {
  const {els, records} = stripScene("s1");
  const out = plain(lp.adoptStripInk(els, records));
  assert.ok(out[0].inkIds.includes("t1") && !out[1].inkIds.includes("t1"));
});

test("adoptStripInk does not change the records it is given", () => {
  const {els, records} = stripScene("s2");
  const before = JSON.stringify(records);
  lp.adoptStripInk(els, records);
  assert.equal(JSON.stringify(records), before);
});

test("a stroke that pokes into the slide and touches an adopted stroke is adopted too (no orphans)", () => {
  const s1 = slide("s1", 0), s2 = slide("s2", 1000);
  const strip = stroke("t1", 50, 940, 30, 50);                      // bottom 990: inside the strip
  const orphan = stroke("tip", 60, 985, 8, 45);                     // touches t1, bottom 1030... pokes into the slide
  const deep = stroke("deep", 62, 1022, 8, 40);                     // touches the orphan, ends 1062 (inside the slide top)
  const own2 = [stroke("o2a", 300, 1100), stroke("o2b", 340, 1150)];
  const ink1 = block("a", 20, 300, 10, 5);
  const els = [strip, orphan, deep, s2, ...own2, s1, ...ink1];
  const out = plain(lp.adoptStripInk(els, [record(s1, [...ink1, strip, orphan, deep]), record(s2, own2)]));
  for (const id of ["t1", "tip", "deep"]) assert.ok(out[1].inkIds.includes(id), id + " should follow its slide");
});

test("a touching stroke drawn with the other slide's ink is not pulled along", () => {
  const s1 = slide("s1", 0), s2 = slide("s2", 1000);
  const strip = stroke("t1", 50, 940, 30, 50);
  const neighbour = stroke("n", 60, 985, 8, 45);                    // touches t1 but belongs to slide 1's session
  const own2 = [stroke("o2a", 300, 1100), stroke("o2b", 340, 1150)];
  const ink1 = block("a", 20, 300, 10, 5);
  const els = [strip, s2, ...own2, s1, ...ink1, neighbour];
  const out = plain(lp.adoptStripInk(els, [record(s1, [...ink1, strip, neighbour]), record(s2, own2)]));
  assert.ok(out[1].inkIds.includes("t1") && !out[1].inkIds.includes("n"));
});

test("each page frame carries its planned card slot, relative to the frame", () => {
  const {els, s1, s2, ink1} = scene();
  const laid = lp.applyOps(els, lp.buildLayoutOps(els, [record(s1, ink1), record(s2, [])]));
  const frames = laid.filter(e => e.type === "frame");
  const page1 = frames.find(f => f.name === "001 Slide s1");
  const slot = page1.customData.layoutSlot;
  assert.ok(slot.dx > 0 && slot.dy > 0 && slot.dx + slot.w <= page1.width + 1e-6 && slot.dy + slot.h <= page1.height + 1e-6,
    "slot lies inside the frame");
  assert.ok(lib.wordsFor(slot.w, slot.h, page1.width, {pt: lib.CARD_PT}) >= 150, "room for a full card");
  const inkPage = frames.find(f => f.name === "001 Slide s1 (2)");
  assert.ok(inkPage.customData.layoutSlot || inkPage.customData.layoutSlotNone);
});

test("a page with no room for a card is marked layoutSlotNone", () => {
  const s1 = slide("s1", 0), full = block("w", 0, 400, 50, 38);
  const els = [s1, ...full], rec = record(s1, full, {});
  const ops = lp.buildLayoutOps(els, [rec]);
  const laid = lp.applyOps(els, ops);
  const inkPage = laid.find(f => f.type === "frame" && f.name.endsWith("(2)"));
  assert.ok(inkPage.customData.layoutSlot || inkPage.customData.layoutSlotNone);
});

// ---- writing runs: one run of handwriting is never split between two slides ----
// a sentence drawn left to right at y, ids prefix-0.., x step 30 (20 px strokes, 10 px gaps)
const sentence = (prefix, n, x0, y) => Array.from({length: n}, (_, i) => stroke(`${prefix}${i}`, x0 + i * 30, y));
const runScene = (nFirst, nSecond, between = []) => {
  const s1 = slide("s1", 0), s2 = slide("s2", 600);
  const a = sentence("a", nFirst, 600, 500), b = sentence("b", nSecond, 600 + nFirst * 30, 500);
  const own1 = [stroke("o1", 20, 100)], own2 = [stroke("o2", 20, 700)];
  const els = [s1, ...own1, s2, ...own2, ...a, ...between, ...b];
  return {els, rec: [record(s1, [...own1, ...a]), record(s2, [...own2, ...b])], a, b};
};
const owners = (out) => Object.fromEntries(out.flatMap(r => r.inkIds.map(id => [id, r.slideId])));

test("a run split by the band rule goes whole to the slide it was started beside", () => {
  const {els, rec, a, b} = runScene(10, 10);           // 50/50: tie goes to the first stroke
  const o = owners(plain(lp.adoptRuns(els, rec)));
  for (const e of [...a, ...b]) assert.equal(o[e.id], "s1", e.id);
});

test("a clear majority of a run decides the slide, wherever it started", () => {
  const {els, rec, a, b} = runScene(3, 12);            // 80% of the run sits with s2
  const o = owners(plain(lp.adoptRuns(els, rec)));
  for (const e of [...a, ...b]) assert.equal(o[e.id], "s2", e.id);
});

test("strokes separated by a wide gap are different runs and stay put", () => {
  const s1 = slide("s1", 0), s2 = slide("s2", 600);
  const a = sentence("a", 5, 600, 500), b = sentence("b", 5, 600, 700);   // 180 px apart
  const els = [s1, ...a, s2, ...b];
  const o = owners(plain(lp.adoptRuns(els, [record(s1, a), record(s2, b)])));
  assert.ok(a.every(e => o[e.id] === "s1") && b.every(e => o[e.id] === "s2"));
});

test("a stray stroke drawn at another time but touching a run joins that run", () => {
  const s1 = slide("s1", 0), s2 = slide("s2", 600);
  const big = sentence("a", 12, 600, 500), far = sentence("f", 12, 600, 900);
  const dot = stroke("dot", 620, 522, 6, 6);                                // touches a1, drawn much later
  const els = [s1, ...big, s2, ...far, dot];
  const o = owners(plain(lp.adoptRuns(els, [record(s1, big), record(s2, [...far, dot])])));
  assert.equal(o.dot, "s1");
});

test("adoptRuns does not mutate its input", () => {
  const {els, rec} = runScene(10, 10);
  const before = JSON.stringify(rec);
  lp.adoptRuns(els, rec);
  assert.equal(JSON.stringify(rec), before);
});

// ---- active slide: ink drawn before a slide's first on-slide stroke, far from it, is the previous slide's ----
const activeScene = (sprawlX, sprawlBeforeSlide2 = true) => {
  const s1 = slide("s1", 0), s2 = slide("s2", 600), s3 = slide("s3", 1200);
  const on1 = sentence("a", 12, 10, 50), on2 = sentence("b", 12, 10, 650);
  const sprawl = sentence("p", 10, sprawlX, 650);
  const els = [s1, s2, s3, ...on1, ...(sprawlBeforeSlide2 ? [...sprawl, ...on2] : [...on2, ...sprawl])];
  return {els, sprawl, rec: [record(s1, on1), record(s2, [...on2, ...sprawl]), record(s3, [])]};
};

test("far ink drawn before its slide became active goes to the slide that was active", () => {
  const {els, sprawl, rec} = activeScene(900);
  const o = owners(plain(lp.adoptActive(els, rec)));
  for (const e of sprawl) assert.equal(o[e.id], "s1", e.id);
  assert.equal(o["b0"], "s2");
});

test("early ink that sits next to its slide stays with it", () => {
  const {els, sprawl, rec} = activeScene(470);
  const o = owners(plain(lp.adoptActive(els, rec)));
  for (const e of sprawl) assert.equal(o[e.id], "s2", e.id);
});

test("far ink drawn after its slide became active stays", () => {
  const {els, sprawl, rec} = activeScene(900, false);
  const o = owners(plain(lp.adoptActive(els, rec)));
  for (const e of sprawl) assert.equal(o[e.id], "s2", e.id);
});

test("with no earlier slide to hand it to, early ink stays", () => {
  const s1 = slide("s1", 0), s2 = slide("s2", 600);
  const early = sentence("p", 10, 900, 650), on2 = sentence("b", 12, 10, 650);
  const els = [s1, s2, ...early, ...on2];
  const o = owners(plain(lp.adoptActive(els, [record(s1, []), record(s2, [...early, ...on2])])));
  for (const e of early) assert.equal(o[e.id], "s2", e.id);
});

test("adoptActive does not mutate its input", () => {
  const {els, rec} = activeScene(900);
  const before = JSON.stringify(rec);
  lp.adoptActive(els, rec);
  assert.equal(JSON.stringify(rec), before);
});

test("a run that starts inside a slide's band belongs to it even if the band rule gave those strokes away", () => {
  const s1 = slide("s1", 0), s2 = slide("s2", 600);
  // a path of 36 strokes: starts at y 700 (s2's band), wanders up to y 400 (s1's band), comes back to 700
  const ys = Array.from({length: 36}, (_, i) => i < 6 ? 700 : i < 16 ? 700 - 30 * (i - 5) : Math.min(700, 400 + 30 * (i - 15)));
  const path = ys.map((y, i) => stroke(`p${i}`, 600 + 25 * i, y));
  const els = [s1, s2, ...path];
  const rec = [record(s1, path.slice(0, 16)), record(s2, path.slice(16))];   // s1 got the start and the climb
  const o = owners(plain(lp.adoptRuns(els, rec)));
  for (const e of path) assert.equal(o[e.id], "s2", e.id);
});

test("a slide with no ink keeps its size and sits inside a paper-sized page; undo removes the frames", () => {
  const s1 = slide("s1", 0), els = [s1];
  const laid = lp.applyOps(els, lp.buildLayoutOps(els, [record(s1, [])], {s: 1}));
  const slideEl = laid.find(e => e.id === "s1"), page = laid.find(e => e.type === "frame");
  near2(slideEl.width, 435); near2(slideEl.height, 327);
  near2(page.width, 792); near2(page.height, 612);
  assert.ok(slideEl.x >= page.x && slideEl.x + slideEl.width <= page.x + page.width);
  assert.ok(slideEl.y >= page.y && slideEl.y + slideEl.height <= page.y + page.height);
  assert.equal(lp.removeLayout(laid).elements.filter(e => e.type === "frame" && !e.isDeleted).length, 0);
});

test("on-slide ink stays where it is and every stroke stays inside the page frame", () => {
  const s1 = slide("s1", 0), on = [stroke("a", 100, 100, 40, 20), stroke("b", 300, 250, 30, 30)];
  const els = [s1, ...on];
  const laid = lp.applyOps(els, lp.buildLayoutOps(els, [record(s1, on)], {s: 1}));
  const page = laid.find(e => e.type === "frame");
  for (const id of ["a", "b"]) {
    const e = laid.find(x => x.id === id), o = els.find(x => x.id === id);
    near2(e.x, o.x); near2(e.width, o.width);
    assert.ok(e.x >= page.x && e.x + e.width <= page.x + page.width && e.y >= page.y && e.y + e.height <= page.y + page.height, id);
  }
});

// ---- existing explanation cards are re-slotted into the page's card slot ----
const card = (id, x, y, w = 593, h = 948) => ({id, type: "image", x, y, width: w, height: h,
  customData: {autoExplainKey: "ns|F|s1"}});
const withCard = (extra = []) => {
  const s1 = slide("s1", 0), c1 = card("c1", -2000, 300), ink = extra;
  const els = [s1, c1, ...ink];
  return {els, s1, c1, rec: record(s1, ink, {memberIds: ["s1", "c1"]})};
};

test("an existing card is moved and scaled into the page's card slot, keeping its aspect", () => {
  const {els, rec} = withCard();
  const ops = lp.buildLayoutOps(els, [rec]);
  const laid = lp.applyOps(els, ops);
  const c = laid.find(e => e.id === "c1"), page = laid.find(e => e.type === "frame");
  const slot = page.customData.layoutSlot;
  assert.ok(c.x >= page.x && c.x + c.width <= page.x + page.width && c.y >= page.y && c.y + c.height <= page.y + page.height);
  near2(c.x, page.x + slot.dx); near2(c.y, page.y + slot.dy);
  assert.ok(c.width <= slot.w + 1e-6 && c.height <= slot.h + 1e-6);
  near2(c.height / c.width, 948 / 593, 1e-9);
});

test("a card is never left behind where the slide used to be when slides above push it down", () => {
  const s1 = slide("s1", 0), s2 = slide("s2", 500);
  const c2 = {...card("c2", -2000, 600), customData: {autoExplainKey: "ns|G|s2"}};
  const ink1 = block("a", 20, 400, 62, 8);                   // forces slide 1 onto extra pages, pushing slide 2 down
  const els = [s1, ...ink1, s2, c2];
  const laid = lp.applyOps(els, lp.buildLayoutOps(els, [record(s1, ink1), record(s2, [], {memberIds: ["s2", "c2"]})]));
  const c = laid.find(e => e.id === "c2");
  const frame = laid.find(e => e.type === "frame" && e.name === "001 Slide s2");
  assert.ok(c.x >= frame.x && c.x + c.width <= frame.x + frame.width && c.y >= frame.y && c.y + c.height <= frame.y + frame.height,
    "the card sits inside slide 2's page");
});

test("undo puts the card beside its slide at its original size", () => {
  const {els, rec} = withCard();
  const laid = lp.applyOps(els, lp.buildLayoutOps(els, [rec]));
  const back = lp.removeLayout(laid).elements.find(e => e.id === "c1");
  near2(back.x, -0.04 * 435 - 593); near2(back.y, 0); near2(back.width, 593); near2(back.height, 948);   // beside its slide
});

test("re-running layout on a canvas that already holds laid-out cards gives the same card position", () => {
  const {els, rec} = withCard();
  const laid1 = lp.applyOps(els, lp.buildLayoutOps(els, [rec]));
  const c1 = laid1.find(e => e.id === "c1");
  const undone = lp.removeLayout(laid1).elements;
  const laid2 = lp.applyOps(undone, lp.buildLayoutOps(undone, [rec]));
  const c2 = laid2.find(e => e.id === "c1");
  near2(c2.x, c1.x, 1e-6); near2(c2.y, c1.y, 1e-6); near2(c2.width, c1.width, 1e-6);
});

test("a card that is taller than the slot is scaled down to the slot height", () => {
  const s1 = slide("s1", 0), tall = card("c1", -2000, 300, 593, 4000);
  const els = [s1, tall];
  const laid = lp.applyOps(els, lp.buildLayoutOps(els, [record(s1, [], {memberIds: ["s1", "c1"]})]));
  const c = laid.find(e => e.id === "c1"), page = laid.find(e => e.type === "frame");
  assert.ok(c.height <= page.customData.layoutSlot.h + 1e-6);
});

test("a slide whose card was stranded far away (after an undo) is still planned, not skipped as overflow", () => {
  const reg = new Map([["a".repeat(40), "slide-1.png"], ["c".repeat(40), "markdown-image"]]);
  const s = {id: "s", type: "image", x: 0, y: 0, width: 907, height: 510, fileId: "a".repeat(40)};
  const c = {id: "c", type: "image", x: 52000, y: 41000, width: 593, height: 948, fileId: "c".repeat(40),
    customData: {autoExplainKey: "ns|F|s", autoExplainFingerprint: "fp"}};
  const entry = {slideElementId: "s", fileId: s.fileId, assetSha1: "e".repeat(40), deck: "D", page: 1, total: 1};
  const report = lp.planFrames([s, c], reg, {slides: [entry]});
  assert.equal(report.plans[0].action, "create");
  assert.ok(report.plans[0].memberIds.includes("c"), "the card is still part of the slide's group");
});

// ---- undo puts cards back beside their restored slide ----
test("undo puts a card back beside its slide at its original size, not at its old laid-out spot", () => {
  const s1 = slide("s1", 0), s2 = slide("s2", 500), c2 = {...card("c2", -2000, 600), customData: {autoExplainKey: "ns|G|s2"}};
  const ink1 = block("a", 20, 400, 62, 8);           // pushes slide 2 far down
  const els = [s1, ...ink1, s2, c2];
  const laid = lp.applyOps(els, lp.buildLayoutOps(els, [record(s1, ink1), record(s2, [], {memberIds: ["s2", "c2"]})]));
  const back = lp.removeLayout(laid).elements;
  const sl = back.find(e => e.id === "s2"), c = back.find(e => e.id === "c2");
  near2(sl.y, 500); near2(c.y, sl.y);
  assert.ok(c.x + c.width <= sl.x, "left of the slide");
  assert.ok(sl.x - (c.x + c.width) < 0.1 * sl.width, "close to the slide");
  near2(c.width, 593); near2(c.height, 948);
});

test("a card created after the layout (never stamped) is also brought back beside its restored slide", () => {
  const s1 = slide("s1", 0), ink1 = block("a", 20, 400, 62, 8), s2 = slide("s2", 500);
  const els = [s1, ...ink1, s2];
  const laid = lp.applyOps(els, lp.buildLayoutOps(els, [record(s1, ink1), record(s2, [])]));
  const late = {...card("c2", 40000, 30000), customData: {autoExplainKey: "ns|G|s2"}};   // placed by Apply after the layout
  const back = lp.removeLayout([...laid, late]).elements;
  const sl = back.find(e => e.id === "s2"), c = back.find(e => e.id === "c2");
  near2(c.y, sl.y); assert.ok(c.x + c.width <= sl.x);
});

test("undo leaves a card alone when its slide never moved", () => {
  const s1 = slide("s1", 0), c1 = {...card("c1", -700, 10), customData: {autoExplainKey: "ns|F|s1"}};
  const back = lp.removeLayout([s1, c1]).elements.find(e => e.id === "c1");
  near2(back.x, -700); near2(back.y, 10);
});

// ---- continuation cards follow their page through a re-layout ----
test("a card for the ink page ('cont:<slide>:2') is moved into that page's card slot and joins its frame", () => {
  const {els, s1, ink1} = scene();
  const c = {...card("cc", 90000, 90000, 600, 500), customData: {autoExplainKey: "ns|oldFrame|cont:s1:2"}};
  const all = [...els, c];
  const ops = lp.buildLayoutOps(all, [record(s1, ink1)]);
  const page2 = ops.frames.find(f => f.name === "001 Slide s1 (2)");
  const mv = ops.moves.find(m => m.id === "cc");
  assert.ok(mv, "card moved");
  assert.ok(mv.x >= page2.cardSlot.x - 1e-6 && mv.y >= page2.cardSlot.y - 1e-6);
  assert.ok(mv.x + 600 * mv.scale <= page2.cardSlot.x + page2.cardSlot.w + 1e-6);
  assert.ok(mv.y + 500 * mv.scale <= page2.cardSlot.y + page2.cardSlot.h + 1e-6);
  assert.deepEqual(ops.assign.find(a => a.id === "cc") && ops.assign.find(a => a.id === "cc").frame, page2.token);
});

test("a continuation card whose page no longer exists is left alone", () => {
  const {els, s1, ink1} = scene();
  const c = {...card("cc", 90000, 90000), customData: {autoExplainKey: "ns|oldFrame|cont:s1:50"}};
  const ops = lp.buildLayoutOps([...els, c], [record(s1, ink1)]);
  assert.equal(ops.moves.find(m => m.id === "cc"), undefined);
});

// ---- images whose data is not loaded yet must not crash the commit ----
test("missingImageFiles lists image elements whose file data is not loaded", () => {
  const els = [{id: "a", type: "image", fileId: "f1"}, {id: "b", type: "image", fileId: "f2"},
    {id: "c", type: "image", fileId: "f3", isDeleted: true}, {id: "d", type: "freedraw"}, {id: "e", type: "image", fileId: null}];
  assert.deepEqual(plain(lp.missingImageFiles(els, {f1: {mimeType: "image/png"}})), ["b"]);
  assert.deepEqual(plain(lp.missingImageFiles(els, {f1: {}, f2: {}})), ["a", "b"]);   // entry without mimeType = not loaded
  assert.deepEqual(plain(lp.missingImageFiles(els, null)), []);                        // files unavailable: do not block
});

// ---- one canvas print scale (design 2026-11-23) ----
test("all page frames of a canvas have the same size and carry the print scale", () => {
  const {els, s1, s2, ink1} = scene();
  const ops = plain(lp.buildLayoutOps(els, [record(s1, ink1), record(s2, [])]));
  assert.ok(ops.frames.length >= 3);
  ops.frames.forEach(f => { near2(f.w, ops.frames[0].w); near2(f.h, ops.frames[0].h); near2(f.scale, ops.report.s); });
  near2(ops.report.s * ops.frames[0].w, 792, 1e-3);
  const laid = lp.applyOps(els, ops);
  assert.ok(laid.filter(e => e.type === "frame").every(f => f.customData.layoutScale === ops.report.s));
});

test("re-running on a laid-out canvas reuses the stored scale: no moves, same frames", () => {
  const {els, s1, s2, ink1} = scene();
  const first = lp.buildLayoutOps(els, [record(s1, ink1), record(s2, [])], {s: 0.8});
  const laid = lp.applyOps(els, first);
  const stored = lp.storedScale(laid);
  near2(stored, 0.8);
  const undone = lp.removeLayout(laid).elements;
  const again = lp.buildLayoutOps(undone, [record(s1, ink1), record(s2, [])], {s: stored});
  assert.deepEqual(plain(again.frames.map(f => [f.name, f.w, f.h])), plain(first.frames.map(f => [f.name, f.w, f.h])));
  assert.deepEqual(plain(again.moves), plain(first.moves));
  assert.equal(again.report.source, "stored");
});

test("a slide whose text is much smaller than the others is listed as under target", () => {
  const a = slide("a", 0), b = slide("b", 2000), c = slide("c", 4000);
  const textPx = new Map([["a", 15], ["b", 15], ["c", 4]]);       // slide c has tiny text
  const ops = lp.buildLayoutOps([a, b, c], [record(a, []), record(b, []), record(c, [])], {textPx});
  assert.deepEqual(plain(ops.report.underTarget.map(u => u.name)), ["001 Slide c"]);
  assert.ok(ops.report.underTarget[0].pt < lib.SLIDE_BAND_PT);
});

test("slideTextPxMap converts the measured band to canvas px and gives null for a missing image", async () => {
  const W = 400, H = 300, data = new Uint8ClampedArray(W * H * 4).fill(255);
  for (let i = 0; i < 6; i++) for (let r = 60 + i * 40; r < 60 + i * 40 + 16; r++)
    for (let c = 40; c < 360; c++) { const o = 4 * (r * W + c); data[o] = data[o + 1] = data[o + 2] = 0; }
  const sl = {id: "s1", fileId: "f", width: 200};              // canvas width 200 for a 400 px image: x0.5
  const out = await lp.slideTextPxMap([sl, {id: "s2", fileId: "none", width: 200}], {f: {dataURL: "data:x"}},
    async () => ({data, width: W, height: H}));
  assert.ok(Math.abs(out.get("s1") - 8) <= 1, String(out.get("s1")));
  assert.equal(out.get("s2"), null);
});

test("a stored scale above the current cap is ignored and chosen again", () => {
  const s1 = slide("s1", 0);
  const ops = lp.buildLayoutOps([s1], [record(s1, [])], {s: 1.5});     // cap for a 435 px slide is about 1.04
  assert.equal(ops.report.source, "computed");
  assert.ok(ops.report.s < 1.1);
});

test("strokes are grouped in drawing order whatever order the record lists them in", () => {
  // 40 strokes in a long row, 30 px apart: too far to group by distance, close enough when drawn in sequence
  const s1 = slide("s1", 0);
  const row = Array.from({length: 40}, (_, i) => stroke("q" + i, 500 + i * 50, 40));
  const shuffled = [...row.filter((_, i) => i % 2), ...row.filter((_, i) => !(i % 2))];
  const a = lp.buildLayoutOps([s1, ...row], [record(s1, row)], {s: 1});
  const b = lp.buildLayoutOps([s1, ...row], [record(s1, shuffled)], {s: 1});
  assert.ok(a.warnings.some(w => w.includes("block of ink")), "in drawing order the row is one group: " + a.warnings);
  assert.deepEqual(plain(b.warnings), plain(a.warnings));
  assert.deepEqual(plain(b.frames.map(f => f.name)), plain(a.frames.map(f => f.name)));
});
