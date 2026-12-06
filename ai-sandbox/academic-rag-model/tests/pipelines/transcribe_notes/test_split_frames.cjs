const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const nodePath = require("node:path");

const path = process.env.SPLIT_FRAMES_SCRIPT ||
  nodePath.resolve(__dirname,
    "../../../../academic-hub/academic_notes/Excalidraw/Scripts/Split Frames.md");
if (!fs.existsSync(path)) throw new Error("Set SPLIT_FRAMES_SCRIPT to the script path");
const libPath = process.env.LAYOUT_LIB ||
  nodePath.resolve(__dirname, "../../../../academic-hub/academic_notes/Excalidraw/Lib/layout-lib.js");
const context = {__SPLIT_FRAMES_TEST__: true,
  __LAYOUT_LIB__: vm.runInNewContext(fs.readFileSync(libPath, "utf8") + "\n;LAYOUT;", {}, {filename: libPath})};
vm.runInNewContext(fs.readFileSync(path, "utf8"), context, {filename: path});
const sf = context.__SPLIT_FRAMES_EXPORTS__;
const plain = (v) => JSON.parse(JSON.stringify(v));

const frame = (h, extra = {}) => ({id: "F", type: "frame", name: "007 Slide 7",
  x: 0, y: 0, width: 2000, height: h, ...extra});
const ink = (id, y, h, x = 1200) => ({id, type: "freedraw", x, y, width: 300, height: h});
const image = (id, y, h, x = 100) => ({id, type: "image", x, y, width: 400, height: h, frameId: "F"});
const slideAndCard = () => [image("slide", 0, 500, 700), image("card", 0, 520, 100)];

test("a frame no taller than the max is left alone", () => {
  const plan = sf.planSplit(frame(850), [...slideAndCard(), ink("a", 50, 700)]);
  assert.equal(plan.status, "unchanged");
});

test("cuts at the gap between two blocks of ink", () => {
  const els = [...slideAndCard(), ink("a", 50, 650), ink("b", 760, 540)];
  const plan = plain(sf.planSplit(frame(1400), els));
  assert.equal(plan.status, "split");
  assert.deepEqual(plan.pieces.map(p => [p.y, p.h]), [[0, 730], [730, 670]]);
});

test("picks the largest gap inside the window, cutting at its middle within the window", () => {
  const els = [...slideAndCard(), ink("a", 50, 650), ink("b", 720, 80), ink("c", 860, 440)];
  // gaps: 700-720 (20) and 800-860 (60); window is 570-850 so 800-850 is usable
  const plan = plain(sf.planSplit(frame(1400), els));
  assert.equal(plan.pieces[0].h, 825);
});

test("equal gaps: the lower cut (larger first piece) wins", () => {
  const els = [...slideAndCard(), ink("a", 50, 600), ink("b", 700, 90), ink("c", 840, 460)];
  // gaps 650-700 (50) and 790-840 (50): equal, so the cut at 675 wins
  assert.equal(plain(sf.planSplit(frame(1400), els)).pieces[0].h, 675);
});

test("a fixed element (slide-like image) across every candidate row blocks the split", () => {
  const els = [...slideAndCard(), ink("a", 50, 600), image("pasted", 560, 360, 1200), ink("c", 940, 360)];
  const plan = plain(sf.planSplit(frame(1400), els));
  assert.equal(plan.status, "unsplittable");
  assert.equal(plan.reason, "no_gap");
  assert.deepEqual(plan.pieces, []);
});

test("the slide and the card stay with the first piece", () => {
  // slide is 650 tall. Gap 480-600 is above its bottom, so it is not allowed even though
  // it is larger than the 700-720 gap, which is the only legal cut.
  const els = [image("slide", 0, 650, 700), image("card", 0, 520, 100),
    ink("a", 0, 480), ink("b", 600, 100), ink("c", 720, 580)];
  const plan = plain(sf.planSplit(frame(1300), els));
  assert.equal(plan.status, "split");
  assert.equal(plan.pieces[0].h, 710);
});

test("three pieces for a very tall frame, each between min and max", () => {
  const els = [...slideAndCard(), ink("a", 0, 820), ink("b", 880, 740), ink("c", 1700, 700)];
  const plan = plain(sf.planSplit(frame(2400), els));
  assert.equal(plan.status, "split");
  assert.equal(plan.pieces.length, 3);
  for (const p of plan.pieces) assert.ok(p.h >= 570 && p.h <= 850);
  assert.equal(plan.pieces.reduce((s, p) => s + p.h, 0), 2400);
});

test("a short last piece is kept but flagged", () => {
  const els = [...slideAndCard(), ink("a", 50, 650), ink("b", 760, 140)];
  const plan = plain(sf.planSplit(frame(1000), els));
  assert.deepEqual(plan.pieces.map(p => p.h), [730, 270]);
  assert.equal(plan.shortLast, true);
});

test("a gap under 8 px is not a clean gap: it is opened to 40 px instead", () => {
  const els = [...slideAndCard(), ink("a", 50, 650), ink("b", 704, 596)];
  const plan = plain(sf.planSplit(frame(1400), els));
  assert.equal(plan.status, "split");
  assert.equal(plan.opened, 1);
  assert.equal(plan.growth, 36);
  assert.equal(plan.pieces[0].h, 720);
});

test("deleted elements and elements outside the frame are ignored", () => {
  const els = [...slideAndCard(), ink("a", 50, 650), ink("b", 760, 540),
    {...ink("gone", 600, 300), isDeleted: true}, ink("far", 600, 300, 5000)];
  assert.deepEqual(plain(sf.planSplit(frame(1400), els)).pieces.map(p => p.h), [730, 670]);
});

test("piece names sort after the parent in the wizard's alphabetical order", () => {
  assert.equal(sf.pieceName("007 Slide 7", 1), "007 Slide 7");
  assert.equal(sf.pieceName("007 Slide 7", 2), "007 Slide 7 (2)");
  const names = [3, 2, 1].map(n => sf.pieceName("007 Slide 7", n)).sort();
  assert.deepEqual(plain(names), ["007 Slide 7", "007 Slide 7 (2)", "007 Slide 7 (3)"]);
});

test("buildOps: first piece keeps the frame id, later pieces are new and marked", () => {
  const f = frame(1400, {customData: {autoFrameSlidesKey: "k"}});
  const ops = plain(sf.buildOps(f, {status: "split",
    pieces: [{y: 0, h: 730}, {y: 730, h: 670}]}, []));
  assert.deepEqual(ops.resize, {id: "F", y: 0, height: 730,
    customData: {autoFrameSlidesKey: "k", splitOriginal: {y: 0, height: 1400}}});
  assert.equal(ops.create.length, 1);
  assert.deepEqual(ops.create[0], {name: "007 Slide 7 (2)", x: 0, y: 730, width: 2000,
    height: 670, customData: {splitOf: "F", part: 2}});
});

test("buildOps: frame members in a later piece move to that piece's frame", () => {
  const f = frame(1400);
  const members = [{id: "m1", type: "image", x: 100, y: 900, width: 100, height: 100, frameId: "F"},
    {id: "m0", type: "image", x: 100, y: 10, width: 100, height: 100, frameId: "F"}];
  const ops = plain(sf.buildOps(f, {status: "split",
    pieces: [{y: 0, h: 730}, {y: 730, h: 670}]}, members));
  assert.deepEqual(ops.reassign, [{id: "m1", part: 2}]);
});

test("undoPlan restores the parent and removes its pieces", () => {
  const parent = frame(730, {customData: {autoFrameSlidesKey: "k",
    splitOriginal: {y: 0, height: 1400}}});
  const piece = {id: "P2", type: "frame", name: "007 Slide 7 (2)", x: 0, y: 730, width: 2000,
    height: 670, customData: {splitOf: "F", part: 2}};
  const member = {id: "m1", type: "image", x: 100, y: 900, width: 100, height: 100, frameId: "P2"};
  const u = plain(sf.undoPlan([parent, piece, member]));
  assert.deepEqual(u.restore, [{id: "F", y: 0, height: 1400, customData: {autoFrameSlidesKey: "k"}}]);
  assert.deepEqual(u.remove, ["P2"]);
  assert.deepEqual(u.reassign, [{id: "m1", frameId: "F"}]);
});

test("tallFrames lists unsplit frames taller than the max, skipping pieces", () => {
  const tall = frame(1400);
  const short = frame(700, {id: "S"});
  const piece = frame(1400, {id: "P", customData: {splitOf: "F", part: 2}});
  assert.deepEqual(plain(sf.tallFrames([tall, short, piece]).map(f => f.id)), ["F"]);
});

// ---- opening a gap (stroke crosses the best cut) ----
const applyShifts = (els, plan) => els.map(e => {
  const s = plan.shifts.find(x => x.id === e.id);
  return s ? {...e, y: e.y + s.dy} : e;
});
const crossesAnyCut = (els, plan) => plan.pieces.slice(1).some(p =>
  els.some(e => e.type !== "frame" && e.y < p.y && p.y < e.y + e.height));

test("one stroke crossing the gap: a gap is opened and the stroke goes with its centre", () => {
  // upper block ends 640, lower block starts 700, a stroke in another column spans 600-760
  const els = [...slideAndCard(), ink("a", 50, 590), ink("s", 600, 160, 1800), ink("c", 700, 700)];
  const plan = plain(sf.planSplit(frame(1400), els));
  assert.equal(plan.status, "split");
  assert.equal(plan.opened, 1);
  assert.equal(plan.growth, 80);
  assert.deepEqual(plan.shifts.map(s => [s.id, s.dy]).sort(), [["c", 80], ["s", 80]]);
  assert.equal(plan.pieces[0].h, 660);
  assert.equal(plan.pieces.reduce((t, p) => t + p.h, 0), 1480);
  assert.ok(!crossesAnyCut(applyShifts(els, plan), plan));
});

test("a crossing stroke whose centre is above the cut stays with the upper piece", () => {
  const els = [...slideAndCard(), ink("a", 50, 590), ink("s", 560, 140, 1800), ink("c", 700, 700)];
  const plan = plain(sf.planSplit(frame(1400), els));
  assert.equal(plan.status, "split");
  assert.deepEqual(plan.shifts.map(s => s.id), ["c"]);
  assert.equal(plan.growth, 40);
  assert.equal(plan.pieces[0].h, 720);
  assert.ok(!crossesAnyCut(applyShifts(els, plan), plan));
});

test("dense overlapping handwriting over several cuts: pieces in range, nothing is cut", () => {
  // 24 strokes, each 105 px tall every 100 px: no clean row anywhere, like dense notes
  const dense = Array.from({length: 24}, (_, k) => ink("d" + k, 100 * k, 105));
  const els = [...slideAndCard(), ...dense];
  const plan = plain(sf.planSplit(frame(2400), els));
  assert.equal(plan.status, "split");
  assert.equal(plan.opened, plan.pieces.length - 1);
  for (const p of plan.pieces.slice(0, -1)) assert.ok(p.h >= 570 && p.h <= 850);
  assert.equal(plan.pieces.reduce((t, p) => t + p.h, 0), 2400 + plan.growth);
  assert.ok(!crossesAnyCut(applyShifts(els, plan), plan));
});

test("opening a gap needs room below the frame: reports how much is missing", () => {
  const els = [...slideAndCard(), ink("a", 50, 590), ink("s", 600, 160, 1800), ink("c", 700, 700)];
  const plan = plain(sf.planSplit(frame(1400), els, {roomBelow: 50}));
  assert.equal(plan.status, "needs_room");
  assert.equal(plan.needPx, 30);
  assert.deepEqual(plan.pieces, []);
});

test("buildOps carries the shifts and puts shifted members in their piece", () => {
  const f = frame(1400);
  const els = [...slideAndCard(), ink("a", 50, 590), ink("s", 600, 160, 1800), ink("c", 700, 700)];
  const plan = sf.planSplit(f, els);
  const member = {id: "m", type: "image", x: 100, y: 700, width: 100, height: 100, frameId: "F"};
  const ops = plain(sf.buildOps(f, plan, [member]));
  assert.deepEqual(ops.move.map(m => [m.id, m.dy]).sort(), [["c", 80], ["s", 80]]);
  assert.equal(ops.resize.height, 660);
});

test("undoPlan reverses shifts recorded on elements", () => {
  const moved = {id: "c", type: "freedraw", x: 0, y: 780, width: 10, height: 10,
    customData: {splitDy: 80, other: 1}};
  const u = plain(sf.undoPlan([moved]));
  assert.deepEqual(u.unshift, [{id: "c", dy: 80, customData: {other: 1}}]);
});

// ---- making room automatically ----
const stacked = () => {
  const f1 = frame(1400, {id: "F1", y: 0});
  const f2 = {...frame(1200, {id: "F2"}), y: 1402};            // 2 px below F1
  const f3 = {...frame(700, {id: "F3"}), y: 2604};             // 2 px below F2, short
  const e1 = ink("e1", 100, 50), e2 = ink("e2", 1500, 50), e3 = ink("e3", 2700, 50);
  const aside = {...ink("aside", 100, 50, 9000)};              // far to the right, same y as e1
  return {f1, f2, f3, all: [f1, f2, f3, e1, e2, e3, aside]};
};
const planFor = (growth, status = "split") => ({status, growth, pieces: status === "split" ? [{y: 0, h: 1}] : []});

test("planRoom: extra room is growth minus room, and shifts add up top to bottom", () => {
  const {f1, f2, f3, all} = stacked();
  const r = plain(sf.planRoom([{frame: f2, plan: planFor(41), room: 2}, {frame: f1, plan: planFor(100), room: 2}], all));
  assert.deepEqual(r.extras, [{frameId: "F1", extra: 98}, {frameId: "F2", extra: 39}]);
  assert.equal(r.offsets.F1, 0);
  assert.equal(r.offsets.F2, 98);
  const dy = Object.fromEntries(r.moves.map(m => [m.id, m.dy]));
  assert.equal(dy.e1, undefined);            // inside F1: not moved by F1's own growth
  assert.equal(dy.e2, undefined);            // inside F2: moved via F2's offset, not a free move
  assert.equal(dy.F3, 137);                  // below both
  assert.equal(dy.e3, 137);
  assert.equal(dy.F2, undefined);            // split parents are placed by their own offset
});

test("planRoom: nothing moves when every frame already has room", () => {
  const {f1, all} = stacked();
  const r = plain(sf.planRoom([{frame: f1, plan: planFor(30), room: 50}], all));
  assert.deepEqual(r.extras, []);
  assert.deepEqual(r.moves, []);
});

test("planRoom: a frame that will not split asks for no room but is still pushed down", () => {
  const {f1, f2, f3, all} = stacked();
  const r = plain(sf.planRoom([{frame: f1, plan: planFor(100), room: 2},
    {frame: f2, plan: planFor(0, "unsplittable"), room: 2}], all));
  assert.deepEqual(r.extras, [{frameId: "F1", extra: 98}]);
  const dy = Object.fromEntries(r.moves.map(m => [m.id, m.dy]));
  assert.equal(dy.F2, 98);
  assert.equal(dy.e2, 98);
  assert.equal(dy.F3, 98);
});

test("planRoom: only elements below the growing frame move, never its own contents", () => {
  const {f1, all} = stacked();
  const r = plain(sf.planRoom([{frame: f1, plan: planFor(100), room: 2}], all));
  const ids = r.moves.map(m => m.id);
  assert.ok(ids.includes("e2") && ids.includes("e3") && !ids.includes("e1"));
});

test("buildOps places the first piece and the new pieces at the room offset", () => {
  const f = frame(1400);
  const els = [...slideAndCard(), ink("a", 50, 590), ink("s", 600, 160, 1800), ink("c", 700, 700)];
  const plan = sf.planSplit(f, els);
  const ops = plain(sf.buildOps(f, plan, [], 100));
  assert.equal(ops.resize.y, 100);
  assert.equal(ops.create[0].y, 100 + plan.pieces[1].y);
  assert.equal(ops.resize.customData.splitOriginal.y, 0);     // original, unshifted y is what Undo restores
});

test("undoPlan also reverses shifts recorded on frames", () => {
  const moved = {id: "F3", type: "frame", x: 0, y: 2741, width: 10, height: 700, customData: {splitDy: 137}};
  const u = plain(sf.undoPlan([moved]));
  assert.deepEqual(u.unshift, [{id: "F3", dy: 137, customData: {}}]);
});

test("ownedMoves adds the room offset to the frame's own contents and its ink shifts", () => {
  const f = frame(1400);
  const els = [...slideAndCard(), ink("a", 50, 590), ink("s", 600, 160, 1800), ink("c", 700, 700)];
  const plan = sf.planSplit(f, els);
  const moves = Object.fromEntries(plain(sf.ownedMoves(f, plan, 100, els)).map(m => [m.id, m.dy]));
  assert.equal(moves.slide, 100);               // only the room offset
  assert.equal(moves.a, 100);
  assert.equal(moves.c, 180);                   // offset 100 + opened gap 80
  assert.equal(moves.s, 180);
});

// ---- touching strokes stay together ----
const stroke = (id, x, y, w, h) => ({id, type: "freedraw", x, y, width: w, height: h});
const sideMap = (els, r) => {
  const adj = sf.buildAdjacency(els);
  const sides = sf.sidesAt(els, adj, r);
  return Object.fromEntries(els.map((e, i) => [e.id, sides[i]]));
};

test("buildAdjacency links strokes whose boxes touch or come within 8 px", () => {
  const els = [stroke("a", 0, 0, 20, 20), stroke("b", 25, 0, 20, 20), stroke("c", 100, 0, 20, 20)];
  assert.deepEqual(plain(sf.buildAdjacency(els)), [[1], [0], []]);
});

test("a stroke spanning the cut goes with the side where its touching neighbours are", () => {
  // the radical's own centre (645) is below the cut at 640, but the equation it covers is above
  const els = [stroke("e1", 1500, 580, 20, 40), stroke("e2", 1530, 585, 25, 35),
    stroke("rad", 1495, 590, 131, 110)];
  assert.deepEqual(sideMap(els, 640), {e1: "U", e2: "U", rad: "U"});
});

test("a crossing stroke with neighbours on both sides falls back to its own centre", () => {
  const els = [stroke("above", 0, 600, 20, 60), stroke("below", 0, 680, 20, 60), stroke("mid", 5, 650, 10, 40)];
  const sides = sideMap(els, 668);                  // mid spans 650-690, centre 670 >= 668
  assert.equal(sides.above, "U");
  assert.equal(sides.below, "L");
  assert.equal(sides.mid, "L");
});

test("strokes of one letter that touch are not split when a cut exists that keeps them together", () => {
  // letter A: two legs and a crossbar, touching. Another column offers a cheap but wrong-looking row.
  const A = [stroke("A1", 1500, 640, 8, 60), stroke("A2", 1507, 640, 8, 60), stroke("A3", 1502, 665, 10, 6)];
  const els = [...slideAndCard(), ink("a", 50, 590), ink("c", 700, 700),
    stroke("bridge", 1800, 600, 300, 160), ...A];
  const plan = plain(sf.planSplit(frame(1400), els));
  assert.equal(plan.status, "split");
  const dy = (id) => (plan.shifts.find(x => x.id === id) || {dy: 0}).dy;
  assert.ok(["A1", "A2", "A3"].every(id => dy(id) === dy("A1")), "letter strokes got different shifts");
});

test("the row that separates fewer touching pairs wins over a row that needs a smaller shift", () => {
  // two columns of dense text with no clean row. Row ~660 needs a smaller shift but would
  // separate the touching pair p/q; row ~760 separates nothing.
  const els = [...slideAndCard(), stroke("p", 1300, 600, 100, 60), stroke("q", 1300, 664, 100, 60),
    stroke("bridge1", 1700, 560, 100, 120), stroke("bridge2", 1700, 676, 100, 130),
    ink("low", 830, 570, 1000)];
  const plan = plain(sf.planSplit(frame(1400), els));
  assert.equal(plan.status, "split");
  const dy = (id) => (plan.shifts.find(x => x.id === id) || {dy: 0}).dy;
  assert.equal(dy("p"), dy("q"), "touching strokes p and q were pulled apart");
});
