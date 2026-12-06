const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const nodePath = require("node:path");

const path = process.env.EXPORT_FRAME_IMAGES_SCRIPT ||
  nodePath.resolve(__dirname,
    "../../../../academic-hub/academic_notes/Excalidraw/Scripts/Export Frame Images.md");
if (!fs.existsSync(path)) throw new Error("Set EXPORT_FRAME_IMAGES_SCRIPT to the script path");
const context = {__EXPORT_FRAME_IMAGES_TEST__: true};
vm.runInNewContext(fs.readFileSync(path, "utf8"), context, {filename: path});
const fx = context.__EXPORT_FRAME_IMAGES_EXPORTS__;
const plain = (v) => JSON.parse(JSON.stringify(v));

const frame = (id, name, x, y, w, h) => ({id, name, type: "frame", x, y, width: w, height: h});
const image = (id, x, y, w = 100, h = 100) => ({id, type: "image", x, y, width: w, height: h});

test("exportScale leaves a frame under the cap alone", () => {
  assert.equal(fx.exportScale(2000, 1500, 2, 8000), 2);
});

test("exportScale lowers the scale so the longer side equals the cap", () => {
  assert.equal(fx.exportScale(2000, 1500, 5, 8000), 4);
});

test("exportScale caps by the longer side of a tall frame", () => {
  assert.equal(fx.exportScale(1000, 4000, 3, 8000), 2);
});

test("buildManifest has the schema shape and rounded pixel sizes", () => {
  const m = plain(fx.buildManifest({scene: "s.excalidraw.md", scale: 1,
    frames: [frame("f1", "001 Slide 1", 5, 6, 2456.48, 1922.77)],
    slides: [{id: "s1", frame_id: "f1", png: "slide-s1.png"}], maxLongSide: 8000,
    elements: []}));
  assert.deepEqual(m, {schema: 1, scene: "s.excalidraw.md", scale: 1,
    frames: [{id: "f1", name: "001 Slide 1", x: 5, y: 6, w: 2456.48, h: 1922.77,
      png: "f1.png", px: {w: 2456, h: 1923}, scale: 1, content: "811c9dc5"}],
    slides: [{id: "s1", frame_id: "f1", png: "slide-s1.png"}]});
});

test("buildManifest orders frames by name then id", () => {
  const m = fx.buildManifest({scene: "s", scale: 1, slides: [], maxLongSide: 8000,
    frames: [frame("b", "002", 0, 0, 10, 10), frame("z", "001", 0, 0, 10, 10),
      frame("a", "002", 0, 0, 10, 10)]});
  assert.deepEqual(plain(m.frames.map(f => f.id)), ["z", "a", "b"]);
});

test("buildManifest records the lowered scale per frame", () => {
  const m = fx.buildManifest({scene: "s", scale: 3, slides: [], maxLongSide: 8000,
    frames: [frame("big", "001", 0, 0, 1000, 4000), frame("small", "002", 0, 0, 100, 100)]});
  const by = Object.fromEntries(m.frames.map(f => [f.id, f]));
  assert.equal(by.big.scale, 2);
  assert.deepEqual(plain(by.big.px), {w: 2000, h: 8000});
  assert.equal(by.small.scale, 3);
});

test("slideForFrame picks the topmost then leftmost image inside the frame", () => {
  const f = frame("f", "001", 0, 0, 1000, 1000);
  const picked = fx.slideForFrame(f, [image("low", 100, 500), image("right", 600, 50),
    image("left", 100, 50), image("outside", 2000, 0)]);
  assert.equal(picked.id, "left");
});

test("slideForFrame ignores images whose centre is outside and returns null for none", () => {
  const f = frame("f", "001", 0, 0, 100, 100);
  assert.equal(fx.slideForFrame(f, [image("out", 90, 90, 200, 200), image("far", 500, 500)]), null);
  assert.equal(fx.slideForFrame(f, []), null);
});

test("contentKey matches the Python reader's known vector", () => {
  const f = frame("f", "001", 0, 0, 100, 100);
  const inside = (id, version, extra = {}) => ({id, type: "freedraw", x: 10, y: 10,
    width: 20, height: 20, version, ...extra});
  assert.equal(fx.contentKey(f, [inside("b", 1), inside("a", 2)]), "54a9a1f1");
});

test("contentKey ignores deleted elements, frames and elements outside the frame", () => {
  const f = frame("f", "001", 0, 0, 100, 100);
  const a = {id: "a", type: "freedraw", x: 10, y: 10, width: 20, height: 20, version: 2};
  const base = fx.contentKey(f, [a]);
  const noise = [a, {...a, id: "gone", isDeleted: true}, {...a, id: "far", x: 900},
    frame("fr", "x", 0, 0, 50, 50)];
  assert.equal(fx.contentKey(f, noise), base);
  assert.notEqual(fx.contentKey(f, [{...a, version: 3}]), base);
});

test("buildManifest stores each frame's content key", () => {
  const f = frame("f", "001", 0, 0, 100, 100);
  const a = {id: "a", type: "freedraw", x: 10, y: 10, width: 20, height: 20, version: 2};
  const m = fx.buildManifest({scene: "s", scale: 1, slides: [], maxLongSide: 8000,
    frames: [f], elements: [a]});
  assert.equal(m.frames[0].content, fx.contentKey(f, [a]));
});
