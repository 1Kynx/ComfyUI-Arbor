// node tests/test_compare.mjs — exercise the actual viewer with a deterministic clock.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { runInNewContext } from "node:vm";

let extension, nextId = 0, disconnected = false;
const raf = new Map(), frames = new Map(), timers = new Map();
const schedule = queue => fn => { queue.set(++nextId, fn); return nextId; };
const flush = () => {
  const batch = [...raf.values()];
  raf.clear();
  batch.forEach(fn => fn());
};
class Element extends EventTarget {
  children = [];
  dataset = {};
  style = {};
  classes = new Set();
  classList = {
    toggle() {}, add: name => this.classes.add(name), remove: name => this.classes.delete(name),
    contains: name => this.classes.has(name),
  };
  setPointerCapture() {}
  releasePointerCapture() {}
  focus() {}
  clientWidth = 640;
  clientHeight = 400;
  paused = true;
  currentTime = 0;
  readyState = 4;
  getBoundingClientRect() { return { left: 10, top: 0, width: 320, height: 200 }; }
  append(...children) { this.children.push(...children); }
  appendChild(c) { this.append(c); c.parent = this; return c; }
  remove() { this.parent.children = this.parent.children.filter(c => c !== this); }
  set innerHTML(html) {
    this.children = [...html.matchAll(/<(button|span|b)\b/g)].map(() => new Element());
  }
  get firstChild() { return this.children[0]; }
  get lastChild() { return this.children.at(-1); }
  querySelector() { return new Element(); }
  removeAttribute(k) { delete this[k]; }
  getAttribute(k) { return this[k]; }
  requestVideoFrameCallback = schedule(frames);
  cancelVideoFrameCallback(id) { frames.delete(id); }
  load() {}
  pause() { this.paused = true; }
  play() { this.paused = false; return Promise.resolve(); }
  getContext() { return new Proxy({}, { get: () => () => {} }); }
}
const context = {
  app: { registerExtension(ext) { extension = ext; } },
  el: (name, cls, html) => { const e = new Element(); if (html) e.innerHTML = html; return e; },
  chain(obj, key, fn) { obj[key] = fn; },
  ResizeObserver: class { observe() {} disconnect() { disconnected = true; } },
  Image: Element, Path2D: class { rect() {} }, performance, window: {},
  getComputedStyle: () => ({ getPropertyValue: () => "" }),
  requestAnimationFrame: schedule(raf), cancelAnimationFrame: id => raf.delete(id),
  setInterval: schedule(timers), clearInterval: id => timers.delete(id),
  setTimeout: schedule(timers), clearTimeout: id => timers.delete(id),
  t: s => s, viewURL: s => s.filename, ICONS: {},
  closeMenu() {}, markChanged() {}, isolatePointer() {}, injectStyle() {}, onLocaleChange: () => () => {},
};
const js = await readFile(new URL("../web/slider.js", import.meta.url), "utf8");
runInNewContext(js.replace(/^import .*$/gm, ""), context);
class MockNode {
  inputs = [];
  addDOMWidget() {}
}
await extension.beforeRegisterNodeDef(MockNode, { name: "Arbor_ImageSlider" });
const node = new MockNode();
node.onNodeCreated();
const v = node.__arborSlider;
const slides = pages => node.onExecuted({ arbor_slider: [{ slides: pages }] });
function pointer(type, clientX, clientY, target = v.stage) {
  target.dispatchEvent(Object.assign(new Event(type), { clientX, clientY, pointerId: 1 }));
}
const images = Array.from({ length: 64 }, (_, i) =>
  ({ kind: "image", w: 200, h: 100, label: String(i), filename: i + ".png" }));
slides(images);
flush();
assert.deepEqual([...v.prefetch.keys()], ["1.png"]);
pointer("pointermove", 10, 0, v.scrub);
pointer("pointerdown", 330, 0, v.scrub);
pointer("pointerup", 330, 0, v.scrub);
flush();
assert.equal(v.index, 63, "a queued hover cannot undo a quick click");
pointer("pointerdown", 10, 0, v.scrub);
pointer("pointermove", 330, 0, v.scrub);
pointer("lostpointercapture", 330, 0, v.scrub);
pointer("pointermove", 10, 0, v.scrub);
flush();
assert.equal(v.index, 63, "lost capture ends dragging");
v.go(20);
flush();
assert.deepEqual([...v.prefetch.keys()], ["19.png", "21.png"]);
v.setMode("wipe");
flush();
for (let i = 0; i < 200; i++) pointer("pointermove", 250, 80);
assert.equal(raf.size, 1);
flush();
assert.equal(v.div, .75);
assert.equal(v.divEl.style.left, "480px");
v.go(0);
v.setMode("flip");
const video = { kind: "video", w: 640, h: 360, dur: 5, filename: "clip.mp4", fps: 60 };
slides([video, video, { ...video, filename: "take.mp4" },
  { kind: "audio", dur: 3, peaks: [0, 1, .5], filename: "sound.flac" }]);
v.setMode("wipe");
flush();
assert.equal(frames.size, 1);
assert.equal(v.A.video.src, undefined);
assert.equal(v.B.screen.style.clipPath, "");
v.go(2);
flush();
assert.equal(frames.size, 2);
v.play();
assert.equal(raf.size, 0, "decoder callbacks replace continuous animation polling");
v.pause();
v.seek(5);
assert.ok(v.A.video.currentTime > 5 - 1 / 60);
v.go(3);
pointer("pointerdown", 170, 170);
assert.equal(v.time, 1.5, "a half-scale 3 second waveform uses its own duration");
v.a = 3;
v.go(2);
pointer("pointermove", 170, 170);
pointer("pointerdown", 90, 50);
flush();
assert.equal(v.time, .75);
assert.equal(v.A.audio.muted, false, "a tap selects the top waveform before seeking");
assert.equal(v.B.video.muted, true);
pointer("pointerdown", 90, 170);
assert.equal(v.A.audio.muted, true);
assert.equal(v.B.video.muted, false);
assert.equal(v.time, .75, "a tap on video only changes the audible side");
v.a = 0;
v.render();
pointer("pointerdown", 10, 0, v.trail);
pointer("pointermove", 170, 0, v.trail);
pointer("lostpointercapture", 170, 0, v.trail);
pointer("pointermove", 330, 0, v.trail);
flush();
assert.equal(v.time, 2.5);
v.go(2);
v.play();
pointer("pointermove", 100, 20);
node.onRemoved();
assert.equal(disconnected, true);
assert.equal(raf.size + frames.size + timers.size, 0);
for (const layer of [v.A, v.B]) {
  for (const media of [layer.img, layer.video, layer.audio]) assert.equal(media.src, undefined);
  assert.equal(layer.screen.width, 0);
}
console.log("Compare viewer paging, wipe, clock and resource cleanup passed.");
