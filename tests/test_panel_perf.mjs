// node tests/test_panel_perf.mjs — exercise the extension callbacks without ComfyUI or browser dependencies.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { runInNewContext } from "node:vm";

const requests = [], images = [], timers = new Map(), listeners = new Map();
class Element extends EventTarget {
  children = [];
  style = {};
  dataset = {};
  classes = new Set();
  classList = {
    add: k => this.classes.add(k),
    remove: k => this.classes.delete(k),
    toggle: (k, on = !this.classes.has(k)) => {
      if (on) this.classes.add(k);
      else this.classes.delete(k);
      return on;
    },
  };
  set className(value) { this.classes = new Set(value.split(" ")); }
  set innerHTML(html) {
    if (this.classes.has("arb-seg")) {
      for (const m of ["lines", "text"]) this.appendChild(new Element()).dataset.m = m;
    }
    if (this.classes.has("arb-br-hd")) for (let i = 0; i < 4; i++) this.appendChild(new Element());
  }
  appendChild(child) {
    if (child.fragment) this.append(...child.children);
    else { this.children.push(child); child.parent = this; }
    return child;
  }
  append(...children) { children.forEach(child => this.appendChild(child)); }
  replaceChildren(...children) { this.children = []; this.append(...children); }
  get lastChild() { return this.children.at(-1); }
  remove() { this.parent.children = this.parent.children.filter(c => c !== this); }
  contains(child) { return this === child || this.children.some(c => c.contains(child)); }
  getBoundingClientRect() { return { left: 0, bottom: 1, width: 100 }; }
  querySelector() { return null; }
  setPointerCapture() {}
}
const document = {
  body: new Element(), head: new Element(), getElementById() {},
  createDocumentFragment: () => ({ fragment: true, children: [], appendChild: Element.prototype.appendChild }),
  createElement(tag) {
    const element = new Element();
    if (tag === "img") images.push(element);
    return element;
  },
};
let extension;
const context = {
  document, AbortController, URLSearchParams, console,
  window: {
    addEventListener: (key, fn) => listeners.set(key, fn),
    removeEventListener: (key, fn) => { if (fn === listeners.get(key)) listeners.delete(key); },
  },
  setInterval: (fn, delay) => { timers.set(delay, fn); return delay; },
  clearInterval: id => timers.delete(id),
  app: { registerExtension(value) { extension = value; } },
  api: {
    apiURL: s => s,
    fetchApi(url, options) {
      if (url === "/arbor/live_types") return { ok: true, json: () => ["Arbor_Panel", "PrimitiveString"] };
      return new Promise(resolve => requests.push({ ...options, resolve }));
    },
  },
};
const sources = await Promise.all(["arbor_common", "panel"].map(name =>
  readFile(new URL(`../web/${name}.js`, import.meta.url), "utf8")));
runInNewContext(sources.join("\n").replace(/^import .*$/gm, "").replace(/^export /gm, ""), context);
await extension.setup();
const upstream = { id: 1, type: "PrimitiveString", widgets: [{ name: "value", value: "A" }] };
class Panel {
  id = 2;
  type = "Arbor_Panel";
  widgets = [{ name: "text", value: "unused\n".repeat(2000) }, { name: "multiline", value: true }];
  inputs = [{ name: "data", link: 7 }];
  graph = { links: { 7: { origin_id: 1, origin_slot: 0 } }, getNodeById: () => upstream };
  addDOMWidget() {}
}
await extension.beforeRegisterNodeDef(Panel, { name: "Arbor_Panel" });
const node = new Panel();
node.onNodeCreated();
const view = node.__arborPanel;
const data = {
  source: "input", kind: "tree", stats: { items: 2000, branches: 25, depth: 1 },
  branches: Array.from({ length: 25 }, (_, i) => ({
    path: `{${i}}`, n: 80, items: Array(80).fill({ t: "image", v: "Image", img: { filename: "a" } }),
  })),
};
node.onExecuted({ arbor_panel: [data] });
assert.equal(images.length, 0);
const branch = view.body.children[0];
branch.children[0].dispatchEvent(new Event("click"));
assert.equal(images.length, 80);
assert.equal(images[0].loading, "lazy");
branch.children[0].dispatchEvent(new Event("click"));
assert.equal(branch.children.length, 1);
view.setData({ ...data, kind: "list", branches: data.branches.slice(0, 1) });
assert.equal(view.body.children[0].children.length, 1, "flat list cannot inherit closed tree paths");

const tick = timers.get(350);
tick();
tick();
assert.equal(requests.length, 1);
assert.ok(!requests[0].body.includes("unused"));
node.inputs[0].link = null;
node.onConnectionsChange();
assert.ok(requests[0].signal.aborted);
assert.equal(view.body.children.length, 0);
assert.equal(view.editor.back.children.length, 0, "plain text does not need a gutter");
node.inputs[0].link = 7;
node.onConnectionsChange();
tick();
requests[0].resolve({ json: () => ({ ok: true, payload: data }) });
await new Promise(setImmediate);
assert.equal(view.data, null, "late reply for identical prompt after reconnection");
assert.equal(view.request.signal, requests[1].signal);
node.onRemoved();
assert.ok(requests[1].signal.aborted);
assert.equal(timers.has(350), false);

const owner = new Element();
context.showMenu(owner.appendChild(new Element()), [{ label: "A", img: "/sample" }]);
assert.equal(images.at(-1).decoding, "async");
assert.equal(images.at(-1).loading, "lazy");
context.closeMenu(new Element());
assert.ok(listeners.has("pointerdown"));
context.closeMenu(owner);
assert.equal(document.body.children.length, 0);
assert.equal(listeners.size, 0);

const slider = await readFile(new URL("../web/number_slider.js", import.meta.url), "utf8");
runInNewContext(`{\n${slider.replace(/^import .*$/gm, "")}\n}`, context);
let changed = 0;
class Slider {
  widgets = Object.entries({ min: 0, max: 10, step: 1, value: 5 }).map(([name, value]) => ({ name, value }));
  graph = { setDirtyCanvas() { changed++; } };
  addDOMWidget() {}
}
context.setTimeout = context.clearTimeout = () => {};
await extension.beforeRegisterNodeDef(Slider, { name: "Arbor_NumberSlider" });
const sliderNode = new Slider();
sliderNode.onNodeCreated();
const bar = sliderNode.__arborNumber.bar;
const point = (type, x, id = 1) => bar.dispatchEvent(Object.assign(new Event(type),
  { button: 0, pointerId: id, clientX: x }));
point("pointerdown", 50);
for (let i = 0; i < 50; i++) point("pointermove", 54);
assert.equal(changed, 0);
point("pointermove", 60, 2);
assert.equal(changed, 0);
point("pointermove", 60);
point("lostpointercapture", 60);
point("pointermove", 90);
assert.equal(changed, 1);
assert.equal(sliderNode.__arborNumber.state.v, 6);
sliderNode.onRemoved();
console.log("Panel lazy rendering, stale replies, menu cleanup and slider drag passed.");
