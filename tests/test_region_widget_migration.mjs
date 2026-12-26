import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { runInNewContext } from "node:vm";

const source = await readFile(new URL("../web/region_redraw.js", import.meta.url), "utf8");
let extension;
runInNewContext(source.replace(/^import .*?;\r?\n/, ""), {
  app: { registerExtension(value) { extension = value; } },
});

class MockRedraw {
  id = 13;
  widgets = [];
  properties = {};
  removed = [];
  graph = {
    getLink: (id) => id === 5 ? { id, target_id: this.id } : null,
    removeLink: (id) => this.removed.push(id),
  };
  configure(value) {
    Object.assign(this.properties, value.properties);
    return value;
  }
  addCustomWidget(widget) { this.widgets.push(widget); }
  removeWidget(widget) { this.widgets.splice(this.widgets.indexOf(widget), 1); }
}
const nodeData = { name: "Arbor_H3RegionRedraw" };
extension.beforeRegisterNodeDef(MockRedraw, nodeData);
assert.deepEqual([...nodeData.input_order.optional],
  ["masks", "subject_masks", "subject_references", "audio", "audio_vae"]);
const values = ["p", 11, "fixed", .5, 768, 2.5, 480, 0, "mask", .12, .03, 8];
const outputs = ["images", "original_clips", "refined_clips", "report"].map((name) => ({ name }));
const noFrames = ["prompt", "seed", "control_after_generate", "denoise", "refine_size", "context",
  "max_size", "group_size", "paste", "grow", "feather", "temporal_blend"];
const defaults = {min_frames: 5, grow: .15, feather: 0, image_feather: .05};
const makeWidget = name => ({name, value: defaults[name]});
const current = keys => keys.filter(key => key !== "denoise");
for (const setting of [false, true, undefined]) {
  const node = new MockRedraw();
  node.widgets = [...current(noFrames), "image_feather"].map(makeWidget);
  const data = node.configure({
    outputs,
    inputs: [{ name: "images", link: 2 }, { name: "subject_align", link: 5 }],
    widgets_values: setting === undefined ? values : [...values, setting],
    widgets_values_named: { temporal_blend: 8, ...(setting === undefined ? {} : { subject_align: setting }) },
  });
  assert.deepEqual([...data.widgets_values], [...values.toSpliced(3, 1), .05]);
  assert.equal(node.properties.arbor_legacy_denoise, .5);
  assert.deepEqual({ ...data.widgets_values_named }, { temporal_blend: 8 });
  assert.deepEqual(data.inputs.map((x) => x.name), ["images"]);
  assert.deepEqual(node.removed, [5]);
}
console.log("Saved alignment widgets and linked controls migrate correctly.");

const oldFrames = noFrames.toSpliced(noFrames.indexOf("max_size"), 0, "min_frames");
const newFrames = noFrames.toSpliced(noFrames.indexOf("paste"), 0, "min_frames");
const configured = Object.fromEntries(noFrames.map((name, i) => [name, values[i]]));
Object.assign(configured, {max_size: 312, group_size: 96, min_frames: 0, paste: "bbox"});
for (const order of [noFrames, oldFrames, newFrames]) {
  for (const withPorts of [true, false]) {
    for (const withNames of [true, false]) {
      for (const withSeedControl of [true, false]) {
        const node = new MockRedraw();
        const widgetOrder = current(newFrames).filter(k => withSeedControl || k !== "control_after_generate");
        node.widgets = [...widgetOrder, "image_feather"].map(makeWidget);
        const keys = order.filter(k => withSeedControl || k !== "control_after_generate");
        const input = {
          outputs,
          widgets_values: keys.map(k => configured[k]),
          properties: order === newFrames ? {arbor_min_frames_after_group_size: true} : {},
          inputs: withPorts ? keys.filter(k => k !== "control_after_generate").map(name => ({name})) : [],
        };
        if (withNames) input.widgets_values_named = Object.fromEntries(keys.map(k => [k, configured[k]]));
        const data = node.configure(input);
        assert.equal(node.properties.arbor_legacy_denoise, .5);
        assert.ok(!data.inputs.some(i => i.name === "denoise"));
        assert.deepEqual([...data.widgets_values],
          [...widgetOrder.map(k => k === "min_frames" && order === noFrames ? 5 : configured[k]), .05]);
      }
    }
  }
}
const sparse = new MockRedraw();
sparse.widgets = current(newFrames).map(makeWidget);
const linkedInConversionOrder = sparse.configure({
  outputs, inputs: [{name: "group_size", link: 7}, {name: "min_frames", link: 10}],
  widgets_values: oldFrames.map(k => configured[k]),
});
assert.deepEqual([...linkedInConversionOrder.widgets_values], current(newFrames).map(k => configured[k]));
for (const original of [oldFrames, newFrames, [...noFrames, "min_frames"]]) {
  const node = new MockRedraw();
  node.comfyClass = "Arbor_H3RegionRedraw";
  node.properties = {};
  node.inputs = current(original).map(name => ({name}));
  node.widgets = current(original).map(makeWidget);
  extension.nodeCreated(node);
  assert.deepEqual(node.widgets.map(w => w.name), current(newFrames));
  assert.deepEqual(node.inputs.map(i => i.name), current(newFrames));
  assert.equal(node.properties.arbor_min_frames_after_group_size, true);
}
console.log("Frame thresholds, crop controls and their input order survive all three workflow layouts.");

for (const original of [noFrames, oldFrames, newFrames]) {
  for (const width of [0, .13, .5]) {
    const node = new MockRedraw();
    const widgetKeys = [...current(newFrames), "image_feather"];
    node.widgets = widgetKeys.map(makeWidget);
    const keys = [...original, "image_feather"];
    const settings = { ...configured, image_feather: width };
    const inputs = keys.filter(k => k !== "control_after_generate")
      .map(name => ({name, link: name === "image_feather" ? 5 : null}));
    const data = node.configure({ outputs, inputs, widgets_values: keys.map(k => settings[k]),
      properties: original === newFrames ? {arbor_min_frames_after_group_size: true} : {} });
    const expected = widgetKeys.map(k => k === "min_frames" && original === noFrames ? 5 : settings[k]);
    assert.deepEqual([...data.widgets_values], expected);
    assert.deepEqual(data.inputs, inputs.filter(i => i.name !== "denoise"));
    assert.deepEqual(node.removed, []);
    const compact = node.configure({widgets_values: keys.map(k => settings[k]),
      properties: original === newFrames ? {arbor_min_frames_after_group_size: true} : {} });
    assert.deepEqual([...compact.widgets_values], expected);
  }
}
const namedOnly = new MockRedraw();
namedOnly.widgets = [{name: "feather", value: 0}, {name: "image_feather", value: .17}];
for (const container of ["widgets_values", "widgets_values_named"]) {
  for (const width of [undefined, 0, .13, .23]) {
    const named = { feather: .23 };
    if (width !== undefined) named.image_feather = width;
    const data = namedOnly.configure({outputs, [container]: named});
    assert.deepEqual([...data.widgets_values], [.23, width ?? .17]);
    if (container === "widgets_values_named") assert.deepEqual({...data.widgets_values_named}, named);
  }
}
const denoiseFirst = new MockRedraw();
denoiseFirst.widgets = [...current(newFrames), "image_feather"].map(makeWidget);
const legacy = denoiseFirst.configure({
  outputs: ["images", "compare", "report"].map(name => ({name})),
  widgets_values: [.30, "p", 11, "fixed", 768, 2.5, 480, 0, "mask", .12, .03, true, 8],
});
assert.deepEqual([...legacy.widgets_values], ["p", 11, "fixed", 768, 2.5, 480, 0, 5, "mask", .12, .03, 8, .05]);
assert.equal(denoiseFirst.properties.arbor_legacy_denoise, .30);
console.log("Linked and independent image feather settings survive positional and named saves.");

const ref = new MockRedraw();
ref.widgets = [...current(newFrames), "image_feather"].map(makeWidget);
const previous = newFrames.map(k => configured[k]).concat(.01);
for (const mode of ["original", "2 MP", "max"]) {
  const data = ref.configure({outputs, properties: {arbor_min_frames_after_group_size: true},
    widgets_values: [...previous, mode], widgets_values_named: {reference_size: mode}});
  assert.deepEqual([...data.widgets_values], previous.toSpliced(3, 1));
  assert.deepEqual({...data.widgets_values_named}, {});
}

const fresh = new MockRedraw();
fresh.comfyClass = "Arbor_H3RegionRedraw";
fresh.properties = {};
fresh.inputs = [];
fresh.widgets = ["grow", "feather", "image_feather"].map(makeWidget);
extension.nodeCreated(fresh);
assert.deepEqual(fresh.widgets.map(w => w.value), [.15, 0, .05]);
for (const input of [{widgets_values: []}, {widgets_values_named: {}}, {widgets_values: {}}]) {
  const restored = fresh.configure(input);
  assert.deepEqual([...restored.widgets_values], [.15, 0, .05]);
}
assert.deepEqual([...fresh.configure({widgets_values_named: {grow: 0, feather: 0, image_feather: 0}}).widgets_values], [0, 0, 0]);

// Old fractions travel in the API prompt, but never occupy a visible control
// or shift the crop settings on the next save, reload or copy.
const controls = [...current(newFrames), "image_feather"];
const modern = previous.toSpliced(3, 1);
const makeNode = () => {
  const node = new MockRedraw();
  node.widgets = controls.map(makeWidget);
  return node;
};
const properties = {arbor_min_frames_after_group_size: true};
for (const value of [0, .35, 1]) {
  for (const withNames of [true, false]) {
    let input = {outputs, properties, widgets_values: previous.with(3, value)};
    if (withNames) input.widgets_values_named = {...configured, denoise: value, image_feather: .01};
    for (let load = 0; load < 2; load++) {
      const node = makeNode();
      const restored = node.configure(input);
      assert.deepEqual([...restored.widgets_values], modern);
      assert.equal(restored.widgets_values_named?.denoise, undefined);
      const hidden = node.widgets.filter(w => w.name === "denoise");
      assert.equal(hidden.length, value === 1 ? 0 : 1);
      if (hidden.length) {
        assert.equal(hidden[0].value, value);
        assert.equal(hidden[0].hidden, true);
        assert.equal(hidden[0].serialize, false);
        assert.equal(hidden[0].options.serialize, true);
      }
      input = {...restored, properties: {...node.properties}};
    }
  }
}
const linked = makeNode();
const migrated = linked.configure({
  outputs, properties, widgets_values: previous.with(3, null),
  inputs: [{name: "denoise", type: "FLOAT", link: 5, widget: {name: "denoise"}}],
});
assert.deepEqual([...migrated.widgets_values], modern);
assert.equal(migrated.inputs[0].link, 5);
assert.equal(migrated.inputs[0].widget, undefined);
assert.deepEqual(linked.removed, []);
const reused = makeNode();
reused.configure({widgets_values: {denoise: 0}});
assert.equal(reused.properties.arbor_legacy_denoise, 0);
assert.deepEqual([...reused.configure({properties, widgets_values: modern}).widgets_values], modern);
assert.equal(reused.properties.arbor_legacy_denoise, undefined);
assert.deepEqual(reused.widgets.map(w => w.name), controls);
console.log("New workflows use full sigmas and legacy strengths and links survive reload.");
