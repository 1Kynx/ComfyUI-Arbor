import { app } from "../../scripts/app.js";

// Older positional arrays start with denoise. The current layout starts with the prompt string.
const legacyWidgetNames = [
  "denoise", "prompt", "seed", "control_after_generate", "refine_size", "context",
  "max_size", "group_size", "paste", "grow", "feather", "compare", "temporal_blend",
];

app.registerExtension({
  name: "Arbor.RegionRedraw",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "Arbor_H3RegionRedraw") return;
    // ComfyUI places the listed ports first, then the remaining controls in declaration order.
    // Vue uses those slot indices to place the growing groups among the widget rows.
    nodeData.input_order = {
      required: ["images", "model", "clip", "vae", "sampler", "sigmas"],
      optional: ["masks", "subject_masks", "subject_references"],
    };
    const configure = nodeType.prototype.configure;
    nodeType.prototype.configure = function (data, ...args) {
      const removedName = "motion_inbetweens";
      const removedInput = data.inputs?.find(input => input.name === removedName);
      if (removedInput) {
        const link = this.graph?.getLink(removedInput.link);
        if (link && link.target_id === this.id) this.graph.removeLink(link.id);
        data = { ...data, inputs: data.inputs.filter(input => input !== removedInput) };
      }
      if (data.widgets_values_named && Object.hasOwn(data.widgets_values_named, removedName)) {
        const named = { ...data.widgets_values_named };
        delete named[removedName];
        data = { ...data, widgets_values_named: named };
      }
      const values = data.widgets_values;
      const widgets = this.widgets.filter(w => w.serialize !== false);
      let names;
      if (Array.isArray(values) && typeof values[0] === "number" && typeof values[1] === "string") {
        names = typeof values[3] === "string"
          ? legacyWidgetNames
          : legacyWidgetNames.filter(name => name !== "control_after_generate");
      } else if (Array.isArray(values) && (typeof values[0] === "string" || values[0] === null)) {
        const previous = widgets.map(w => w.name)
          .filter(name => name !== "control_after_generate" || typeof values[2] === "string");
        // The experimental version saved one extra integer immediately before compare.
        if (values.length === previous.length + 1) {
          previous.splice(previous.indexOf("compare"), 0, removedName);
        }
        if (values.length === previous.length) names = previous;
      }
      if (names) {
        const byName = Object.fromEntries(values.slice(0, names.length).map((value, i) => [names[i], value]));
        Object.assign(byName, data.widgets_values_named);
        const ordered = widgets.map(w => byName[w.name] ?? w.value);
        data = { ...data, widgets_values: ordered };
      }
      return configure.call(this, data, ...args);
    };
  },
});
