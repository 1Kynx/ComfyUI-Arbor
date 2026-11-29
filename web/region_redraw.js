import { app } from "../../scripts/app.js";

const removedWidgets = new Set(["compare", "motion_inbetweens"]);
const cropWidgets = ["refine_size", "context", "max_size", "group_size", "paste", "grow", "feather"];

function restoreWidgets(data, widgets) {
  const values = data.widgets_values;
  const named = { ...data.widgets_values_named };
  for (const name of removedWidgets) delete named[name];
  if (data.widgets_values_named) data.widgets_values_named = named;
  if (data.outputs?.[1]?.name === "original_clips" || !Array.isArray(values) || !values.length) return;

  const denoiseFirst = typeof values[0] === "number" || (values[0] == null && typeof values[1] === "string");
  // In the prompt-first layout compare and the experimental motion control both followed temporal_blend.
  const order = denoiseFirst
    ? ["denoise", "prompt", "seed", "control_after_generate", ...cropWidgets, "compare", "temporal_blend"]
    : ["prompt", "seed", "control_after_generate", "denoise", ...cropWidgets, "temporal_blend"];
  const controlIndex = order.indexOf("control_after_generate");
  if (typeof values[controlIndex] !== "string") order.splice(controlIndex, 1);
  const byName = Object.fromEntries(order.slice(0, values.length).map((name, i) => [name, values[i]]));
  Object.assign(byName, named);
  data.widgets_values = widgets.filter(w => w.serialize !== false).map(w => byName[w.name] ?? w.value);
}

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
      data = { ...data };
      if (data.inputs) {
        data.inputs = data.inputs.filter(input => {
          if (!removedWidgets.has(input.name)) return true;
          const link = input.link == null ? null : this.graph?.getLink(input.link);
          if (link && link.target_id === this.id) this.graph.removeLink(link.id);
          return false;
        });
      }
      // ComfyUI restores outputs by index. The old comparison wire stays on slot 1 as
      // original_clips, report stays on 2, and the new schema supplies refined_clips on 3.
      restoreWidgets(data, this.widgets);
      return configure.call(this, data, ...args);
    };
  },
});
