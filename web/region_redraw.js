import { app } from "../../scripts/app.js";

const removedWidgets = new Set(["compare", "motion_inbetweens", "subject_align", "image_feather"]);
const cropWidgets = ["refine_size", "context", "max_size", "group_size", "paste", "grow", "feather"];

function moveReportLast(graph) {
  const moved = new Set();
  for (const node of graph.nodes ?? []) {
    if (node.type !== "Arbor_H3RegionRedraw" || node.outputs?.[2]?.name !== "report") continue;
    const report = node.outputs[2];
    const refined = node.outputs[3] ?? { name: "refined_clips", type: "IMAGE", links: [] };
    node.outputs[2] = { ...refined, slot_index: 2 };
    node.outputs[3] = { ...report, slot_index: 3 };
    moved.add(String(node.id));
  }
  if (moved.size) {
    // Legacy workflows store link tuples. New workflows and floating links use named fields.
    for (const links of [graph.links, graph.floatingLinks]) {
      for (const link of links ?? []) {
        const tuple = Array.isArray(link);
        const slot = tuple ? 2 : "origin_slot";
        if (moved.has(String(tuple ? link[1] : link.origin_id)) && (link[slot] === 2 || link[slot] === 3)) {
          link[slot] = link[slot] === 2 ? 3 : 2;
        }
      }
    }
  }
  for (const subgraph of graph.definitions?.subgraphs ?? []) moveReportLast(subgraph);
}

function restoreWidgets(data, widgets) {
  const values = data.widgets_values;
  const named = { ...data.widgets_values_named };
  for (const name of removedWidgets) delete named[name];
  if (data.widgets_values_named) data.widgets_values_named = named;
  if (!Array.isArray(values) || !values.length) return;
  if (data.outputs?.[1]?.name === "original_clips") {
    // In the four-output layout the retired alignment toggle followed the integer temporal_blend.
    if (typeof values.at(-1) === "boolean") data.widgets_values = values.slice(0, -1);
    else {
      // The separate image feather was appended after temporal_blend.
      const count = widgets.filter(w => w.serialize !== false).length;
      if (count && values.length === count + 1 && typeof values.at(-1) === "number")
        data.widgets_values = values.slice(0, -1);
    }
    return;
  }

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
  beforeConfigureGraph(graphData) {
    moveReportLast(graphData);
  },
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
      restoreWidgets(data, this.widgets);
      return configure.call(this, data, ...args);
    };
  },
});
