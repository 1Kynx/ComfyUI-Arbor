import { app } from "../../scripts/app.js";

const removedWidgets = new Set(["compare", "motion_inbetweens", "subject_align"]);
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
  const positional = Array.isArray(data.widgets_values);
  const values = positional ? data.widgets_values : [];
  const named = { ...(positional ? {} : data.widgets_values), ...data.widgets_values_named };
  for (const name of removedWidgets) delete named[name];
  const denoiseFirst = typeof values[0] === "number" || (values[0] == null && typeof values[1] === "string");
  const order = denoiseFirst
    ? ["denoise", "prompt", "seed", "control_after_generate", ...cropWidgets, "compare", "temporal_blend"]
    : ["prompt", "seed", "control_after_generate", "denoise", ...cropWidgets, "temporal_blend"];
  const controlIndex = order.indexOf("control_after_generate");
  if (typeof values[controlIndex] !== "string") order.splice(controlIndex, 1);
  // Some compact workflow exports omit outputs as well as input sockets.
  if (data.outputs?.[1]?.name === "original_clips" || (!data.outputs?.length && !denoiseFirst)) {
    const minPort = data.inputs?.findIndex(i => i.name === "min_frames") ?? -1;
    const newOrder = data.properties?.arbor_min_frames_after_group_size || (minPort >= 2 &&
      data.inputs[minPort - 2].name === "max_size" && data.inputs[minPort - 1].name === "group_size" &&
      data.inputs[minPort + 1]?.name === "paste");
    // In a positional save the mask/bbox combo moves right by one when min_frames is present.
    if (newOrder || minPort >= 0 || Object.hasOwn(named, "min_frames") || ["mask", "bbox"].includes(values[order.indexOf("paste") + 1])) {
      order.splice(order.indexOf(newOrder ? "paste" : "max_size"), 0, "min_frames");
    }
    // Both independent-feather layouts append it after temporal_blend. A boolean in the
    // same position is an older alignment switch and must never become an opacity.
    if (values.length === order.length + 1 && typeof values.at(-1) === "number") order.push("image_feather");
  }
  const saved = Object.fromEntries(order.slice(0, values.length).map((name, i) => [name, values[i]]));
  Object.assign(saved, named);
  // Sparse older saves could omit controls that still had their former defaults.
  saved.grow ??= .10;
  saved.feather ??= .10;
  // Absent on single-feather workflows. Keep following the sampling control, even if wired.
  saved.image_feather ??= -1;
  if (data.widgets_values_named) data.widgets_values_named = { ...named, image_feather: saved.image_feather };
  data.widgets_values = widgets.filter(w => w.serialize !== false).map(w => saved[w.name] ?? w.value);
}

app.registerExtension({
  name: "Arbor.RegionRedraw",
  beforeConfigureGraph(graphData) {
    moveReportLast(graphData);
  },
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "Arbor_H3RegionRedraw") return;
    // Nodes 2.0 places growing sockets among widget rows by their input slot indices.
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
      const result = configure.call(this, data, ...args);
      // Older workflows could save a frame threshold above the current upper limit.
      const frames = this.widgets.find(w => w.name === "min_frames");
      if (frames && frames.value > frames.options?.max) frames.value = frames.options.max;
      return result;
    };
  },
  nodeCreated(node) {
    if (node.comfyClass !== "Arbor_H3RegionRedraw") return;
    // Older frontends may save only positional values for widgets, without socket names.
    node.properties.arbor_min_frames_after_group_size = true;
    // ComfyUI appends optional controls after required ones. Move only this control,
    // with its connectable input, before any saved values or links are restored.
    for (const fields of [node.widgets, node.inputs]) {
      const min = fields.findIndex(field => field.name === "min_frames");
      const paste = fields.findIndex(field => field.name === "paste");
      const target = min < paste ? paste - 1 : paste;
      if (min >= 0 && paste >= 0 && min !== target) {
        const [frames] = fields.splice(min, 1);
        fields.splice(target, 0, frames);
      }
    }
  },
});
