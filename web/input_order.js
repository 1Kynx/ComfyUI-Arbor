import { app } from "../../scripts/app.js";

// Older previews saved [color, opacity, fps, expand, save_preview]. Color
// extensions sometimes appended extra swatches named color#1, color#2, etc.
function migrateMaskPreview(node, saved) {
  const removed = name => /^(?:color(?:#\d+)?|save_preview)$/.test(name);
  const positional = Array.isArray(saved.widgets_values);
  const values = positional ? saved.widgets_values : [];
  const named = { ...(positional ? {} : saved.widgets_values), ...saved.widgets_values_named };
  const legacy = values.length >= 4 && (typeof values[0] === "string" || values[0] == null);
  if (!legacy && !Object.keys(named).some(removed) && !saved.inputs?.some(i => removed(i.name))) return saved;

  const start = legacy ? 1 : 0;
  const controls = ["opacity", "fps", "expand"];
  const data = { ...saved, widgets_values: controls.map((name, i) => named[name] ?? values[start + i]) };
  for (const key of Object.keys(named)) if (removed(key)) delete named[key];
  if (!positional || saved.widgets_values_named) data.widgets_values_named = named;
  if (saved.inputs) data.inputs = saved.inputs.filter(input => {
    if (!removed(input.name)) return true;
    const link = input.link == null ? null : node.graph?.getLink(input.link);
    if (link && link.target_id === node.id) node.graph.removeLink(link.id);
    return false;
  });
  return data;
}

app.registerExtension({
  name: "Arbor.InputOrder",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name === "Arbor_MaskPreview") {
      const configure = nodeType.prototype.configure;
      nodeType.prototype.configure = function (data, ...args) {
        return configure.call(this, migrateMaskPreview(this, data), ...args);
      };
    }
    // Nodes 2.0 inserts growing sockets among widget rows by input slot index.
    // ComfyUI creates the listed inputs first, then all remaining inputs.
    if (nodeData.name === "Arbor_PromptTemplate") {
      nodeData.input_order = { ...nodeData.input_order, required: [], optional: ["vars"] };
    } else if (nodeData.name === "Arbor_IndexSwitch") {
      nodeData.input_order = { ...nodeData.input_order, required: ["inputs", "index"] };
    }
  },
});
