import { app } from "../../scripts/app.js";

app.registerExtension({
  name: "Arbor.InputOrder",
  beforeRegisterNodeDef(_nodeType, nodeData) {
    // Nodes 2.0 inserts growing sockets among widget rows by input slot index.
    // ComfyUI creates the listed inputs first, then all remaining inputs.
    if (nodeData.name === "Arbor_PromptTemplate") {
      nodeData.input_order = { ...nodeData.input_order, required: [], optional: ["vars"] };
    } else if (nodeData.name === "Arbor_IndexSwitch") {
      nodeData.input_order = { ...nodeData.input_order, required: ["inputs", "index"] };
    }
  },
});
