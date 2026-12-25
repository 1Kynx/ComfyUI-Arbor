import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { runInNewContext } from "node:vm";

const source = await readFile(new URL("../web/input_order.js", import.meta.url), "utf8");
let extension;
runInNewContext(source.replace(/^import .*?;\r?\n/, ""), {
  app: { registerExtension(value) { extension = value; } },
});
class Preview {
  id = 56;
  configure(data) { return data; }
}
extension.beforeRegisterNodeDef(Preview, { name: "Arbor_MaskPreview" });
const node = new Preview();
const current = { opacity: 0, fps: 23.976, expand: .12 };
const old = { color: "#ffffff", ...current, save_preview: true, "color#1": "#333333", "color#2": "#aaaaaa" };
const inputs = [{ name: "images", link: 1 }, { name: "mask", link: 2 }];
for (const saved of [
  { widgets_values: Object.values(old) },
  { widgets_values: old },
  { widgets_values_named: old },
  { widgets_values: ["#ffffff", .5, 24, 0, false], widgets_values_named: old },
]) {
  const data = node.configure({ ...saved, color: "#123456", inputs: [...inputs, { name: "save_preview" }] });
  assert.deepEqual([...data.widgets_values], Object.values(current));
  if (data.widgets_values_named) assert.deepEqual({ ...data.widgets_values_named }, current);
  assert.deepEqual(data.inputs, inputs);
  assert.equal(data.color, "#123456");
  assert.equal(node.configure(data), data);
}
const fresh = { inputs, widgets_values: [0.5, 24, 0] };
assert.equal(node.configure(fresh), fresh);
console.log("Mask Track Preview restores three controls and ignores duplicate color widgets.");
