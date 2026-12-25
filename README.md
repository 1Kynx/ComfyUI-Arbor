# ComfyUI-Arbor

Grasshopper-style **data trees**, a data **Panel**, **multi-image compare** and **XY grids** for ComfyUI.
Built on the v3 node schema; the custom widgets work in both the classic canvas and Nodes 2.0 (Vue).

![Load Media, Tree Branch, Panel, Split Grid and the Compare Viewer on a ComfyUI canvas](docs/overview.jpg)

> Inspired by Grasshopper. Not affiliated with Robert McNeel & Associates.

## Why trees

ComfyUI natively only has flat lists. A data tree keeps *structure*: every item lives on a path like `{0;2}`,
so "6 images" can stay "3 rows × 2 columns" all the way to your comparison sheet.

### XY plot in four nodes

```
Panel (cfg: 3 5 7) ──x─┐                ┌─ x ──► KSampler.cfg ─┐
                       ├─ XY Lists ─────┤                       ├─► VAE Decode ─► Image Grid
Panel (prompts) ────y──┘                ├─ y ──► CLIP Text ─────┘                    ▲ shape
                                        └─ shape ────────────────────────────────────┘
```

**XY Lists** turns parameter values into every combination as aligned plain data — ordinary nodes run once
per combination — plus the **shape** of the runs. **Image Grid** takes the decoded images and that shape and
draws the sheet as rows × columns, already labelled: the shape names every row after its x value and holds
the y values as columns.

### Trees and plain data

There are no conversion nodes to remember. Every tree input accepts plain values and native lists (they
become branch `{0}`). The data nodes (Panel, Split Text, Prompt Template, Expression, Random, Collect) also output
their items as plain `data`, so ordinary nodes run once per item. For any other tree, **Tree to Data** is the
small bridge: *data* is every item, *shape* remembers the branches. Two or three trees of the same layout
(e.g. pictures and their edit instructions) flatten side by side with **XY Lists** in *zip* mode, item k with
item k. Either way **Construct Tree** (or **Image Grid**) with that *shape* puts the results back.

### Nesting

Branches can hold branches — `{scene;shot}`, `{character;outfit}` — and the operations understand it:

- **Data matching is Grasshopper's.** When a node combines trees (Expression, Dispatch, Cross Reference),
  branches pair in order — the tree with fewer branches repeats its last one — items pair longest-list,
  and the result takes the paths of the input with the longest paths. So combine data at the level where
  the branches line up (one description per character with that character's outfits), then go deeper.
- **Names ride along.** A branch can carry a name (`# Arrival` in a Panel, a folder in Load Folder,
  an x value in XY Lists). After Graft or Cross Reference it names the group, labels read `Mira · lab coat`,
  Shift Paths −1 folds back to `Mira`, and grids, Panels, sliders and saved folders show them.
  Expression sees it as `name`.
- **Uneven is fine.** Three outfits for one character, two for the next; two edits for one scene, one for
  another — counts per branch never have to line up.

## Nodes

| Category | Nodes |
|---|---|
| **Arbor/Media** | Compare Viewer · Image Grid · Video Grid · [Mask Track Preview](web/docs/Arbor_MaskPreview.md) · Split Grid · Load Media · Load Folder · Save by Path · Smart Resize · Batch Pick |
| **Arbor/Data** | Panel · Number Slider · Number Sequence · Split Text · Prompt Template · Expression · Random · Collect · Index Switch |
| **Arbor/Tree** | XY Lists · Tree to Data · Construct Tree · Reshape Tree · Tree Branch · Merge · Tree Statistics |
| **Arbor/List** | List Item · Dispatch · Partition · Repeat · Sort List · Cross Reference |
| **Arbor/Sampling** | Tiled Refine for MiniMax H3 · Add Guide Frames for MiniMax H3 · [Split and Merge for MiniMax H3](web/docs/Arbor_Rebatch.md) · [Streaming Decode for MiniMax H3](web/docs/Arbor_H3StreamDecode.md) · Region Redraw for MiniMax H3 |

*Media*: viewing, gridding, loading, saving and resizing pictures, videos and audio. *Data*: where values come from (typed,
slid, generated, computed) and which one goes on. *Tree*: building, reshaping and flattening trees. *List*: the same operation on every branch.
*Sampling*: re-sampling an existing MiniMax H3 video close to the original — overlapping spatial tiles that keep the whole
timeline (2K refine on 16 GB, faster and closer to the original than one canvas) and single-frame guides from the original.

For long H3 clips, merge the sampled **LATENT** windows with **Split and Merge for MiniMax H3**,
then connect **Streaming Decode for MiniMax H3** directly to **Save Video**. The decoder writes
frames to a temporary video as it goes. Keep 24 fps for H3 timing and leave the saver on auto
for the default H.264 output. See the [streaming guide](web/docs/Arbor_H3StreamDecode.md) for other codecs.

## Languages and help

Node names, descriptions, inputs, outputs, tooltips and the widgets' own UI text follow ComfyUI's
language setting (*Settings → Comfy → Locale*) — English and Simplified Chinese are included, other
languages fall back to English. Every node has a help page (inputs, outputs, how to use, examples)
in the **Info** tab of ComfyUI's right-side panel.

The help generator reads `tools/node_info.py`, `tools/node_info_tree.py` and `tools/node_info_sampling.py`.

```
python_embeded\python.exe tools\build_locales.py <path-to-ComfyUI>
```

writes `locales/<lang>/nodeDefs.json` and `web/docs/<node>/<lang>.md`.

## Install

Clone into `ComfyUI/custom_nodes/` and restart. No extra dependencies. Tested on ComfyUI 0.42.

## License

MIT — see `LICENSE`.
