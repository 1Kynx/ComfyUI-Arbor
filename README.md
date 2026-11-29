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
| **Arbor/Media** | Compare Viewer · Image Grid · Video Grid · Split Grid · Load Media · Load Folder · Save by Path · Smart Resize · Batch Pick |
| **Arbor/Data** | Panel · Number Slider · Number Sequence · Split Text · Prompt Template · Expression · Random · Collect · Index Switch |
| **Arbor/Tree** | XY Lists · Tree to Data · Construct Tree · Reshape Tree · Tree Branch · Merge · Tree Statistics |
| **Arbor/List** | List Item · Dispatch · Partition · Repeat · Sort List · Cross Reference |
| **Arbor/Sampling** | Tiled Refine for MiniMax H3 · Add Guide Frames for MiniMax H3 · Region Redraw for MiniMax H3 |

*Media*: viewing, gridding, loading, saving and resizing pictures, videos and audio. *Data*: where values come from (typed,
slid, generated, computed) and which one goes on. *Tree*: building, reshaping and flattening trees. *List*: the same operation on every branch.
*Sampling*: re-sampling an existing MiniMax H3 video close to the original — overlapping spatial tiles that keep the whole
timeline (2K refine on 16 GB, faster and closer to the original than one canvas) and single-frame guides from the original.

Grasshopper's tree operations are grouped by what they do instead of one node each: **Reshape Tree** is Graft,
Flatten, Simplify, Flip Matrix, Shift Paths and Renumber (pick the mode); **Merge** also entwines; **List Item**
takes `0`, `-1`, `0, 2`, `1:4`, `2-5` or `::2`, so it covers Sub List; **Sort List** also reverses.
Searching for any of the Grasshopper names finds the right node.

**Compare Viewer** (formerly Image Slider) — connect any number of images, videos or audio (inputs grow
as you connect) — single values, batches or whole trees; slides from a named branch are labelled with its name, and an
optional *labels* list names the items too (*Mei · back*); with several named branches a chip shows
one branch at a time.
*Flip*: drag the scrubber or press ← → to step through them. *Wipe*: A/B split that follows the pointer;
with audio, A and B are stacked and you hear the half under the pointer. Videos and audio share one
play / seek / loop bar and keep their time when you switch slides, so A/B comparisons stay on the same
moment. *Real* keeps relative sizes, *Fit* fills the stage. Double-click opens the file.

**Video Grid** — Image Grid for video: each branch a row, each clip a column, all playing in sync in one
labelled video (shorter clips hold their last frame). Same shape / label inputs as Image Grid, plus the
frame rate and an optional mix of every clip's sound.

**Grid layout** (Image Grid and Video Grid) — *captions*: one text per cell (prompts, seeds, file names), under
the cell or on a bar over the picture; *columns*: wrap every branch after N cells, so a flat list becomes an even
block; *fit = fill* crops each picture to cover its cell; long row labels stand up by themselves
(*label_direction* auto — Chinese stacked upright, other text rotated).

**Collect** — gather any values, not only text (pictures, masks, latents, audio, video), into data: one
branch per input, named one per line in the names box, or all in one list. Connect the results of different
pipelines and an Image Grid compares them, one labelled row each.

**Panel** — works both ways, like Grasshopper's panel.
*Connected*: a viewer. Trees show collapsible branches with paths, names and counts, images show thumbnails,
long text folds to four lines (*more* unfolds it), every item has its own copy button, and ⤢ opens a
large view; audio and video items show their length, rate and size. Data passes through unchanged.
When everything upstream is a lightweight data node (Arbor data/tree/list nodes, core primitives,
string and math nodes) the view updates **live** as you edit — no run needed (green dot).
Anything heavier upstream (samplers, loaders, …) never runs on its own; the Panel then shows the last run.
*Unconnected*: type data in. **Lines** mode: each line is an item, an empty line starts a new branch,
a `# title` line names its branch (the name becomes a grid row label and a folder name downstream),
and a gutter shows every line's branch path and index (coloured by type). **Text** mode: the whole text
is one item. **123 / abc** toggles reading values (`7` → INT, `3.5` → FLOAT, `true` → BOOLEAN).
Long lines wrap; ⤢ opens a large editor; Ctrl+Enter still queues. Outputs `data` (every item, flattened) and `tree`.

**Number Slider** — one bar: drag across it to set the value (Shift = fine), click it to type
(a value outside the range widens the range), scroll or ← → to step. Click *min*, *step* or *max* under
the bar to edit them; step 1 gives whole numbers, 0 is continuous. A single output connects to INT and FLOAT inputs alike; live Panels
follow while you drag.

**True / false** — Dispatch's pattern input takes typed text (`T F`), a native BOOLEAN,
a list of BOOLEANs, or a boolean tree such as Expression `x > 2` (its branches pair with the list's
in order, like Grasshopper).
Index Switch takes a BOOLEAN as its index (False = 0, True = 1).

**Prompt Template** — `a photo of {a}, {b}` filled from trees. *Cross* builds every combination as a
grid-ready tree (rows = `{a}`, columns = the last variable); *zip* pairs items one by one.

**Expression** — per-item formula like `x * 2 + i` or `upper(x) if len(x) > 2 else x`.
Names: `x`, `y` (matched like Grasshopper: branches in order, items longest-list), `i` item index,
`b` branch index, `n` branch length, `name` the branch's name.
A safe evaluator: no attribute access or imports.

**Load Media** — several Load Image nodes in one, for pictures, videos and audio: **Add…** opens the system's own file dialog: pick
files, or press Add inside a folder to take all of it (subfolders become groups); files are used where they are, shown as thumbnails. Groups are named branches (`# name` in the list, editable as text); drag thumbnails to reorder.
Outputs *files* and *names* as data trees (one branch per group — take a group out with **Tree Branch** by its name) and *images*, *videos*, *audio* as plain data for ordinary nodes.

**Load Folder / Save by Path** — pictures, videos and audio by tree. Subfolders become branches on the way
in, named after the folder; branches become subfolders (or filename parts) on the way out — `prefix/0-1/000.png`,
or `prefix/0 · Arrival/…` for a named branch — with optional names per file. Pictures are saved as PNG, videos
as MP4, audio as FLAC, text as TXT. Saved trees load back with their names; `output/…` paths read from
ComfyUI's output folder, `arbor:…` from Arbor's sample media. Both path boxes have a
folder icon (system dialog); Save by Path also takes absolute paths — outside the output folder only while
ComfyUI listens on this computer alone (or with `ARBOR_SAVE_ANYWHERE=1`).

**Smart Resize** — longest / shortest side, megapixels, fit, fill & crop or scale; snaps to multiples of
8/16/32/64. Only the fields for the chosen mode are shown.

**Index Switch** — pick input N; unselected inputs are lazy and never execute.

## Languages and help

Node names, descriptions, inputs, outputs, tooltips and the widgets' own UI text follow ComfyUI's
language setting (*Settings → Comfy → Locale*) — English and Simplified Chinese are included, other
languages fall back to English. Every node has a help page (inputs, outputs, how to use, examples)
in the **Info** tab of ComfyUI's right-side panel.

All of it is generated from `tools/node_info.py` + `tools/node_info_tree.py`:

```
python_embeded\python.exe tools\build_locales.py <path-to-ComfyUI>
```

writes `locales/<lang>/nodeDefs.json` and `web/docs/<node>/<lang>.md`.

## Install

Clone into `ComfyUI/custom_nodes/` and restart. No extra dependencies. Tested on ComfyUI 0.42.

## License

MIT — see `LICENSE`.
