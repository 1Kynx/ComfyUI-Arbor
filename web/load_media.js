/* Arbor · Load Media
 *
 * The node keeps its file list as text in the hidden `files` widget, the Panel's
 * way: `# name` starts a named group, an empty line a new group, every other
 * line is a file: absolute, output/…, arbor:… or relative to ComfyUI's input folder.
 * List view: groups of thumbnails — rename a group, drag files to reorder or
 * move them between groups, × to remove. Text view: edit the list directly.
 * Add…: one system dialog (system_dialog.js) — pick files, or go into a folder and press Add
 * without picking any to take the whole folder (subfolders become groups). Files are used where
 * they are.
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { injectStyle, el, isolatePointer, isolateKeys, markChanged, chain, hideWidget, t, tn, onLocaleChange } from "./arbor_common.js";
import { systemDialog } from "./system_dialog.js";

const NODE = "Arbor_LoadMedia";
const KIND_EXT = {
  image: [".png", ".jpg", ".jpeg", ".webp"],
  video: [".mp4", ".mov", ".webm", ".mkv", ".avi"],
  audio: [".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus"],
};
const kindOf = (f) => {
  const ext = f.slice(f.lastIndexOf(".")).toLowerCase();
  return Object.keys(KIND_EXT).find((k) => KIND_EXT[k].includes(ext)) || null;
};
const baseName = (f) => f.split(/[\\/]/).pop();

export function parseList(text) {
  const groups = [];
  let cur = null;
  for (const raw of String(text || "").split(/\r?\n/)) {
    const line = raw.trim();
    if (line.startsWith("#")) {
      cur = { name: line.replace(/^#+/, "").trim(), files: [] };
      groups.push(cur);
    } else if (!line) {
      cur = null;
    } else {
      if (!cur) groups.push((cur = { name: "", files: [] }));
      cur.files.push(line.replace(/^"|"$/g, ""));
    }
  }
  return groups;
}

export function formatList(groups) {
  return groups
    .filter((g) => g.name || g.files.length)
    .map((g) => [g.name ? `# ${g.name}` : null, ...g.files].filter((l) => l !== null).join("\n"))
    .join("\n\n");
}

class MediaView {
  constructor(node) {
    this.node = node;
    this.groups = [];
    this.current = 0;       // group that "Add selected" fills
    this.mode = node.properties?.arbor_view || "list";
    this.build();
  }

  w(name) { return this.node.widgets?.find((w) => w.name === name); }

  build() {
    const root = (this.root = el("div", "arb arb-media"));
    const bar = el("div", "arb-bar");
    this.pickBtn = el("button", "arb-btn arb-btn-main");
    this.pickBtn.addEventListener("click", () => this.pick());
    this.seg = el("div", "arb-seg", `<button data-m="list"></button><button data-m="text"></button>`);
    this.seg.addEventListener("click", (e) => {
      const m = e.target?.dataset?.m;
      if (!m || m === this.mode) return;
      this.mode = m;
      this.node.properties.arbor_view = m;
      this.render();
    });
    this.info = el("span", "arb-sub");
    this.addBtn = el("button", "arb-btn");
    this.addBtn.addEventListener("click", () => {
      this.groups.push({ name: "", files: [] });
      this.current = this.groups.length - 1;
      this.save();
      this.render();
    });
    bar.append(this.pickBtn, this.seg, this.info, el("span", "arb-sp"), this.addBtn);

    this.body = el("div", "arb-media-body");
    this.ta = el("textarea", "arb-media-ta");
    this.ta.spellcheck = false;
    this.ta.addEventListener("input", () => {
      this.groups = parseList(this.ta.value);
      this.write(this.ta.value);
      this.updateInfo();
    });
    isolateKeys(this.ta);
    root.append(bar, this.body, this.ta);
    for (const part of [bar, this.body, this.ta]) isolatePointer(part);
  }

  /* ------------------------------------------------------- model <-> widget */

  sync() {
    const fw = this.w("files");
    hideWidget(fw);
    this.groups = parseList(fw?.value);
    this.current = Math.min(this.current, Math.max(0, this.groups.length - 1));
    this.render();
  }

  write(text) {
    const fw = this.w("files");
    if (!fw || fw.value === text) return;
    fw.value = text;
    fw.callback?.(text);
    markChanged(this.node);
  }

  save() {
    this.write(formatList(this.groups));
  }

  thumbURL(entry) {
    const q = new URLSearchParams({ path: entry, size: "160" });
    return api.apiURL(`/arbor/media/thumb?${q}`);
  }

  updateInfo() {
    const n = this.groups.reduce((s, g) => s + g.files.length, 0);
    this.info.textContent = n ? `${tn("file", n)} · ${tn("group", this.groups.filter((g) => g.files.length).length)}` : "";
  }

  /* ------------------------------------------------------- drawing */

  render() {
    this.pickBtn.textContent = t("addMedia");
    this.pickBtn.title = t("addMediaTip");
    this.addBtn.textContent = t("addGroup");
    this.seg.children[0].textContent = t("viewList");
    this.seg.children[1].textContent = t("viewText");
    for (const b of this.seg.children) b.classList.toggle("on", b.dataset.m === this.mode);
    this.updateInfo();
    const text = this.mode === "text";
    this.body.style.display = text ? "none" : "";
    this.ta.style.display = text ? "" : "none";
    this.addBtn.style.display = text ? "none" : "";
    this.body.textContent = "";
    if (text) {
      if (document.activeElement !== this.ta) this.ta.value = this.w("files")?.value ?? "";
      this.ta.placeholder = t("mediaTextPh");
      return;
    }
    if (!this.groups.length) {
      this.body.appendChild(el("div", "arb-empty")).textContent = t("mediaEmpty");
      return;
    }
    this.groups.forEach((g, gi) => this.body.appendChild(this.groupEl(g, gi)));
  }

  groupEl(g, gi) {
    const box = el("div", "arb-media-group" + (gi === this.current ? " on" : ""));
    box.addEventListener("pointerdown", () => {
      if (this.current !== gi) {
        this.body.children[this.current]?.classList.remove("on");
        this.current = gi;
        box.classList.add("on");
      }
    });
    const hd = box.appendChild(el("div", "arb-media-hd"));
    hd.appendChild(el("span", "arb-path")).textContent = `{${gi}}`;
    const name = hd.appendChild(el("input", "arb-media-name"));
    name.value = g.name;
    name.placeholder = t("groupName");
    name.addEventListener("input", () => { g.name = name.value.replace(/\n/g, " "); this.save(); });
    isolateKeys(name);
    hd.appendChild(el("span", "arb-n")).textContent = tn("file", g.files.length);
    hd.appendChild(el("span", "arb-sp"));
    const del = hd.appendChild(el("button", "arb-media-x", "×"));
    del.title = t("removeGroup");
    del.addEventListener("click", () => {
      this.groups.splice(gi, 1);
      this.current = Math.min(this.current, Math.max(0, this.groups.length - 1));
      this.save();
      this.render();
    });

    const grid = box.appendChild(el("div", "arb-media-grid"));
    g.files.forEach((f, fi) => grid.appendChild(this.tileEl(f, gi, fi)));
    if (!g.files.length) grid.appendChild(el("div", "arb-media-hint")).textContent = t("groupEmpty");
    // dropping on the group's free space appends to it
    grid.addEventListener("dragover", (e) => { if (this.drag) { e.preventDefault(); grid.classList.add("over"); } });
    grid.addEventListener("dragleave", () => grid.classList.remove("over"));
    grid.addEventListener("drop", (e) => {
      grid.classList.remove("over");
      if (!this.drag || e.target.closest(".arb-media-tile")) return;
      e.preventDefault();
      this.move(this.drag, gi, g.files.length);
    });
    return box;
  }

  tileEl(f, gi, fi) {
    const kind = kindOf(f);
    const tile = el("div", `arb-media-tile k-${kind || "x"}`);
    tile.title = f;
    tile.draggable = true;
    if (kind === "image" || kind === "video") {
      const img = tile.appendChild(el("img"));
      img.loading = "lazy";
      img.src = this.thumbURL(f);
      img.addEventListener("error", () => { img.remove(); tile.classList.add("noimg"); });
    }
    tile.appendChild(el("span", "arb-media-badge")).textContent = kind === "video" ? "▶" : kind === "audio" ? "♪" : "";
    tile.appendChild(el("span", "arb-media-fn")).textContent = baseName(f);
    const x = tile.appendChild(el("button", "arb-media-x", "×"));
    x.title = t("remove");
    x.addEventListener("click", (e) => {
      e.stopPropagation();
      this.groups[gi].files.splice(fi, 1);
      this.save();
      this.render();
    });
    tile.addEventListener("dragstart", (e) => {
      this.drag = { gi, fi };
      e.dataTransfer.effectAllowed = "move";
      e.dataTransfer.setData("text/x-arbor-media", f);
    });
    tile.addEventListener("dragend", () => { this.drag = null; });
    tile.addEventListener("dragover", (e) => { if (this.drag) { e.preventDefault(); tile.classList.add("over"); } });
    tile.addEventListener("dragleave", () => tile.classList.remove("over"));
    tile.addEventListener("drop", (e) => {
      tile.classList.remove("over");
      if (!this.drag) return;
      e.preventDefault();
      e.stopPropagation();
      this.move(this.drag, gi, fi);
    });
    return tile;
  }

  move(from, gi, fi) {
    const [f] = this.groups[from.gi].files.splice(from.fi, 1);
    if (from.gi === gi && from.fi < fi) fi -= 1;
    this.groups[gi].files.splice(fi, 0, f);
    this.drag = null;
    this.save();
    this.render();
  }

  /* ------------------------------------------------------- adding files */

  append(entries, name) {
    if (!entries.length) return;
    let g = this.groups[this.current];
    if (name != null || !g) {
      g = { name: name || "", files: [] };
      this.groups.push(g);
      this.current = this.groups.length - 1;
    }
    for (const entry of entries) g.files.push(entry);
  }

  /* the system dialog opens where the last pick was, else next to the last file in the list */
  get start() {
    if (this.node.properties.arbor_dir) return this.node.properties.arbor_dir;
    for (let i = this.groups.length - 1; i >= 0; i--) {
      const files = this.groups[i].files;
      if (files.length) return files[files.length - 1];
    }
    return "";
  }

  remember(r) {
    if (r?.dir) this.node.properties.arbor_dir = r.dir;
  }

  /* files go into the selected group; a folder comes back as its own named groups */
  async pick() {
    const r = await systemDialog("any", this.start, t("dialogAdd"), { ok_label: t("dialogOk"), this_folder: t("thisFolder") });
    this.remember(r);
    if (!r || (!r.entries.length && !r.groups?.length)) return;
    // Import all folders before serializing the widget and building any thumbnails.
    this.append(r.entries);
    for (const g of r.groups || []) this.append(g.files, g.name);
    this.save();
    this.render();
  }
}

app.registerExtension({
  name: "Arbor.LoadMedia",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE) return;
    injectStyle();

    chain(nodeType.prototype, "onNodeCreated", function () {
      this.properties ||= {};
      const view = new MediaView(this);
      this.__arborMedia = view;
      const off = onLocaleChange(() => view.render());
      chain(this, "onRemoved", off);
      const dom = this.addDOMWidget("arbor_media", "arbor-media", view.root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 180,
      });
      dom.serialize = false;
      view.sync();
      const [w, h] = this.size || [0, 0];
      this.setSize?.([Math.max(w, 380), Math.max(h, 360)]);
    });

    chain(nodeType.prototype, "onConfigure", function () {
      this.__arborMedia?.sync();
    });
  },
});
