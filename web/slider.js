/* Arbor · Compare Viewer (node id Arbor_ImageSlider, its first name)
 *
 * Slides are images, videos or audio clips.
 * Flip mode: one slide at a time; drag the scrubber under the stage (or use
 *            ← →) to move through every connected slide.
 * Wipe mode: A (chosen from the chip) against B (the scrubber). Two pictures or
 *            videos are split by a divider that follows the pointer; when either
 *            is audio they are stacked, A on top, and you hear the half under
 *            the pointer.
 * Videos and audio share one clock (play / seek / loop under the stage) and keep
 * their place when you switch slides, so an A/B listen stays on the same moment.
 * Pictures of different sizes share one stage: "Real" keeps their relative
 * scale (a 512px image looks half as big as a 1024px one), "Fit" scales each
 * one to fill the stage.
 */

import { app } from "../../scripts/app.js";
import { injectStyle, el, viewURL, isolatePointer, markChanged, chain, showMenu, closeMenu, ICONS, t, onLocaleChange } from "./arbor_common.js";

const NODE = "Arbor_ImageSlider";
const TIMED = new Set(["video", "audio"]);
const KIND_MARK = { image: "", video: "▶ ", audio: "♪ " };

function fmtTime(s) {
  const tenths = Math.round(Math.max(0, s || 0) * 10);
  const m = Math.floor(tenths / 600);
  return `${m}:${((tenths - m * 600) / 10).toFixed(1).padStart(4, "0")}`;
}

/* One picture / video / waveform on the stage (A or B).
   A video isn't put on the page: its frames are drawn into a canvas. A <video> on screen is scaled and
   post-processed by the browser and graphics driver in ways that can differ between two players (one side
   sharpened or blocky); a canvas shows the decoded pixels, the same way for A and B. */
class Layer {
  constructor(stage, onMeta) {
    this.img = el("img");
    this.video = el("video");
    this.video.playsInline = true;
    this.video.preload = "auto";
    this.video.muted = true;
    this.screen = el("canvas");
    this.onFrame = () => {
      if (this.media !== this.video) return;
      this.paint(true);
      this.frameId = this.video.requestVideoFrameCallback(this.onFrame);
    };
    for (const ev of ["loadeddata", "seeked"]) this.video.addEventListener(ev, () => this.settle());
    this.audio = el("audio");
    this.audio.preload = "auto";
    this.wave = el("canvas", "arb-cmp-wave");
    for (const m of [this.video, this.audio]) m.addEventListener("loadedmetadata", () => {
      if (m === this.media) onMeta(this);
    });
    stage.append(this.img, this.screen, this.wave);
    this.slide = null;
  }

  get kind() { return this.slide?.kind || null; }
  // a twin (A on the same clip as B) has no player of its own: it shows B's frames
  get media() { return this.twin ? null : this.kind === "video" ? this.video : this.kind === "audio" ? this.audio : null; }
  get elm() { return this.kind === "video" ? this.screen : this.kind === "audio" ? this.wave : this.img; }
  get dur() { return this.slide?.dur || this.twin?.dur || this.media?.duration || 0; }

  // Keep the seek just inside the stream. Subtracting a fixed 40 ms
  // leaves a 30 or 60 fps clip on an earlier frame.
  at(time) {
    return this.dur ? Math.min(time, Math.max(0, this.dur - 0.001)) : time;
  }

  show(slide, twin = null) {
    if (this.slide === slide && this.twin === twin) return;
    const before = this.media;
    this.slide = slide || null;
    this.twin = twin;
    if (before && before !== this.media) {
      before.pause();
      before.removeAttribute("src");
      delete before.dataset.src;
      before.load(); // release decoder and cancel pending network reads
    }
    if (this.kind !== "image" && this.img.dataset.src) {
      this.img.removeAttribute("src");
      delete this.img.dataset.src;
    }
    if (this.media !== this.video) {
      clearTimeout(this.settling);
      if (this.frameId != null) this.video.cancelVideoFrameCallback(this.frameId);
      this.frameId = null;
      if (this.screen.width) this.screen.width = 0;
    }
    if (this.kind !== "audio") {
      if (this.wave.width) this.wave.width = 0;
      this.waveform = null;
    }
    this.img.style.display = this.kind === "image" ? "" : "none";
    this.screen.style.display = this.media === this.video ? "" : "none";
    this.wave.style.display = this.kind === "audio" ? "" : "none";
    if (!slide || twin) return;
    const target = slide.kind === "image" ? this.img : this.media;
    const url = viewURL(slide);
    if (target.dataset.src !== url) {
      target.dataset.src = url;
      target.src = url;
      this.tries = 0;
      this.nudge = 0;
      if (target === this.video) {
        clearTimeout(this.settling);
        this.screen.width = 0;  // no frame of the previous clip
        this.painted = -1;
        if (this.frameId == null && this.video.requestVideoFrameCallback) {
          this.frameId = this.video.requestVideoFrameCallback(this.onFrame);
        }
      }
    }
  }

  /* draw the player's current frame; without force, only when a new frame is due (the display
     refreshes faster than a clip's frame rate) */
  paint(force = false) {
    const v = this.video, c = this.screen;
    // mid-seek the decoder still holds the old frame: the seek's own repaints come after it
    if (this.media !== v || v.readyState < 2 || !v.videoWidth || v.seeking) return;
    // currentTime runs smoothly between frames, so compare frame numbers
    const frame = Math.floor(v.currentTime * (this.slide?.fps || 30) + 1e-3);
    if (c.width !== v.videoWidth || c.height !== v.videoHeight) {
      c.width = v.videoWidth;
      c.height = v.videoHeight;
    } else if (!force && frame === this.painted) {
      return;
    }
    c.getContext("2d").drawImage(v, 0, 0);
    this.painted = frame;
  }

  // Some hardware decoders still show the previous frame at 'seeked'.
  settle() {
    clearTimeout(this.settling);
    if (this.media !== this.video) return;
    let n = 0;
    const again = () => {
      if (!this.video.paused && this.frameId != null) return;
      this.paint(true);
      if (this.video.paused && ++n < (this.frameId != null ? 2 : 5)) this.settling = setTimeout(again, 100);
    };
    again();
  }

  stop() {
    this.video.pause();
    this.audio.pause();
  }

  place(b) {
    const e = this.elm;
    e.style.left = `${b.x}px`;
    e.style.top = `${b.y}px`;
    e.style.width = `${b.w}px`;
    e.style.height = `${b.h}px`;
    e.style.clipPath = "";
    this.box = b;
  }
}

class SliderView {
  constructor(node) {
    this.node = node;
    this.all = [];      // every slide the node sent
    this.slides = [];   // the ones of the chosen group
    this.prefetch = new Map();
    this.ticks = [];
    this.index = 0;     // flip: shown slide; wipe: B
    this.a = 0;         // wipe: A
    this.readProps();
    this.muted = false;
    this.div = 0.5;     // wipe divider, fraction of stage width
    this.top = false;   // stacked: pointer over the top half (A)
    this.time = 0;      // shared clock, seconds
    this.playing = false;
    this.timer = 0;   // clock tick while playing (a timer, not rAF: it keeps running when the canvas isn't painted)
    this.build();
  }

  build() {
    const root = (this.root = el("div", "arb arb-cmp"));
    root.tabIndex = 0;

    const bar = el("div", "arb-bar");
    this.seg = el("div", "arb-seg", `<button data-m="flip"></button><button data-m="wipe"></button>`);
    this.seg.addEventListener("click", (e) => {
      const m = e.target?.dataset?.m;
      if (m) this.setMode(m);
    });
    this.chipG = el("button", "arb-chip");
    this.chipG.addEventListener("click", () => this.pickGroup());
    this.chipA = el("button", "arb-chip");
    this.chipA.addEventListener("click", () => this.pickA());
    this.info = el("span", "arb-sub");
    this.scaleBtn = el("button", "arb-btn");
    this.scaleBtn.addEventListener("click", () => {
      this.scale = this.scale === "real" ? "fit" : "real";
      this.node.properties.arbor_scale = this.scale;
      markChanged(this.node);
      this.render();
    });
    this.openBtn = el("button", "arb-btn", ICONS.open);
    this.openBtn.addEventListener("click", () => {
      const s = this.slides[this.index];
      if (s) window.open(viewURL(s), "_blank");
    });
    bar.append(this.seg, this.chipG, this.chipA, this.info, el("span", "arb-sp"), this.scaleBtn, this.openBtn);

    const stage = (this.stage = el("div", "arb-cmp-stage"));
    const meta = (layer) => { this.sync(false, layer); this.layout(); this.transport(); };
    this.B = new Layer(stage, meta);
    this.A = new Layer(stage, meta);
    this.divEl = el("div", "arb-cmp-div");
    this.tagA = el("div", "arb-cmp-tag");
    this.tagB = el("div", "arb-cmp-tag");
    this.empty = el("div", "arb-empty");
    stage.append(this.divEl, this.tagA, this.tagB, this.empty);
    const overTop = (e, rect) => e.clientY - rect.top < rect.height / 2;
    stage.addEventListener("pointermove", (e) => {
      if (this.mode !== "wipe" || !this.slides.length) return;
      this.pointer = e;
      if (this.moveFrame) return;
      this.moveFrame = requestAnimationFrame(() => {
        this.moveFrame = 0;
        if (this.mode !== "wipe" || !this.slides.length) return;
        const r = stage.getBoundingClientRect();
        if (!r.width || !r.height) return;
        const before = this.audible();
        if (this.stacked()) {
          this.top = overTop(this.pointer, r);
        } else {
          this.div = Math.min(1, Math.max(0, (this.pointer.clientX - r.left) / r.width));
          this.clip();
        }
        if (this.audible() !== before) {
          this.sync(false);
          this.tags();
        }
      });
    });
    stage.addEventListener("pointerdown", (e) => {
      // Touch can select a side without a preceding pointermove.
      if (this.mode === "wipe" && !this.stacked()) return;
      const before = this.audible();
      if (this.stacked()) {
        cancelAnimationFrame(this.moveFrame);
        this.moveFrame = 0;
        this.top = overTop(e, stage.getBoundingClientRect());
      }
      const layer = this.audible();
      if (layer !== before) this.tags();
      if (layer.kind !== "audio" || !layer.box) {
        if (layer !== before) this.sync(false);
        return;
      }
      const wave = layer.wave.getBoundingClientRect();
      const f = (e.clientX - wave.left) / Math.max(1, wave.width);
      this.seek(Math.min(1, Math.max(0, f)) * layer.dur);
    });
    stage.addEventListener("dblclick", () => this.openBtn.click());

    // transport: shared clock for video and audio
    const tp = (this.tp = el("div", "arb-tp"));
    this.playBtn = el("button", "arb-btn");
    this.playBtn.addEventListener("click", () => this.toggle());
    this.timeEl = el("span", "arb-tp-time");
    this.trail = el("div", "arb-tp-rail", `<div class="arb-tp-line"><div class="arb-tp-fill"></div></div><div class="arb-tp-knob"></div>`);
    this.loopBtn = el("button", "arb-btn", ICONS.loop);
    this.loopBtn.addEventListener("click", () => {
      this.loop = !this.loop;
      this.node.properties.arbor_loop = this.loop;
      markChanged(this.node);
      this.transport();
    });
    this.muteBtn = el("button", "arb-btn");
    this.muteBtn.addEventListener("click", () => {
      this.muted = !this.muted;
      this.sync(false);
      this.tags();
      this.transport();
    });
    tp.append(this.playBtn, this.trail, this.timeEl, this.loopBtn, this.muteBtn);
    const seekAt = (e) => {
      const r = this.trail.getBoundingClientRect();
      this.seek(Math.min(1, Math.max(0, (e.clientX - r.left) / Math.max(1, r.width))) * this.length());
    };
    this.trail.addEventListener("pointerdown", (e) => {
      this.flushDrag();
      this.trail.setPointerCapture(e.pointerId);
      this.trail.classList.add("drag");
      seekAt(e);
    });
    this.trail.addEventListener("pointermove", (e) => {
      if (this.trail.classList.contains("drag")) this.drag(() => seekAt(e));
    });
    const endSeek = (e) => {
      if (!this.trail.classList.contains("drag")) return;
      this.flushDrag();
      this.trail.classList.remove("drag");
      try { this.trail.releasePointerCapture(e.pointerId); } catch {}
    };
    this.trail.addEventListener("pointerup", endSeek);
    this.trail.addEventListener("pointercancel", endSeek);
    this.trail.addEventListener("lostpointercapture", endSeek);

    // slide scrubber
    const scrub = (this.scrub = el("div", "arb-scrub"));
    this.rail = el("div", "arb-scrub-rail");
    this.fill = el("div", "arb-scrub-fill");
    this.knob = el("div", "arb-scrub-knob");
    this.tip = el("div", "arb-scrub-tip");
    this.rail.append(this.fill);
    scrub.append(this.rail, this.knob, this.tip);
    const at = (e) => {
      const r = this.rail.getBoundingClientRect();
      const n = this.slides.length;
      const f = Math.min(1, Math.max(0, (e.clientX - r.left) / Math.max(1, r.width)));
      return n > 1 ? Math.round(f * (n - 1)) : 0;
    };
    scrub.addEventListener("pointerdown", (e) => {
      if (!this.slides.length) return;
      this.flushDrag(); // a queued hover must not become the first movement of this drag
      scrub.setPointerCapture(e.pointerId);
      scrub.classList.add("drag");
      this.go(at(e));
      root.focus({ preventScroll: true });
    });
    scrub.addEventListener("pointermove", (e) => {
      if (!this.slides.length) return;
      this.drag(() => {
        const i = at(e);
        if (scrub.classList.contains("drag") && i !== this.index) this.go(i);
        else this.showTip(i);
      });
    });
    const end = (e) => {
      if (!scrub.classList.contains("drag")) return;
      this.flushDrag();
      scrub.classList.remove("drag");
      try { scrub.releasePointerCapture(e.pointerId); } catch {}
    };
    scrub.addEventListener("pointerup", end);
    scrub.addEventListener("pointercancel", end);
    scrub.addEventListener("lostpointercapture", end);

    root.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        this.go(this.index + (e.key === "ArrowRight" ? 1 : -1));
      } else if (e.key === " " && this.timed().length) {
        this.toggle();
      } else {
        return;
      }
      e.preventDefault();
      e.stopPropagation();
    });

    root.append(bar, stage, tp, scrub);
    for (const part of [stage, tp, scrub, bar]) isolatePointer(part);

    this.resize = new ResizeObserver(() => this.layout());
    this.resize.observe(stage);
    this.render();
  }

  // Only the last pointer sample before a repaint needs a seek or slide change.
  drag(fn) {
    this.pendingDrag = fn;
    if (!this.dragFrame) this.dragFrame = requestAnimationFrame(() => this.flushDrag());
  }

  flushDrag() {
    cancelAnimationFrame(this.dragFrame);
    this.dragFrame = 0;
    this.pendingDrag?.();
    this.pendingDrag = null;
  }

  // the node's saved settings; a loaded workflow sets them after the node (and this view) is created
  readProps() {
    const p = this.node.properties || {};
    this.group = p.arbor_group || "";  // "" = all
    this.mode = p.arbor_mode || "flip";
    this.scale = p.arbor_scale || "real";
    this.loop = p.arbor_loop ?? true;
  }

  destroy() {
    this.resize.disconnect();
    this.reset();
    this.A.show(null);
    this.B.show(null);
    this.all = this.slides = [];
  }

  reset() {
    closeMenu(this.root);
    clearInterval(this.timer);
    clearTimeout(this.dog);
    for (const id of [this.raf, this.dragFrame, this.moveFrame, this.prefetchFrame]) cancelAnimationFrame(id);
    this.moveFrame = this.dragFrame = this.prefetchFrame = 0;
    this.pendingDrag = this.pointer = null;
    this.playing = false;
    this.A.stop();
    this.B.stop();
    this.time = 0;
    for (const img of this.prefetch.values()) img.removeAttribute("src");
    this.prefetch.clear();
  }

  setMode(m) {
    this.mode = m;
    this.node.properties.arbor_mode = m;
    markChanged(this.node);
    if (m === "wipe" && this.index === this.a && this.slides.length > 1) {
      this.index = (this.a + 1) % this.slides.length;
    }
    this.render();
  }

  setSlides(slides) {
    this.all = slides || [];
    this.showGroup(this.group);
  }

  groups() {
    return [...new Set(this.all.map((s) => s.group).filter((g) => g != null))];
  }

  /* a slide without a group (a plain list next to a tree) belongs to every group */
  inGroup(s, g) {
    return !g || s.group == null || s.group === g;
  }

  /* show one group ("" = all); a group the new slides don't have falls back to all */
  showGroup(g) {
    if (g && !this.groups().includes(g)) g = "";
    if (g !== this.group) {
      this.group = g;
      this.node.properties.arbor_group = g;
      markChanged(this.node);
      this.index = this.a = 0;
    }
    this.slides = this.all.filter((s) => this.inGroup(s, g));
    const n = this.slides.length;
    this.index = Math.min(this.index, Math.max(0, n - 1));
    this.a = Math.min(this.a, Math.max(0, n - 1));
    if (this.mode === "wipe" && n > 1 && this.index === this.a) this.index = (this.a + 1) % n;
    this.reset();
    this.render();
  }

  // Keep only the adjacent pictures warm. A 64-slide group may contain full-resolution 4K PNGs.
  preload() {
    if (this.prefetchFrame) return;
    this.prefetchFrame = requestAnimationFrame(() => {
      this.prefetchFrame = 0;
      const urls = new Set();
      for (const i of [this.index - 1, this.index + 1]) {
        const s = this.slides[i];
        if (s?.kind === "image" && s !== this.A.slide) urls.add(viewURL(s));
      }
      for (const [url, img] of this.prefetch) {
        if (urls.has(url)) continue;
        img.removeAttribute("src");
        this.prefetch.delete(url);
      }
      for (const url of urls) {
        if (this.prefetch.has(url)) continue;
        const img = new Image();
        img.fetchPriority = "low";
        img.decoding = "async";
        img.src = url;
        this.prefetch.set(url, img);
      }
    });
  }
  go(i) {
    const n = this.slides.length;
    if (!n) return;
    i = Math.max(0, Math.min(n - 1, i));
    if (i === this.index) return;
    this.index = i;
    this.render();
  }

  pickGroup() {
    const groups = this.groups();
    if (groups.length < 2) return;
    const first = (g) => this.all.find((s) => (!g || s.group === g) && (s.kind === "image" || !s.kind));
    const count = (g) => this.all.filter((s) => this.inGroup(s, g)).length;
    showMenu(this.chipG, ["", ...groups].map((g) => ({
      label: `${g || t("allGroups")}  (${count(g)})`,
      img: first(g) ? viewURL(first(g)) : null, on: g === this.group,
      pick: () => this.showGroup(g),
    })));
  }

  pickA() {
    if (!this.slides.length) return;
    showMenu(this.chipA, this.slides.map((s, i) => ({
      label: `${KIND_MARK[s.kind] || ""}${s.label}  ${this.describe(s)}`,
      img: s.kind === "image" || !s.kind ? viewURL(s) : null, on: i === this.a,
      pick: () => { this.a = i; this.render(); },
    })));
  }

  describe(s) {
    if (s.kind === "audio") return fmtTime(s.dur);
    const size = s.w && s.h ? `${s.w}×${s.h}` : "";
    return s.kind === "video" ? [size, fmtTime(s.dur)].filter(Boolean).join(" · ") : size;
  }

  showTip(i) {
    const s = this.slides[i];
    if (!s) return;
    const n = this.slides.length;
    this.tip.textContent = `${i + 1}. ${KIND_MARK[s.kind] || ""}${s.label}`;
    this.tip.style.left = `calc(8px + (100% - 16px) * ${n > 1 ? i / (n - 1) : 0.5})`;
  }

  /* ---------------------------------------------------------- the clock */

  layers() {
    return this.mode === "wipe" ? [this.A, this.B] : [this.B];
  }

  timed() {
    return this.layers().filter((l) => TIMED.has(l.kind));
  }

  length() {
    return Math.max(0, ...this.timed().map((l) => l.dur));
  }

  /* the layer you hear: the one shown, the larger side of a wipe, the half under the pointer */
  audible() {
    if (this.mode !== "wipe") return this.B;
    if (this.stacked()) return this.top ? this.A : this.B;
    return this.div > 0.5 ? this.A : this.B;
  }

  /* the layer whose player drives the clock while playing: the one you hear (its sound must never be
     stretched or seeked), else the longest clip still playing; null while nothing is playing yet */
  clock() {
    const running = (l) => l?.media && this.layers().includes(l) && !l.media.paused && l.media.readyState >= 2 &&
      l.media.currentTime < l.dur - 0.05;
    const loud = this.audible().twin || this.audible();
    if (!this.muted && running(loud)) return loud;
    return this.timed().filter(running).reduce((a, l) => (!a || l.dur > a.dur ? l : a), null);
  }

  toggle() {
    this.playing ? this.pause() : this.play();
  }

  play() {
    if (!this.timed().length) return;
    if (this.time >= this.length() - 0.05) this.time = 0;
    this.playing = true;
    this.last = performance.now();
    this.sync(true);
    clearInterval(this.timer);
    this.timer = setInterval(() => this.tick(), 40);
    // Older browsers lack decoder callbacks. Never run both drawing loops.
    if (!this.B.video.requestVideoFrameCallback) {
      const frame = () => {
        if (!this.playing) return;
        this.A.paint();
        this.B.paint();
        this.raf = requestAnimationFrame(frame);
      };
      cancelAnimationFrame(this.raf);
      this.raf = requestAnimationFrame(frame);
    }
    this.transport();
  }

  pause() {
    this.playing = false;
    clearInterval(this.timer);
    cancelAnimationFrame(this.raf);
    this.A.stop();
    this.B.stop();
    this.sync(true);  // each player stops wherever its decoder was: put both on the clock's frame
    this.transport();
  }

  seek(s) {
    this.time = Math.max(0, s);
    this.sync(true);
    this.transport();
  }

  tick() {
    if (!this.playing) return;
    const now = performance.now();
    const L = this.length();
    // follow the clock player while it plays; count real time while it loads or has ended
    const lead = this.clock();
    if (lead) this.time = lead.media.currentTime;
    else this.time += (now - this.last) / 1000;
    this.last = now;
    if (!L) {
      this.pause();
      return;
    }
    if (this.time >= L) {
      if (this.loop) {
        this.time = 0;
        this.sync(true);
      } else {
        this.time = L;
        this.pause();
        return;
      }
    }
    this.sync(false);
    this.transport();
  }

  /* put every visible video / audio at the clock's time, playing or held */
  sync(force, loaded = null) {
    const loud = this.audible().twin || this.audible();
    const master = this.playing && !force && !loaded ? this.clock() : null;
    const rate = (m, r) => { if (m.playbackRate !== r) m.playbackRate = r; };
    for (const layer of this.layers()) {
      const m = layer.media;
      if (!m || (loaded && loaded !== layer)) continue;
      const dur = layer.dur;
      const at = layer.at(this.time);
      const drift = m.currentTime - at;
      if (layer === master) {
        rate(m, 1);
        layer.nudge = 0;
      } else if (m.readyState >= 1 && Math.abs(drift) > (force || loaded ? 0.0001 : this.playing ? 0.25 : 0.02)) {
        // held: on the clock's frame; playing: only when far off, since a seek stutters
        try { m.currentTime = at; } catch {}
        rate(m, 1);
        layer.nudge = 0;
      } else if (this.playing) {
        // a follower takes up a small drift by running a little faster or slower; hysteresis keeps the
        // rate from flipping every tick (each change re-times the player)
        if (Math.abs(drift) > 0.02) layer.nudge = Math.sign(drift);  // half a frame at 24 fps
        else if (Math.abs(drift) < 0.008) layer.nudge = 0;
        rate(m, 1 - 0.05 * (layer.nudge || 0));
      }
      const muted = this.muted || layer !== loud;
      if (m.muted !== muted) m.muted = muted;
      const run = this.playing && (!dur || this.time < dur - 0.001);
      if (run && m.paused) m.play().catch(() => {});
      else if (!run && !m.paused) m.pause();
    }
    if (force || loaded) this.watch();
  }

  // A player can stick (seen with hardware decode in Edge: it never loads, or stays on an old frame and
  // ignores seeks until its clip is picked again). Reload one that hasn't reached the clock, and look again.
  watch() {
    clearTimeout(this.dog);
    if (this.playing || !this.timed().length) return;
    this.dog = setTimeout(() => {
      if (this.playing) return;
      let again = false;
      for (const layer of this.layers()) {
        const m = layer.media;
        if (!m || !m.getAttribute("src")) continue;
        const at = layer.at(this.time);
        if (m.readyState >= 2 && !m.seeking && Math.abs(m.currentTime - at) < 0.05) layer.tries = 0;
        else if ((layer.tries = (layer.tries || 0) + 1) <= 3) {
          m.load();  // its loadedmetadata seeks it again
          again = true;
        }
      }
      if (again) this.watch();
    }, 1500);
  }

  transport() {
    const timed = this.timed().length > 0;
    this.tp.style.display = timed ? "" : "none";
    if (!timed) return;
    const L = this.length();
    // Swap an icon only when it changes. This runs on every clock tick while playing, and replacing the
    // button's contents between pointerdown and pointerup drops the click — pause would then miss.
    const icon = (btn, html) => {
      if (btn.dataset.icon !== html) {
        btn.dataset.icon = html;
        btn.innerHTML = html;
      }
    };
    icon(this.playBtn, this.playing ? ICONS.pause : ICONS.play);
    this.playBtn.title = t(this.playing ? "pauseTip" : "playTip");
    this.loopBtn.classList.toggle("on", this.loop);
    this.loopBtn.title = t("loopTip");
    icon(this.muteBtn, this.muted ? ICONS.muted : ICONS.sound);
    this.muteBtn.title = t("muteTip");
    this.timeEl.textContent = `${fmtTime(Math.min(this.time, L))} / ${fmtTime(L)}`;
    const f = L ? Math.min(1, this.time / L) : 0;
    this.trail.querySelector(".arb-tp-fill").style.width = `${f * 100}%`;
    this.trail.querySelector(".arb-tp-knob").style.left = `${f * 100}%`;
    this.drawWaves();
  }

  drawWaves() {
    for (const layer of this.layers()) {
      if (layer.kind !== "audio" || !layer.box) continue;
      const c = layer.wave;
      const { w, h } = layer.box;
      const dpr = window.devicePixelRatio || 1;
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
        c.width = Math.round(w * dpr);
        c.height = Math.round(h * dpr);
      }
      const dur = layer.dur || 1;
      const played = Math.min(1, this.time / dur) * w;
      let wave = layer.waveform;
      if (!wave || wave.slide !== layer.slide || wave.w !== w || wave.h !== h || wave.dpr !== dpr) {
        const path = new Path2D();
        const peaks = layer.slide.peaks?.length ? layer.slide.peaks : [0];
        const bw = w / peaks.length;
        for (let i = 0; i < peaks.length; i++) {
          const a = Math.max(1, peaks[i] * (h / 2 - 6));
          path.rect(i * bw, h / 2 - a, Math.max(1, bw - (bw > 3 ? 1 : 0)), a * 2);
        }
        layer.waveform = wave = { slide: layer.slide, w, h, dpr, path };
      }
      const css = getComputedStyle(this.root);
      const rest = css.getPropertyValue("--arb-sub").trim() || "#8b8b95";
      const accent = css.getPropertyValue("--arb-accent").trim() || "#5fbf9a";
      const fg = css.getPropertyValue("--arb-fg").trim() || "#fff";
      if (wave.played === played && wave.rest === rest && wave.accent === accent && wave.fg === fg) continue;
      Object.assign(wave, { played, rest, accent, fg });
      const g = c.getContext("2d");
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, w, h);
      g.fillStyle = rest;
      g.fill(wave.path);
      g.save();
      g.beginPath();
      g.rect(0, 0, played, h);
      g.clip();
      g.fillStyle = accent;
      g.fill(wave.path);
      g.restore();
      g.fillStyle = fg;
      g.fillRect(Math.min(w - 1.5, played), 0, 1.5, h);
    }
  }

  /* ---------------------------------------------------------- drawing */

  stacked() {
    return this.mode === "wipe" && (this.A.kind === "audio" || this.B.kind === "audio");
  }

  tags() {
    const loud = this.timed().length ? this.audible() : null;
    const mark = (layer) => (layer === loud && !this.muted ? "♪ " : "");
    if (this.mode === "wipe" && this.A.slide && this.B.slide) {
      this.tagA.textContent = `${mark(this.A)}A · ${this.A.slide.label}`;
      this.tagB.textContent = `${mark(this.B)}B · ${this.B.slide.label}`;
    }
  }

  render() {
    const n = this.slides.length;
    const wipe = this.mode === "wipe";
    for (const b of this.seg.children) b.classList.toggle("on", b.dataset.m === this.mode);
    this.scaleBtn.textContent = t(this.scale === "real" ? "real" : "fit");
    this.seg.children[0].textContent = t("flip");
    this.seg.children[1].textContent = t("wipe");
    this.chipA.title = t("chooseA");
    this.scaleBtn.title = t("scaleTip");
    this.openBtn.title = t("openTip");
    this.empty.textContent = t("sliderEmpty");
    this.empty.style.display = n ? "none" : "";
    this.chipA.style.display = wipe && n ? "" : "none";
    const grouped = this.groups().length > 1;
    this.chipG.style.display = grouped ? "" : "none";
    if (grouped) {
      this.chipG.title = t("chooseGroup");
      this.chipG.innerHTML = `<span></span>`;
      this.chipG.firstChild.textContent = `${this.group || t("allGroups")} ▾`;
    }
    this.scrub.style.visibility = n > 1 ? "" : "hidden";

    const cur = this.slides[this.index];
    if (!cur) {
      this.info.textContent = "";
      this.A.show(null);
      this.B.show(null);
      this.divEl.style.display = this.tagA.style.display = this.tagB.style.display = "none";
      this.transport();
      return;
    }
    this.info.textContent = `${this.index + 1} / ${n} · ${cur.label} · ${this.describe(cur)}`;
    this.info.title = this.info.textContent;

    const A = this.slides[this.a];
    this.B.show(cur);
    // Identical clips share both the decoder and the full-width canvas.
    const same = wipe && A.kind === "video" && cur.kind === "video" && viewURL(A) === viewURL(cur);
    this.A.show(wipe ? A : null, same ? this.B : null);
    this.preload();
    if (wipe) {
      this.chipA.innerHTML = `<b>A</b><span></span>`;
      this.chipA.lastChild.textContent = `${KIND_MARK[A.kind] || ""}${A.label}`;
    }
    const stacked = this.stacked();
    this.stage.classList.toggle("wipe", wipe && !stacked);
    this.divEl.classList.toggle("h", stacked);
    this.divEl.style.display = this.tagA.style.display = this.tagB.style.display = wipe ? "" : "none";
    this.tags();

    // scrubber
    const pos = (i) => (n > 1 ? (i / (n - 1)) * 100 : 50);
    const count = n <= 48 ? n : 0;
    if (this.ticks.length !== count) {
      for (const tick of this.ticks) tick.remove();
      this.ticks = Array.from({ length: count }, (_, i) => {
        const tk = el("div", "arb-scrub-tick");
        tk.style.left = `${pos(i)}%`;
        this.rail.appendChild(tk);
        return tk;
      });
    }
    this.ticks.forEach((tk, i) => {
      tk.classList.toggle("done", i <= this.index);
      tk.classList.toggle("pin", wipe && i === this.a);
    });
    this.fill.style.width = `${pos(this.index)}%`;
    this.knob.style.left = `calc(8px + (100% - 16px) * ${pos(this.index) / 100})`;
    this.showTip(this.index);
    this.layout();
    if (this.playing && !this.timed().length) this.pause();
    else {
      this.sync(false);
      this.watch();
      this.transport();
    }
  }

  /* place the slide(s) inside the stage */
  layout() {
    if (!this.slides.length) return;
    const W = this.stage.clientWidth;
    const H = this.stage.clientHeight;
    if (!W || !H) return;
    const wipe = this.mode === "wipe";
    // "real": one shared scale so relative sizes survive; "fit": per picture
    const pics = this.slides.filter((s) => s.kind !== "audio" && s.w && s.h);
    const uw = Math.max(1, ...pics.map((s) => s.w));
    const uh = Math.max(1, ...pics.map((s) => s.h));

    const box = (layer, x0, y0, w0, h0) => {
      const s = layer.slide;
      if (s.kind === "audio") return { x: x0 + 8, y: y0 + 8, w: Math.max(1, w0 - 16), h: Math.max(1, h0 - 16) };
      const sw = s.w || layer.video.videoWidth || layer.img.naturalWidth || w0;
      const sh = s.h || layer.video.videoHeight || layer.img.naturalHeight || h0;
      const k = this.scale === "real" ? Math.min(w0 / uw, h0 / uh) : Math.min(w0 / sw, h0 / sh);
      const w = sw * k, h = sh * k;
      return { x: x0 + (w0 - w) / 2, y: y0 + (h0 - h) / 2, w, h };
    };

    if (!wipe) {
      this.B.place(box(this.B, 0, 0, W, H));
      this.drawWaves();
      return;
    }
    if (this.stacked()) {
      this.A.place(box(this.A, 0, 0, W, H / 2));
      this.B.place(box(this.B, 0, H / 2, W, H / 2));
      this.tagA.style.left = this.tagB.style.left = "6px";
      this.tagA.style.right = this.tagB.style.right = "";
      this.tagA.style.top = "6px";
      this.tagB.style.top = `${H / 2 + 6}px`;
      this.tagA.style.opacity = this.tagB.style.opacity = 1;
      this.divEl.style.left = "";
      this.drawWaves();
      return;
    }
    const ba = box(this.A, 0, 0, W, H);
    const bb = box(this.B, 0, 0, W, H);
    this.A.place(ba);
    this.B.place(bb);
    this.stageWidth = W;
    this.tagA.style.left = "6px";
    this.tagA.style.right = "";
    this.tagB.style.right = "6px";
    this.tagB.style.left = "";
    this.tagA.style.top = this.tagB.style.top = "6px";
    this.clip();
  }

  clip() {
    const ba = this.A.box, bb = this.B.box;
    if (!ba || !bb) return;
    const dx = this.div * this.stageWidth;
    if (!this.A.twin) {
      const cut = Math.min(ba.w, Math.max(0, ba.x + ba.w - dx));
      this.A.elm.style.clipPath = `inset(0 ${cut}px 0 0)`;
      const cutB = Math.min(bb.w, Math.max(0, dx - bb.x));
      this.B.elm.style.clipPath = `inset(0 0 0 ${cutB}px)`;
    }
    this.divEl.style.left = `${dx}px`;
    this.tagA.style.opacity = this.div > 0.15 ? 1 : 0;
    this.tagB.style.opacity = this.div < 0.85 ? 1 : 0;
  }
}

function placeLabelsBeforePreview(node) {
  // The group socket exists on frontends that put growing image inputs in the widget grid.
  if (!node.inputs.some(input => input.name === "images" && input.type === "COMFY_AUTOGROW_V3")) return;
  const labels = node.inputs.find(input => input.name === "labels");
  if (!labels) return;

  // A converted widget is drawn as a socket row. Its slot index gives the image rows
  // a place before labels and the DOM preview, without moving any connected slots.
  node.addCustomWidget({
    name: labels.name, label: labels.localized_name, type: "converted-widget",
    serialize: false, options: { serialize: false },
  });
  const settings = app.ui.settings;
  const sync = () => {
    const slot = node.inputs.find(input => input.name === "labels");
    if (!slot) return;
    if (settings.getSettingValue("Comfy.VueNodes.Enabled")) slot.widget = { name: slot.name };
    else delete slot.widget;
  };
  sync();
  settings.addEventListener("Comfy.VueNodes.Enabled.change", sync);
  chain(node, "onRemoved", () => settings.removeEventListener("Comfy.VueNodes.Enabled.change", sync));
  chain(node, "onSerialize", data => {
    // Other renderers reopen labels as the ordinary socket defined by the backend.
    const saved = data.inputs?.find(input => input.name === "labels");
    if (saved) delete saved.widget;
  });
}

app.registerExtension({
  name: "Arbor.ImageSlider",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE) return;
    injectStyle();

    chain(nodeType.prototype, "onNodeCreated", function () {
      this.properties ||= {};
      const view = new SliderView(this);
      const off = onLocaleChange(() => view.render());
      chain(this, "onRemoved", () => { off(); view.destroy(); });
      this.__arborSlider = view;
      placeLabelsBeforePreview(this);
      this.addDOMWidget("arbor_slider", "arbor-slider", view.root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 240,
      });
      const [w, h] = this.size || [0, 0];
      this.setSize?.([Math.max(w, 380), Math.max(h, 440)]);
    });

    chain(nodeType.prototype, "onConfigure", function () {
      const view = this.__arborSlider;
      if (!view) return;
      view.readProps();
      if (view.all.length) view.showGroup(view.group);
      else view.render();
    });

    chain(nodeType.prototype, "onExecuted", function (output) {
      const data = output?.arbor_slider?.[0];
      if (data) this.__arborSlider?.setSlides(data.slides);
    });
  },
});
