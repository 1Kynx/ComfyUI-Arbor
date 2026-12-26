"""Docs for the Sampling nodes (see node_info.py for the format)."""

from node_info import node

node("Arbor_H3StreamDecode", en=dict(
    desc="Decode a merged MiniMax H3 latent in short blocks and write the video as frames become available.",
    inputs={"samples": ("Latent", "One H3 video or AV latent. Merge the sampler’s latent list before decoding."),
            "vae": ("Video VAE", "The matching MiniMax H3 video VAE for the final resolution."),
            "audio": ("Audio", "Optional full-length mono or stereo audio. For AV latents, supply the decoded audio separately."),
            "decode_frames": ("Frames per decode", "Limit the latent input per block, measured in video frames. Default 39. Try 22 for lower memory use. Independent of the sampling context."),
            "fps": ("Frame rate", "Playback frames per second. Keep 24 for the original H3 timing. Changing this changes the duration without interpolating frames or stretching audio."),
            "bit_depth": ("Bit depth", "Auto selects 8-bit for sRGB or 10-bit for HDR. The encoder may fall back to a supported depth."),
            "color_space": ("Color space", "Choose the color space of the decoded frames. Leave sRGB for standard H3 output. HDR and HDR PQ require corresponding HDR input."),
            "chroma_subsampling": ("Chroma subsampling", "444 keeps full color detail, 422 halves horizontal color resolution and 420 halves both axes. Both auto and none use the codec default."),
            "codec": ("Codec", "Auto writes H.264 MP4. AV1 also uses MP4. For ProRes, select MOV and ProRes in Save Video."),
            "crf": ("CRF", "Lower values retain more detail and usually produce larger files. Default 18. H.264 accepts 0–51 and AV1 accepts 0–63. ProRes ignores CRF.")},
    outputs=[("Video", "Temporary video file. Connect directly to Save Video and save before clearing temporary files.")],
    doc="""## Long clips
1. Connect the second sampler’s latent list to **Split and Merge for MiniMax H3**. Match the length and overlap used for splitting.
2. Connect its merged latent and the video VAE here. A single unsplit H3 latent can also go straight in.
3. Connect **Video** to **Save Video**. Set both format and codec to auto for H.264 and AV1. For ProRes, select MOV and ProRes. These settings let the saver reuse the encoded stream.

## Timing and quality
Keep **24 fps** for H3 audio sync. Higher frame rates play the same frames faster. Under **Advanced**, the default output is H.264 MP4 at CRF 18 with 8-bit sRGB and 4:2:0 chroma. ProRes and 4:4:4 or 4:2:2 chroma require ComfyUI 0.44 or later.

The native H3 MT decoder blends five overlapping frames with the original VAE weights before clipping pixel values. Sol and other decoders may show motion changes at block boundaries. Converting the output back to a full image batch can exhaust memory again.
"""), zh=dict(
    name="MiniMax H3 流式解码",
    desc="将合并后的 H3 潜空间分小段解码，边解码边写入视频，避免同时保留整条高清图像序列。",
    inputs={"samples": ("潜空间", "接入单条 H3 视频或 AV 潜空间。采样器输出的分段列表需要先合并。"),
            "vae": ("视频 VAE", "接入与最终画面匹配的 MiniMax H3 视频 VAE。"),
            "audio": ("音频", "可选的整段单声道或立体声音频。AV 潜空间里的音频需单独解码后接入。"),
            "decode_frames": ("每次解码帧数", "按视频帧数限制每次送入的潜空间长度，默认 39。内存紧张时可试 22。此设置与采样时的上下文长度相互独立。"),
            "fps": ("帧率", "默认 24 帧/秒，保持 H3 的原始播放速度。修改帧率会改变时长，不会插帧或同步调整音频速度。"),
            "bit_depth": ("位深", "auto 在 sRGB 下选 8 位，在 HDR 下选 10 位。实际位深取决于编码器支持。"),
            "color_space": ("色彩空间", "按解码画面的实际色彩空间选择。普通 H3 输出保持 sRGB。仅在输入符合相应 HDR 标准时选择 HDR 或 HDR PQ。"),
            "chroma_subsampling": ("色度子采样", "444 保留完整色彩分辨率，422 将色彩的水平分辨率减半，420 将横纵分辨率都减半。auto 和 none 均使用编码器默认值。"),
            "codec": ("编码器", "auto 输出 H.264 MP4。AV1 也使用 MP4。选择 ProRes 时，请在「保存视频」中选择 MOV 和 ProRes。"),
            "crf": ("CRF", "默认 18。数值越低，保留的细节越多，文件通常越大。H.264 支持 0–51，AV1 支持 0–63。ProRes 忽略此项。")},
    outputs=[("视频", "输出临时视频文件。直接连接「保存视频」，清理临时文件前请先保存成片。")],
    doc="""## 长视频二采
1. 将二采输出的潜空间列表接到「MiniMax H3 分段与合并」，上下文长度和重叠与拆分端一致。
2. 将合并后的潜空间与视频 VAE 接入本节点。单条未分段的 H3 潜空间也可以直接接入。
3. 将「视频」直接接到「保存视频」。H.264 和 AV1 的格式与编码器均选 auto。使用 ProRes 时，格式选 MOV，编码器选 ProRes。这样保存节点就可以复用已编码的视频流。

## 帧率与画质
搭配 H3 原音频时建议保持 **24 帧/秒**。提高帧率会加快播放速度。「高级」设置默认输出 H.264 MP4，采用 CRF 18、8 位 sRGB 和 4:2:0 色度子采样。ProRes、4:4:4 和 4:2:2 需要 ComfyUI 0.44 或更高版本。

原生 H3 MT 解码时，先按原生 VAE 的权重融合 5 帧重叠画面，再将像素值限制到输出范围。使用 Sol 或其他解码器时，接缝附近的运动可能变化。下游如果再次提取整段图像，仍有可能耗尽内存。
"""))

node("Arbor_H3TiledRefine", en=dict(
    desc="Sample the MiniMax H3 starting latent in overlapping spatial tiles to reduce memory use. Each tile keeps the whole time window and all reference pictures. Guides, denoise masks and matching reference videos are cropped to the tile. Predictions are blended at each step.",
    inputs={"model": "A MiniMax H3 model, after its LoRAs and attention patches (Chunk FeedForward, Block Sparse Attention).",
            "tiles_x": "Tiles across. Set both axes to 0 for automatic sizing. Sparse attention can use fewer tiles with reference pictures or one synchronized video. Set both to 1 to disable splitting.",
            "tiles_y": "Tiles down. 0 = auto.",
            "overlap": "Shared pixels between adjacent tiles. Start at 128. A smaller overlap saves work but gives moving subjects less shared context. A value of 0 can expose seams.",
            "guide_mask": "Where the guide counts, at any size, one mask per frame or one for all. The guide is a second copy of the video's tokens; only those inside the mask (grown by a token) go in. The masked area follows the guide; the rest keeps only what the start latent holds, so at high start noise it is redrawn (new faces, new detail) and at low noise it stays close. Fewer tokens run faster: with a third of the frame masked a step takes about half as long. For more margin than the one guide token (32 px) always kept around it, grow the mask first with Grow Mask. Not connected: the whole guide."},
    outputs=["The model, patched to sample in tiles. Connect it to the guider (BasicGuider)."],
    doc="""## What it is for
Refine an existing video or an upscaled first pass at low denoise. The starting latent supplies the composition and motion.

## Second pass with reference pictures only
- Connect the **first pass AV latent → MiniMax H3 Latent Upscale With Model → second sampler's `latent_image`**. Keep the video and audio streams together. Resizing clears the noise mask, so apply any audio protection after upscaling.
- Connect the pictures and video VAE to **MiniMax H3 Reference to Video**. Send `positive` to BasicGuider. Leave the node's empty latent output disconnected. Use `<Picture 1>` in the prompt. Without the VAE the pictures reach only the text encoder.
- Connect the **Tiled Refine** model output to the same BasicGuider. Each tile sees all pictures and its part of the noisy starting video. A reference video is optional.

With standard H3 noise injection, the starting latent has weight `1 − σ` in unmasked video regions. A first σ of 1 removes it entirely. For a close refinement try a descending schedule starting around 0.5–0.7. This weight describes the initial mixture only.

## How it works
Each tile covers the current time window. Arbor places video, guide and reference patches in the original frame's coordinates. The same point has the same position in both tiles. Audio covers the whole window and its predictions are averaged. Set the audio noise mask to 0 to keep the original soundtrack.

H3 works in 2 × 2 latent patches. Arbor includes the final partial patch and blends predictions with complementary cosine weights across the actual overlap. If a tile returns NaN or infinity, valid neighbours supply the affected cells. Where none remain, Arbor keeps the input to that step and logs a warning.

## Using context windows
Connect **MiniMax H3 Context Windows → Tiled Refine for MiniMax H3 → BasicGuider**. Either order of the two model patches works. ComfyUI first selects a time window, then Arbor tiles its frames. Supply the guide mask for the full clip, including when using sequential steps. Windows overlap in frames and tiles overlap in pixels. Each window runs once per tile at a joint sampling step.

## Choosing an overlap
Start with 2 × 2 tiles and 128 px of overlap for a 2K refinement. A wider overlap gives adjacent tiles more context and costs more time.

For a close-up, take the same short interval from the reference video and starting latent. Hold the seed, prompt and schedule fixed. Compare 2 × 2 against 1 × 1 without a guide mask, using 39 frames or 22 if memory is tight. If only the tiled result distorts the eyes or mouth, try a grid that keeps the face in one tile. For a centred portrait, one tile across and two down removes the vertical seam. Check where the horizontal seam falls. If the face still spans two tiles, compare 160 or 192 px of overlap.

## Auto tiles
With both axes set to 0, Arbor can use fewer, larger tiles for pictures alone or one synchronized reference video. This requires dynamic VRAM on a CUDA card with at least 15 GiB of VRAM, native Model Sparse Attention and a prebuilt H3 layout without guide frames or a guide mask. The estimate includes every picture, the entire prompt and the current window's video and audio. Short clips may fit in one pass. Check `tiles` and `full reference images per tile` in the console. If larger tiles run out of memory, Arbor retries with the standard grid.

The standard grid at 128 px overlap is shown below.

| Video | Auto grid |
|---|---|
| 768 × 1344 and smaller | 1 tile (off) |
| 1088 × 1920 | 2 |
| 1440 × 2560 | 2 × 2 |
| 2048 × 2048 | 2 × 3 |
| 2160 × 3840 | 5 × 2 |

## Tips
- Keep ComfyUI's default **dynamic VRAM**. With `--disable-dynamic-vram` or `--lowvram` the weights are streamed from RAM for every model call, so each tile streams them again: tiling still saves memory but runs slower.
- For text-to-video from noise, tiles can drift apart in content — use it for refinement, not generation.
- Pair it with **Add Guide Frames for MiniMax H3** to anchor the original's frames; the guides are cropped to every tile.

## Reference pictures and videos
If you also use a reference video of the same duration and within 3% of the target aspect ratio, each tile uses the matching crop and the corresponding visual tokens in the prompt. The text keeps its original positions even across context windows. Other references go to each tile in full.

If lettering appears inside a tile, check the same frame in the source. When only a video is connected, try a short refinement prompt referring to `<Video 1>` and leave out references to disconnected images. Keep the first pass unchanged. With **Model Sparse Attention**, statistics are kept separately for each tile and time window. Bypass sparse attention in a separate short run to isolate its effect.
"""), zh=dict(
    name="MiniMax H3 分块精修",
    desc="将 MiniMax H3 的起始潜空间按画面分块采样，每步融合重叠区域，降低显存占用。每块保留当前窗口的全部帧和完整参考图。引导帧、去噪蒙版和同画面的参考视频按块同步裁剪。",
    inputs={"model": ("模型", "MiniMax H3 模型，接在 LoRA 和注意力补丁（Chunk FeedForward、Block Sparse Attention）之后。"),
            "tiles_x": ("横向块数", "横向分几块。横纵均设为 0 时自动选择。启用稀疏注意力后，纯参考图或单路同步参考视频可自动减少分块。横纵均设为 1 时关闭空间分块。"),
            "tiles_y": ("纵向块数", "纵向分几块。0 = 自动。"),
            "overlap": ("重叠", "相邻块共享的像素数。建议先用 128。调小可减少计算，但运动主体跨块时可用的共同画面也会减少。设为 0 可能出现接缝。"),
            "guide_mask": ("引导蒙版", "引导在哪里起作用，尺寸不限，每帧一张或全部共用一张。引导是视频 token 的第二份拷贝，只有蒙版内（外扩一个 token）的那部分送进模型。蒙版内跟随引导；蒙版外只保留起始 latent 里的内容：起始噪声高时会重画（新的脸、新的细节），噪声低时变化不大。token 少了就更快：蒙版占画面三分之一时每步约省一半。蒙版周围固定多留一个引导 token（32 px）；要留更多就先接 Grow Mask 扩大蒙版。不接时用完整引导。")},
    outputs=[("模型", "按块采样的模型，接到引导器（BasicGuider）。")],
    doc="""## 用途
对已有视频或放大后的一采结果做低去噪精修。起始潜空间为二采提供原片的构图和动作。

## 二采只接参考图
- 将**一采 AV 潜空间 → MiniMax H3 Latent Upscale With Model → 二采采样器的 `latent_image`** 连起来。保留视频和音频两路。放大改变尺寸时会移除噪声蒙版，如需保留原声，请在放大后设置音频蒙版。
- **MiniMax H3 参考转视频**接参考图和视频 VAE，用 `<Picture 1>` 指代第一张图。将 `positive` 接到 BasicGuider，留空该节点的空潜空间输出。未接视频 VAE 时，参考图仅进入文本编码器。
- 将**分块精修**的模型输出接到同一个 BasicGuider。每块能看到全部参考图，以及加噪后的一采画面中对应的区域。可以不接参考视频。

H3 默认加噪时，未遮罩视频区域的起始潜空间权重为 `1 − σ`。首个 σ 为 1 时，一采画面信息会被噪声完全覆盖。想保留原片可先试从 0.5–0.7 开始的递减序列。这个权重仅描述初始混合比例。

## 原理
每块处理当前时间窗口内的全部帧。视频、引导帧和同步参考视频都沿用整张画面的坐标，同一个细节在相邻两块中的位置保持一致。各块共享音频并对预测取平均。要保留原声，可把音频噪声蒙版设为 0。

H3 每个补丁覆盖 2 × 2 个潜空间单元。节点会保留边缘不完整的补丁，并按实际重叠宽度用互补的余弦曲线融合每一步预测。某块出现 NaN 或无穷值时，优先使用相邻块的有效预测。没有有效预测的位置保留该步输入，控制台会给出警告。

## 搭配上下文窗口
推荐接法为 **MiniMax H3 上下文窗口 → MiniMax H3 分块精修 → BasicGuider**。前两个模型节点互换顺序也可以。ComfyUI 先选时间窗口，Arbor 再把窗口中的画面分块。「引导蒙版」接整段视频的蒙版即可，开启顺序步数时也一样。窗口重叠按帧计算，空间块重叠按像素计算。联合采样时，每个窗口的每个空间块都要单独计算一次。

## 如何选择重叠宽度
2K 二采可先用 2 × 2 分块、重叠 128 像素。重叠越宽，相邻块看到的共同画面越多，耗时也会增加。

近景人脸变形时，从参考视频和起始潜空间取同一段 39 帧，显存紧张时可用 22 帧。固定种子、提示词和采样调度，不接引导蒙版，对比 2 × 2 和 1 × 1。若只有分块时五官错位，优先让整张脸落在同一块内。竖屏居中特写可试横向 1 块、纵向 2 块，避开左右分块穿过鼻梁的接缝，同时检查上下接缝的位置。若仍跨块，再对比重叠 160 或 192 像素。

## 自动分块
横纵均设为 0 时，纯参考图或单路同步参考视频都可以自动减少分块。节点会计入所有完整参考图、提示词和当前窗口的视频及音频，短片可能整帧采样。控制台的 `tiles` 表示实际块数，`full reference images per tile` 表示每块接收的完整参考图潜空间数量。此优化适用于至少 15 GiB 显存的 CUDA 显卡，需要开启动态显存、使用原生 Model Sparse Attention，并有 H3 预建布局。接入引导帧或引导蒙版时使用常规网格。若较大的分块显存不足，节点会自动退回常规网格重试。

下表为重叠 128 像素时的常规网格。

| 视频 | 自动网格 |
|---|---|
| 768 × 1344 及以下 | 1 块（关闭） |
| 1088 × 1920 | 2 |
| 1440 × 2560 | 2 × 2 |
| 2048 × 2048 | 2 × 3 |
| 2160 × 3840 | 5 × 2 |

## 提示
- 保持 ComfyUI 默认的 **动态显存**。用 `--disable-dynamic-vram` 或 `--lowvram` 时，权重每次模型调用都从内存读取，每个块都要再读一遍：仍然省显存，但更慢。
- 从噪声开始的文生视频，各块内容可能对不上——用于精修，不用于生成。
- 配合 **MiniMax H3 逐帧引导** 锚定原片的帧；引导会裁到每一块。

## 参考图和参考视频
如果还接入了参考视频，且它与目标时长一致、宽高比相差小于 3%，各块会使用对应的参考裁片和提示词中的画面 token。文字保留原来的位置，搭配上下文窗口时也一样。其他参考图和参考视频会完整送进每一块。

若块内出现白色文字，先对照一采的同一帧。二采只接视频时，可保留一采设置，单独把二采提示词缩短为针对 `<Video 1>` 的精修指令，去掉未接入的图片引用。配合 **Model Sparse Attention** 时，各块和各时间窗口分别保留注意力统计值。另做一次短片对照，单独旁路稀疏注意力，检查它对画面的影响。
"""))

node("Arbor_H3AddGuideFrames", en=dict(
    desc="Anchor the listed frames of a video, each as its own single-frame guide, at the same frames of the MiniMax H3 target — the core 'Add Guide for MiniMax H3' once per frame, in one node.",
    inputs={"positive": "The positive conditioning (from MiniMax H3 Image to Video or Reference to Video).",
            "vae": "The H3 video VAE.",
            "latent": "The H3 AV latent you sample — for a refine, the encoded original.",
            "images": "The original video's frames (an image batch at the output size), or the video itself.",
            "frames": "Which frames to anchor, Batch Pick syntax: 0, 5, -1 (from the end), 3-5 (inclusive), 17::17 (every 17th from 17). Repeats are dropped."},
    outputs=["The conditioning with one guide per frame.", "How many frames were anchored."],
    doc="""## Why single frames
A guide is extra tokens in H3's attention: a whole-clip guide is every latent frame again (+100%), a single frame is one latent frame (124-frame video: +2.7% each). Nine evenly spaced frames — the default `0, 17::17, -1` (0, 17 … 119 and the last) — add about 24% and hold identity, costume and detail close to the original.

## Examples (124 frames)
| frames | anchored |
|---|---|
| `0, 17::17, -1` | 0, 17, 34 … 119, 123 (9) |
| `0, 34::34, -1` | 0, 34, 68, 102, 123 (5) |
| `0::8` | every 8th frame (16) |

## Tips
- Every frame is anchored at its own index, so connect frames at the output size and with the same frame count as the latent.
- Same result as chaining one core **Add Guide for MiniMax H3** per frame; guides already on the conditioning are kept.
- With **Tiled Refine for MiniMax H3**, each tile gets its part of every guide.
"""), zh=dict(
    name="MiniMax H3 逐帧引导",
    desc="把视频中列出的帧逐帧作为单帧引导，锚定到 MiniMax H3 目标视频的同一帧——相当于每帧一个核心「Add Guide for MiniMax H3」，合成一个节点。",
    inputs={"positive": ("正向条件", "正向条件（来自 MiniMax H3 Image to Video 或 Reference to Video）。"),
            "vae": ("VAE", "H3 视频 VAE。"),
            "latent": ("Latent", "要采样的 H3 AV latent——精修时就是原片编码。"),
            "images": ("图像", "原视频的帧（输出尺寸的图像批次），或直接接视频。"),
            "frames": ("帧", "要锚定哪些帧，语法同批次挑选：0, 5, -1（倒数）, 3-5（闭区间）, 17::17（从 17 起每 17 帧）。重复的会去掉。")},
    outputs=[("正向条件", "每帧一个引导的条件。"), ("数量", "锚定的帧数。")],
    doc="""## 为什么用单帧
引导是 H3 注意力里额外的 token：整段引导等于再加一遍所有潜帧（+100%），单帧只加一个潜帧（124 帧视频每个 +2.7%）。默认 `0, 17::17, -1`（0、17……119 和最后一帧）共 9 帧，约 +24%，就能把人物、服装和细节稳在原片上。

## 示例（124 帧）
| 帧 | 锚定 |
|---|---|
| `0, 17::17, -1` | 0, 17, 34 … 119, 123（9 帧） |
| `0, 34::34, -1` | 0, 34, 68, 102, 123（5 帧） |
| `0::8` | 每 8 帧一个（16 帧） |

## 提示
- 每帧锚定在自己的序号上，所以接入的帧要与 latent 尺寸相同、帧数一致。
- 与逐帧串联核心 **Add Guide for MiniMax H3** 结果相同；条件里已有的引导会保留。
- 配合 **MiniMax H3 分块精修** 时，每一块都得到每个引导对应的部分。
"""))

node("Arbor_H3RegionRedraw", en=dict(
    desc="Repair masked details in a finished video, including faces, hands and objects. You can also replace a masked subject using a reference picture.",
    inputs={"model": "The H3 model, after its LoRAs. Connect it before Tiled Refine: a crop needs no tiling.",
            "vae": "The H3 video VAE.",
            "clip": "The H3 text encoder.",
            "images": "The finished video's frames.",
            "audio": ("audio", "Optional soundtrack starting at frame 0, or a MiniMax H3 audio or AV latent. All regions use the same timeline at 24 fps. Leave disconnected for silent sampling."),
            "audio_vae": ("audio VAE", "Connect the MiniMax H3 audio VAE for raw AUDIO. A pre-encoded H3 latent needs no audio VAE."),
            "masks": "One mask per frame. To repair several tracked objects separately, connect the native SAM3 Track to Mask output here, enter their IDs (e.g. `5,9`) in its `object_indices`, and set group size to 0. Subject masks take precedence where they overlap.",
            "subject_masks": "One mask per subject. Each is filtered by max_size and redrawn separately using the reference of the same number, or the prompt when no reference is connected. Subject masks take precedence over ordinary masks.",
            "subject_references": "Use `<Picture 1>` for the matching subject. Before H3 encoding, Lanczos enlarges small pictures proportionally until the short edge reaches `refine_size` or the long edge reaches twice that size. Dimensions align to 32 pixels. Larger pictures keep H3’s native sizing. Motion references are unchanged.",
            "sampler": "From KSamplerSelect, as on a custom sampler. Tested with `lcm`.",
            "sigmas": "New nodes use every supplied step. Set the starting sigma and number of steps upstream. For two steps, try `0.7, 0.494118, 0` in Manual Sigmas.",
            "prompt": "Describe the masked detail in H3's prompt format. The default follows the source appearance, motion and style for faces, hands and other subjects. With a subject reference, `<Picture 1>` is that subject's picture. Include `<Video 1>` to use the same subject's source crop as a motion reference.",
            "seed": "Noise seed, fixed at 0 by default. Each crop adds an offset based on its processing order. When several crops share a sampling pass, it uses the first crop's seed.",
            "refine_size": "Short edge of the redraw canvas for one region, rounded to the nearest multiple of 32. The default is 480 pixels. A shared crop can use a larger canvas. The subject keeps its aspect ratio at frame edges.",
            "context": "Preferred crop size relative to the region (1.0–6.0, default 2.5). For a tight crop, set context to 1.0 and grow to 0. The crop can still include background to preserve the canvas aspect ratio, stabilize motion and fit the mask edges.",
            "max_size": "Long-edge limit for the bounding box of an ordinary or subject mask, in source pixels (16–2048, default 480). A track qualifies when its 10th percentile is at or below the limit. The same size filter applies to subjects with a reference picture.",
            "group_size": "At the default 0, H3 samples each crop window independently. A positive value limits the width and height of a shared crop in source pixels. Nearby regions can share a canvas of up to 1536 pixels, and compatible crop windows can share a sampling pass.",
            "min_frames": "Skip sections with this many tracked frames or fewer after size filtering and its transition. Each region is counted separately before crops are grouped or split into sampling windows. Missing detections do not count. The range is 0–362 frames. The default of 5 skips sections of 1–5 frames. Set 0 to disable the length filter.",
            "paste": "`mask` follows the selection on each source frame. With zero mask growth, feathering stays inside the selection and an empty frame gets no repair. `bbox` uses a steady rectangle around the region.",
            "grow": "Expands the outline used for sampling and pasting, even when both feather values are 0. Measured as a fraction of region size in source pixels. New nodes default to 0.15. In mask mode the outline grows by a uniform Euclidean distance.",
            "feather": ("sampling feather", "Width of the transition around the sampling mask, as a fraction of region size. New nodes default to 0 for hard sampling. A higher value softens the transition in the decoded crop."),
            "image_feather": ("paste feather", "Width of the blend back into the original pixels, measured inward from the grown outline as a fraction of region size. Range 0 to 0.5, default 0.05. Set 0 for a hard paste edge. With a fixed seed and cached crops, changing just this value skips sampling and VAE decoding."),
            "temporal_blend": "Maximum number of tracked frames above max_size to use for a transition at a size crossing. The default is 8. Set to 0 to stop the repair at the size limit. Applies to ordinary and subject masks."},
    outputs=["The video with the regions redrawn and pasted back at the source resolution.",
             "One source clip per crop at the sampling size, in report order. Cached in CPU memory on the first run.",
             "The matching crops straight from the H3 VAE decoder, with the sampled edge, before alignment and compositing. Connect after a run to read the cached frames.",
             "One line per region with its number, frames, position, size and repair status, followed by the crops in playback order."],
    doc="""## What it is for
A face a few dozen pixels wide is more than the model can draw at 2K. More tiles, more steps or a sharper guide don't change that: it still has the same pixels. This node gives each masked region a canvas of its own.

## Repairing faces
It works on a 768p draft as well as on a 2K video. Connect SAM3 Track to Mask with `face:16` as the SAM3 prompt to `masks`. Use `object_indices` to select the faces to repair. The main character and other tracked faces use the same size filter.

## Choosing the sampling steps
New nodes use the entire `sigmas` sequence. Set the sampler to `lcm` and enter the desired sequence in Manual Sigmas. Each pair of consecutive values gives one step.

- For a two-step face repair, try `0.7, 0.494118, 0`. To preserve more of the original face, try `0.5, 0.3, 0`.
- For the last three steps of the Pika schedule used for hand repair, enter `0.8, 0.571429, 0.333333, 0`.
- For all six Pika steps, enter `1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0`.

Older workflows retain their saved or linked `denoise`. A value of 0 skips redraw, 0.5 keeps the last three of six steps, and 1 uses every step. Only 1 enables motion reference with `<Video 1>` in these workflows.

To move the old 0.5 setting upstream, replace the old redraw node with a new one. Connect the original schedule to SplitSigmasDenoise, set `denoise` to 0.5, and connect `low_sigmas` to the new node. Keep the original schedule if you keep the old node so the schedule is only shortened once.

## Dialogue and multiple faces
Use one Get Video Components node. Share its frames between tracking and redraw, and connect its soundtrack to `audio` with the H3 audio VAE on `audio VAE`. You can also connect an H3 audio or AV latent directly. Match the first audio sample to the first video frame. Use 24 fps. Longer tracks are trimmed and a short track leaves the remaining frames without audio guidance.

Each crop uses the same soundtrack at its own source times, including borrowed context frames. H3 keeps the audio latent locked while redrawing the video. All visible faces can respond to the same words, including listeners. The node does not identify speakers or guarantee lip sync. To limit guidance to one person, select only that face for this pass. The output contains images only. Keep the original audio connected to Create Video.

## Size transitions in a continuous shot
Suppose a face is small at the start of a shot and grows beyond `max_size` as the camera moves closer. On a qualifying track, H3 maintains the repair strength through the last frame at or below the size limit, then tapers the repair over up to `temporal_blend` consecutive detected frames above the limit. When the face becomes small again, the preceding oversized frames lead back into the repair. If the two ramps meet during a short oversized interval, the stronger repair applies on each frame. The default of 8 frames covers up to one third of a second at 24 fps. Set it to 0 for a hard size cutoff.

These transitions use existing frames and preserve playback duration. A track appearing or disappearing, a shot cut, and the boundary between sampling windows do not trigger a size transition. For subjects, the same size transitions apply with or without a reference picture. Each subject keeps its own numbered reference.

## Writing the prompt
The default describes the visible detail in the source shot. Surface patterns follow the material, facial features follow the original expression and hand shapes follow the gesture and points of contact. The prompt asks the detail to match the shot's lighting, focus and motion blur. Its three H3 fields are `integrated_multimodal_description`, `overall_soundscape` and `non_diegetic_music`. The two sound fields default to `N/A`. The connected audio remains locked regardless of the prompt.

To request a specific change, keep the three fields and describe the subject and action in the first field.

```
integrated_multimodal_description: [Shot 1] The style, colors and lighting stay the same throughout the shot. Her hand holds a small worn paperback book with a deep red cover and gold lettering.

overall_soundscape: N/A

non_diegetic_music: N/A
```

With a subject picture, H3 works in its reference mode, which has fields of its own:

```
subject_definitions:
<Subject 1> is the person in <Picture 1>, with the same face, hair and clothing.

summary:
[reference generation] <Subject 1> takes the place of the person in this shot.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - face, hair and clothing are kept.

detailed_description:
The style, colors and lighting stay the same throughout the shot.
[Shot 1] <Subject 1> stands still in place of the person in this shot, with the same pose, framing and light.

overall_soundscape: N/A

non_diegetic_music: N/A
```

Write in English, as the guide does. Text that shows on screen goes in double quotes, as it reads.

## How it works
1. Every separate piece of a mask is a region. Each is followed from frame to frame by where it is and how large, within a shot, so something that is there for two seconds costs nothing afterwards. A region hidden for up to a second is picked up again.
2. Each region gets a crop that holds still, and moves only when the region would near its edge: the model takes a moving crop for a moving camera, and shakes what surrounds the region. It grows with the region in a push-in. The crop is enlarged to `refine_size` and redrawn without a guide. Only the area around the mask is redrawn, as with Set Latent Noise Mask: the rest of the crop stays and gives the model something to match. At `group_size` 0, each crop window has its own H3 sampling pass. A positive value lets nearby regions visible at the same time share a crop when that saves work and preserves their context and enlargement. H3 can also place compatible crop windows end to end in one sampling pass. This saves calls, but one region's frames can influence another's redraw.
3. Before pasting, the node checks each region for structural changes at quarter resolution. If needed, it estimates translation and scale from local detail after removing smooth lighting variations. It gives less weight to local changes such as moving lips and blinking eyes when aligning the whole face. It skips areas with too little texture, corrections below 0.05 pixels and moves that fail to improve the match. Only the coordinates change. The original decoded colours are used for the warp. For a subject, an edge correction or adjacent change above 1.25% of the canvas short edge (6 pixels at 480), or a scale change above 5%, keeps the generated geometry throughout the window. Accepted subject corrections ease to zero at sampling-window boundaries.
4. Growth sets the outline for sampling and the outer limit of the paste. With sampling feather enabled, each video latent cell uses the average edit strength of the pixels and frames it covers. Each sampling step can then retain some source detail near that edge. The decoded result is visible in `refined_clips`.
5. After alignment, paste feather blends the decoded pixels with the source inside the grown outline. A width of 0 pastes to that outline with a hard edge. Sampling feather and paste feather are independent. To match their widths, enter the same value for both. Check the full `images` output to see the paste edge.

In `mask` mode, sampling feather extends inward when `grow` is 0 and its Gaussian transition can extend across the grown outline when `grow` is positive, while paste feather always extends inward. With both widths at 0, the hard sampling mask selects whole latent cells and resampling the paste mask at fractional source coordinates can still give edge pixels partial opacity.

With adaptive context, a distant face can use the full requested surroundings. The node compares the largest requested crop height with the 10th percentile across the track. If the largest exceeds it by more than 35%, the crop changes size smoothly, including when a long close-up follows a wide view. When a single region needs less than 2× enlargement, a context value above 1.5 gradually tightens toward a closer view. The crop centre has room to stay still as the mask edge moves. If the region and its blend edge already exceed the canvas, the crop keeps their visible extent and scales it to fit. The maximum-size filter measures the long edge of each source mask.

Arbor detects cuts in the source video and starts a new track at each cut, even when the SAM ID stays the same. The ComfyUI log lists the first frame of each shot under `shots start at`, counting from 0.

A continuous region within one shot stays in a single sampling window for up to 362 frames (about 15 seconds at 24 fps). For longer tracks, where H3's padding permits, adjoining windows share 2 or 4 real frames without adding sampling steps. Arbor aligns and blends the two predictions for each shared frame. The output duration stays the same.

Connect KSamplerSelect and Manual Sigmas as you would on a custom sampler.

## How long it takes
For the standard FP16 H3 video VAE on CUDA, Arbor uses 272 px tiles when they reduce the total tiled area by at least 20%. At 480 × 480 this reduces nine tiles to four, preserving the canvas size and at least 64 px of overlap. Each tile needs a little more VRAM. If it runs out, the node retries with the original 256 px grid. The tile layout can affect fine details even with the same seed. The shared VAE and reference encodes keep their own settings.

The sampler still runs the requested steps independently for each isolated region. For faster previews, try 448 px and a context of 2.3. The smaller field of view can change the result.

The main IMAGE output keeps the input dimensions and dtype. A float32 RGB frame takes 12 bytes per pixel. The node requests reusable memory from ComfyUI and copies the original frames in batches at the first paste. Both input and output need to fit.

To compare a repair, connect `original_clips` and `refined_clips` to separate previews at the source frame rate. Each pair shows the same frames and crop. Pairs are ordered by source start frame as listed in the report. The refined clip shows the raw decode with the sampled edge, before alignment and compositing. Where two sampling windows overlap, it uses the raw frame from the window that commits that frame to the video.

To save a side-by-side comparison, connect both clips directly to Image Stitch, use zero spacing, then connect Create Video and Save Video. Each pair already has matching dimensions, so Arbor skips the redundant resize on this connection.

Fix the seed, change only `image_feather`, then queue again to check the full `images` output. Arbor can realign and composite the cached crops without running H3 sampling or VAE decoding again. Changes to the sampling feather, masks, audio or seed require new samples.

The first run keeps the original and decoded crops together in CPU memory, even when only the finished video is connected. On ComfyUI versions with cache-provider support, the active Region Redraw node keeps its latest crop result independently of the finished video. Connect either crop output and queue again to read the same frames after ComfyUI has evicted the full redraw result. The crop cache holds references to the existing tensors. It makes no extra copy of the full video. Restarting ComfyUI or clearing its memory releases the saved crops. Older ComfyUI versions rely on their native cache, and disabling caching disables reuse.

Each output stores RGB pixels as float16. Together the two clips use `width × height × frames × 12` bytes per crop. For example, a pair of 24-frame crops at 768 × 768 occupies 162 MiB of RAM. Add the sizes of all crops for a multi-region repair.

When an older canvas is opened, its comparison wire now carries the original crops. Connect `refined_clips` to view the matching generated frames.

ComfyUI's Create Video and ordinary 8-bit previews accept these crops directly. For a VideoHelperSuite format that scales inputs to 16 bits, such as FFV1, convert the crops to float32 first to avoid float16 overflow.

For multiple masks, the node stores only the nonempty rectangle of each labelled frame. In bbox mode it keeps just the region geometry. The subject-protection mask and individual alignment masks use one bit per pixel, with row padding. Feather weights keep their original 8-bit values and are compressed losslessly in RAM until needed. Overlapping subjects keep their separate reference assignments and paste order.

`refine_size` sets the short edge for each independently redrawn region, rounded to the nearest multiple of 32 (half steps round up). At 448, a square crop uses 448 × 448 and an elongated crop can use 448 × 896. The canvas aspect accounts for the whole track. If a region reaches the frame edges and no supported aspect fits, the crop extends the edge colours and pastes back only the visible area. Regions grouped into one crop can use a larger canvas to preserve detail. The report lists each actual redraw size. Frame count also affects VAE and sampler memory. Setting `group_size` to 0 gives each region its own crop.

## Repair or replace
Starting at 0.7 preserves more of the original detail. Starting near 1 gives the model more freedom to draw what the prompt or picture describes. To replace something, use a model without a refiner LoRA: with one, the object is erased and the surroundings fill the hole. For an object, `paste` set to `bbox` with a larger `grow` leaves room for a different shape.

Starting near 1, the model keeps a pose only where it can see one. Set `grow` to 0, sampling and paste feather to about 0.03 and `context` to 1.5 or 2. In a test with `grow` set to 0.35, a head looking down in profile came back facing the camera. With `grow` 0 it kept its angle and followed the original movement, and was a third quicker. Even 0.06 lost much of that, and more sampling feather or a `context` of 1.2 did too.

Name the style in the prompt as well, *live-action* for instance: from 1 the model can't see the style inside the mask, and the default, which only asks for the style to stay as it is, let a live-action face turn into anime. From 0.7 the style is still there to see.

## Replacing a whole person
For whole-person replacement, start with `paste` on `mask` and set growth and both feather widths to 0.10. A larger `grow` redraws more of the background, a smaller one cuts into the person: `bbox` repaints the background inside its box, and the box shows. The default adaptive `context` of 2.5 includes the surroundings. With the full six-step Pika schedule, the reference can change the face, hair and clothing together. Check the new pose and any object held in the hands during fast movement. Lower starting sigmas preserve more of the original pose and outfit.

Compare the same frame in `refined_clips` and the finished video. If the raw crop already has a larger head or a different hand position, check the reference model and describe the hand holding the prop, the moment it passes in front of the face, and the actual camera movement. If the raw crop shows a complete arm that disappears in the finished frame, inspect the source mask and its growth. Growth follows the size of the tracked region: on a 438-pixel region, 0.05, 0.12 and 0.25 add about 21, 52 and 109 source pixels on each side. A prop that leaves the person mask can remain visible at its old location as the new one moves.

If an expanded single mask reaches an internal crop edge, the sampling weight tapers across the available background outside the tracked box. The sampler can use the source at the crop boundary.

With a subject mask and a matching reference picture connected, include `<Video 1>` in your prompt to give H3 the source movement. Describe the performer's appearance with `<Picture 1>` and the hand movement, timing and framing with `<Video 1>`. For each sampling window the node crops the corresponding source frames, preserves their aspect ratio and pads the edges to a canvas of up to 256 × 256. The sampler receives this native H3 video reference alongside the full-resolution reference picture.

Say what stays the same, not where: a prompt naming a place draws that place in every shot, close-ups included. "In place of the person in this shot, with the same pose, framing and light" works. Add "stands still" if the person should: otherwise the new one may walk out of the mask, and is cut off at its edge. Pick the one object: SAM3 Track to Mask's `object_indices` picks it, since a limit such as `:1` in the SAM3 prompt still tracks others. Reflections are objects of their own and stay as they were. Close-ups come out softer, as a crop larger than `refine_size` is drawn smaller than it was.

## Subjects with a picture
Give each subject a SAM3 Track to Mask of its own and connect it to Subject Mask 1, 2 and so on, with its picture on Subject Reference 1, 2 and so on. Describe the subjects in `prompt`: each picture is `<Picture 1>` to its own subject. The number is the only link: nothing has to work out what goes where. If a subject changes track between shots, list every track in `object_indices`, e.g. `2,7,13`.

## What is redrawn
Subject masks take precedence wherever they overlap ordinary masks, including on frames skipped by the size filter. For either kind of track to qualify, the 10th percentile of its bounding-box long edge must be at or below `max_size`. The repair covers its size-eligible frames and any adjacent oversized frames included in a size transition.

With a direct connection from the native SAM3 Track to Mask node and `group_size` set to 0, the report identifies each crop by its SAM ID. Nearby pieces of the same ID share a crop when an occlusion separates them, such as an ear and a face behind a passing hand. The original mask keeps the gap between them before growth and feathering. Enter `5,9` in `object_indices` to redraw two hands separately through one mask input, even when they touch. If a mask-processing node sits between the two nodes, Region Redraw receives its resulting pixels and tracks connected regions.

What is redrawn is drawn anew, not recovered. It can change between seeds.
"""), zh=dict(
    name="MiniMax H3 局部重绘",
    desc="修复成片中蒙版覆盖的细节，包括人脸、手部和物体。也可用参考图替换蒙版里的主体。",
    inputs={"model": ("模型", "H3 模型，接在 LoRA 之后。请接在分块精修之前：裁切后的画面不需要分块。"),
            "vae": ("VAE", "H3 视频 VAE。"),
            "clip": ("CLIP", "H3 文本编码器。"),
            "images": ("图像", "成片的帧。"),
            "audio": ("音频", "可接从第 0 帧开始的原音轨，或 MiniMax H3 音频、音视频联合潜空间。所有区域按 24 帧/秒共用这条音轨。不接时使用静音。"),
            "audio_vae": ("音频 VAE", "输入音频（AUDIO）时接 MiniMax H3 音频 VAE。已编码的 H3 潜空间无需再接。"),
            "masks": ("蒙版", "按提示词重画的部分，每帧一张蒙版。要分开修复多个跟踪对象，把原生 SAM3 Track to Mask 的输出直接接到这里，在它的 `object_indices` 填入编号（如 `5,9`），并将合并尺寸设为 0。与主体蒙版重叠的部分优先按主体处理。"),
            "subject_masks": ("主体蒙版", "每个主体一张蒙版，按最大尺寸筛选后单独重画。接参考图时按编号配对，未接时使用提示词。与普通蒙版相交时，主体蒙版优先。"),
            "subject_references": ("主体参考图", "在提示词中用 `<Picture 1>` 指定同编号主体的参考特征。编码前用 Lanczos 等比放大小图，短边达到精修尺寸或长边达到精修尺寸的两倍即停止，宽高对齐到 32 的倍数。较大的图沿用 H3 原生尺寸处理。动作参考视频不受影响。"),
            "sampler": ("采样器", "接 KSamplerSelect，和自定义采样器一样。测试用的是 `lcm`。"),
            "sigmas": ("Sigmas", "新节点完整使用输入的采样序列。在上游设置起始 sigma 和步数。例如，两步采样可在 Manual Sigmas 中填入 `0.7, 0.494118, 0`。"),
            "prompt": ("提示词", "按 H3 格式描述蒙版里的细节。默认提示词适用于人脸、手部和其他主体，要求修复细节跟随原片的外观、动作和画风。接了主体参考图时，`<Picture 1>` 指该主体的参考图。写入 `<Video 1>` 可使用当前主体的原片裁片作为动作参考。"),
            "seed": ("种子", "噪声种子，默认固定为 0。每个裁切区域按处理顺序加上偏移。多个裁片一起采样时使用第一个裁片的种子。"),
            "refine_size": ("精修尺寸", "单个区域重绘时的画布短边，取最接近的 32 的倍数，默认 480 像素。合并区域时可使用更大的画布。主体靠近画面边缘时也保持原有比例。"),
            "context": ("参考范围", "裁框相对区域的取景倍数，范围 1.0–6.0，默认 2.5。要尽量贴近蒙版，可将参考范围设为 1.0、外扩设为 0。为适配画布比例、平滑跟踪和保留蒙版边缘，裁框仍可能包含少量背景。"),
            "max_size": ("最大尺寸", "普通蒙版与主体蒙版共用的区域框长边上限，按原片像素计算，范围 16–2048，默认 480。轨迹长边的第 10 百分位小于或等于上限时入选。接参考图的主体同样适用。"),
            "group_size": ("合并尺寸", "默认 0，H3 对每个裁片的每个时间窗口单独采样。设为正值时，该值限制共用裁切框在原视频中的宽高（像素）。相邻区域可共用最大 1536 像素的画布，条件兼容的裁片也可拼成一段视频一起采样。"),
            "min_frames": ("最小帧数", "尺寸筛选和时间过渡后，逐个区域统计片段中有检测的帧数。帧数小于或等于此值时跳过采样。可设为 0–362 帧，默认 5，跳过 1–5 帧的片段。设为 0 可关闭帧数过滤。区域合并、采样分窗和补帧均不增加计数。"),
            "paste": ("贴回方式", "`mask` 逐帧跟随选区。外扩为 0 时，羽化和回贴都限于当帧选区，空蒙版帧保留原画面。`bbox` 使用包住该区域的稳定矩形。"),
            "grow": ("外扩", "同时扩大采样和贴回使用的轮廓，两项羽化都为 0 时仍生效。按区域尺寸的比例换算为原片像素，新节点默认 0.15。mask 模式沿轮廓按欧氏距离向外扩张。"),
            "feather": ("采样羽化", "控制采样蒙版边缘的过渡宽度，按区域尺寸的比例计算。新节点默认 0，使用硬边采样蒙版。调大后可在精修片段中看到更柔和的过渡。"),
            "image_feather": ("贴回羽化", "从外扩后的轮廓向内混合精修画面和原片。宽度按区域尺寸的比例计算，范围 0～0.5，默认 0.05。设为 0 时使用硬边贴回。固定种子且裁片缓存可用时，只改这一项可跳过采样和 VAE 解码。"),
            "temporal_blend": ("时间过渡帧数", "普通蒙版或主体蒙版跨越最大尺寸时，最多借用多少个仍有检测的超限帧逐渐改变重绘强度。默认 8 帧，设为 0 时在尺寸界限处直接停止或恢复修复。")},
    outputs=[("图像", "原分辨率的完整视频，已贴回修复区域。"),
             ("原片段", "从原视频裁出并放大到采样尺寸的画面。每个裁切框一段，顺序与报告一致，首次运行即缓存在 CPU 内存中。"),
             ("精修片段", "与原片段一一对应的 H3 VAE 解码画面，已包含采样生成的边缘过渡，取自对齐和回贴之前。运行后再接线可以直接读取缓存帧。"),
             ("报告", "每块区域一行，列出编号、帧范围、位置、尺寸和处理结果，之后按片段的播放顺序列出各裁切框。")],
    doc="""## 用途
几十像素宽的脸，模型在 2K 画面里画不出来。多分块、加步数、锐化引导都改变不了这一点：它占的像素还是那么多。这个节点让蒙版里的每块区域都有自己的画布。

## 修复人脸
768p 草稿和 2K 成片都能用。把 SAM3 提示词写成 `face:16`，SAM3 Track to Mask 接到「蒙版」。在 `object_indices` 选中要修复的人脸。主角和其他被跟踪的人脸采用相同的尺寸筛选规则。

## 设置采样步数
新节点完整使用输入的 `sigmas` 序列。采样器选 `lcm`，在 Manual Sigmas 中填入所需的序列。每两个相邻的数值对应一步采样。

- 两步修脸可用 `0.7, 0.494118, 0`。想保留更多原貌，可试 `0.5, 0.3, 0`。
- 修手只用 Pika 的后三步时，填入 `0.8, 0.571429, 0.333333, 0`。
- 使用完整 Pika 六步时，填入 `1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0`。

旧工作流沿用原有的「降噪」数值或连线。设为 0 时跳过重绘，0.5 会取六步中的后三步，1 会使用全部步数。旧工作流只有在降噪为 1 时才可用 `<Video 1>` 引导动作。

要把原来修脸用的 0.5 移到上游，请用新建的局部重绘节点替换旧节点。将原始采样序列接入 SplitSigmasDenoise，把 `denoise` 设为 0.5，再把 `low_sigmas` 接到新节点。保留旧节点时仍接原始序列，避免重复截取。

## 对白与多人修脸
使用同一个「获取视频组件」节点，将图像同时接给跟踪和局部重绘，将音轨接到「音频」，再接入 MiniMax H3 的「音频 VAE」。已有 H3 音频潜空间或音视频联合潜空间时，可以直接接到「音频」。请让音频起点与输入画面的第 0 帧对齐，帧率使用 24 帧/秒。音轨过长会截去多余部分，音轨提前结束时，剩余画面按静音处理。

节点按裁片对应的原片时间截取声音，包括窗口边界借用的上下文帧。采样时锁定音频，只重绘画面。同一时刻的所有人脸都会收到同一句对白，听话的人也可能跟着动嘴。节点不判断说话人，无法保证口型完全同步。需要只引导一个人时，本次只选择此人的脸。节点输出仍是图像，保存成片时请把原音轨另接到「创建视频」。

## 一镜到底时的尺寸过渡
例如，镜头推近时，入选的人脸轨迹会以原有强度修到最后一个尺寸合格的帧。脸框长边超过 `最大尺寸` 后，H3 才在随后仍有检测的超限帧中逐渐减弱修复。镜头拉远时，H3 会在脸框恢复合格之前的超限帧中逐渐提高修复强度。如果只是短暂超限，两侧过渡在同一帧相遇，就取较高的修复强度。`时间过渡帧数` 默认 8，24 fps 下每侧最长约三分之一秒。设为 0 时，超限帧直接使用原画面。

过渡只使用原片已有的帧，输出时长不变。蒙版自然出现或消失、切镜、长轨迹拆分采样窗口，都不会触发尺寸过渡。主体蒙版有无参考图都采用相同的尺寸过渡规则。接入参考图时，仍按主体编号配对。

## 提示词怎么写
默认提示词以原片中可见的细节为依据。物体的纹理随表面移动或弯曲，人脸沿用原来的表情、视线和口型，手指沿用原来的手势和接触位置。修复区域的光照、焦点和运动模糊也跟随原镜头。画面描述写在 `integrated_multimodal_description`，声音字段 `overall_soundscape` 和 `non_diegetic_music` 默认为 `N/A`，不影响已接入音频的锁定。

需要指定新内容时，保留三个字段，在第一项写清主体及其动作。

```
integrated_multimodal_description: [Shot 1] The style, colors and lighting stay the same throughout the shot. Her hand holds a small worn paperback book with a deep red cover and gold lettering.

overall_soundscape: N/A

non_diegetic_music: N/A
```

接了主体参考图时，H3 用的是参考模式，有它自己的几项：

```
subject_definitions:
<Subject 1> is the person in <Picture 1>, with the same face, hair and clothing.

summary:
[reference generation] <Subject 1> takes the place of the person in this shot.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - face, hair and clothing are kept.

detailed_description:
The style, colors and lighting stay the same throughout the shot.
[Shot 1] <Subject 1> stands still in place of the person in this shot, with the same pose, framing and light.

overall_soundscape: N/A

non_diegetic_music: N/A
```

和指南一样用英文写。画面里出现的文字放在双引号里，照原样写。

## 原理
1. 蒙版里每一块独立的区域单独处理。在同一镜头内按位置和大小逐帧跟随，所以只出现两秒的东西，后面的画面不受影响。被遮挡不超过一秒，会重新接上。
2. 每块区域一个裁切框，框保持不动，区域快到框边时才移动：模型会把移动的框当成镜头在动，周围画面就会抖。推镜时框跟着变大。裁切后放大到 `精修尺寸`，不带引导重画。和 Set Latent Noise Mask 一样，只重画蒙版附近的区域，框里其余部分保持不变，给模型作参照。`合并尺寸` 为 0 时，H3 对每个裁片的每个时间窗口单独采样。设为正值时，同时出现的相邻区域可以共用裁切框，前提是能节省计算并保留各自的参考范围与放大倍数。H3 还可以把条件兼容的裁片首尾相接，一次采样。这样能减少调用次数，前后裁片的画面也可能相互影响。
3. 贴回前，节点先将宽高各缩至四分之一，逐个检查蒙版内的结构变化。需要对齐时，先滤除缓慢变化的明暗，再用局部细节估计平移和等比缩放。对齐整张脸时，会降低说话、眨眼等局部变化对位置估算的影响。纹理不足、校正量小于 0.05 像素或校正后匹配度未改善时，保留生成位置。滤除明暗只用于估算位置，实际变换使用解码后的彩色画面。主体会检查整窗。如果边缘校正量或相邻帧的校正量变化超过精修画布短边的 1.25%（精修 480 时为 6 像素），或缩放超过 5%，整窗保留生成位置。长片拆窗时，已接受的主体校正在窗口交界处逐渐收至零。
4. 外扩先确定采样使用的轮廓和贴回的外边界。开启采样羽化后，每个视频潜空间格子按其覆盖的像素和原片帧计算平均重绘强度。每一步采样按该权重在边缘保留部分原片信息，可在「精修片段」查看解码结果。
5. 对齐裁片后，贴回羽化从外扩后的轮廓向内混合精修画面与原片。设为 0 时直接贴到外扩边界。采样羽化和贴回羽化独立设置，需要相同宽度时，手动填入相同数值即可。请在最终的「图像」输出查看贴回效果。

在 `mask` 模式下，外扩为 0 时采样羽化向内过渡，外扩大于 0 时采样的高斯过渡可以跨过外扩边界，贴回羽化始终向内过渡。两项羽化都为 0 时，硬边采样以潜空间单元为单位，贴回蒙版按原片的亚像素坐标重采样，个别边缘像素仍可能只有部分不透明度。

远景小脸可以使用设定的完整参考范围。节点比较整条轨迹所需裁框高度的最大值与第 10 百分位。最大值高出 35% 以上时，取景随时间平滑缩放，能兼顾前段远景和持续较久的近景。单个区域的参考范围大于 1.5 时，如果原裁框放大到画布所需的倍率降到 2 倍以下，取景便逐渐收紧。蒙版边缘轻微移动时，裁框中心可在容纳完整贴回边缘的范围内保持稳定。如果主体及其贴回边缘已经超过画布，则保留其可见范围并缩放。最大尺寸按每块原片蒙版的长边筛选。

Arbor 根据原视频画面检测切镜。即使 SAM ID 保持不变，切镜后也会重新跟踪。ComfyUI 日志中的 `shots start at` 列出每个镜头的起始帧，帧号从 0 开始。

同一镜头内连续修复的区域，最多可在一个采样窗口中处理 362 帧（按 24 fps 约为 15 秒）。更长的轨迹会拆窗。当 H3 补帧空间足够时，相邻窗口共用 2 帧或 4 帧真实画面，分别对齐同一帧的两份结果再融合。采样步数和输出时长保持不变。

KSamplerSelect 和 Manual Sigmas 的接法与自定义采样器相同。

## 耗时
在 CUDA 上使用标准 FP16 H3 视频 VAE 时，如果采用 272 像素分块能让分块总面积至少减少 20%，节点会自动切换。以 480 × 480 的画布为例，分块数从 9 块减至 4 块，画布尺寸不变，相邻块仍至少重叠 64 像素。单块显存占用略高，显存不足时会按原来的 256 像素分块重试。分块位置变化可能让相同种子下的细节略有差异。其他节点共用的 VAE 和参考图编码不受影响。

各独立区域仍按设定步数分别采样。快速预览时可尝试将精修尺寸设为 448、参考范围设为 2.3。取景范围变小也会影响生成结果。

主图像输出保留输入的尺寸和数据类型。float32 的 RGB 帧每像素占 12 字节。节点在首次回贴时分批复制原片，大尺寸 CPU 输出会先请求 ComfyUI 回收可用缓存。内存需要同时容纳输入和输出。

要对比修复效果，可以给“原片段”和“精修片段”各接一个预览，使用原片帧率播放。每对片段使用相同的裁切框和帧范围，按原视频起始帧排序，对应帧号见报告。“精修片段”保留模型刚解码的画面，可以直接查看采样生成的边缘过渡。长片分窗采样时，重叠帧取实际负责回贴该帧的窗口所生成的原始画面。

要保存左右对照视频，可以将两路片段直接接入“图像拼接”，间距设为 0，再接“创建视频”和“保存视频”。同一对裁片尺寸相同，Arbor 执行时会跳过这次重复缩放。

固定种子，只改「贴回羽化」，再运行工作流查看「图像」输出。缓存可用时，节点会复用裁片进行对齐和贴回，跳过 H3 采样和 VAE 解码。修改采样羽化、蒙版、音频或种子会重新采样。

首次运行即使只接成片，节点也会把原片段和解码后的精修片段保存在 CPU 内存中。在支持缓存扩展的 ComfyUI 版本上，当前局部重绘节点会单独保留最近一次生成的裁片。即使 ComfyUI 因内存压力回收了整片的重绘结果，之后接任一局部端口并执行工作流，仍可直接取回同一次生成的画面。裁片缓存复用已有张量，无需再复制整片。重启 ComfyUI 或清理内存会释放裁片。旧版 ComfyUI 依赖原生缓存；关闭缓存后，每次执行都需要重新计算。

两路均使用半精度（float16）保存 RGB 像素，每对片段合计占用 `裁片宽 × 裁片高 × 帧数 × 12` 字节。以 768 × 768、24 帧为例，一对片段占 162 MiB 内存。修复多个区域时，将各对片段的大小相加。

打开旧工作流时，原有的对比接线会输出“原片段”，新接“精修片段”即可查看对应的生成结果。

ComfyUI 原生“创建视频”和普通 8 位预览可以直接连接。用 VideoHelperSuite 的 FFV1 等格式将输入缩放到 16 位时，先把片段转为 float32，可避免半精度溢出。

使用多个蒙版时，每帧的区域标签仅保存非空矩形。使用 bbox 回贴时只保留区域的位置和尺寸。主体保护蒙版和各区域的对齐蒙版每像素使用 1 位，每行末尾按字节补齐。羽化权重保留原有的 8 位数值，在内存中无损压缩，用到时按帧解开。主体重叠时，各自使用原先分配的参考图，按原顺序回贴。

每个独立重绘区域的画布短边取最接近 `精修尺寸` 的 32 的倍数，正好在两个档位之间时向上取整。设为 448 时，方形区域使用 448 × 448 的画布，细长区域可以使用 448 × 896 的画布。节点根据整段轨迹选择画布比例。触边的区域若仍无法完整容纳，则延展原片边缘颜色，贴回时只覆盖画内可见部分。多个区域合并时，画布可能增大以保留细节。报告列出实际重绘的宽高。帧数也会影响 VAE 和采样器的显存占用。`合并` 设为 0 时，每个区域单独裁切。

## 修复还是替换
从 0.7 开始能保留较多原有细节，从接近 1 开始则给模型更大空间按提示词或图片重画。替换时请用不带精修 LoRA 的模型：带了之后物体只会被抹掉，由周围画面填上。替换物体时，`贴回方式` 用 `bbox` 并调大 `外扩`，能给形状不同的新东西留空间。

起点接近 1 时，模型只能从蒙版外看得见的部分判断姿势。可把 `外扩` 设为 0，两项羽化设为约 0.03，`参考范围` 设为 1.5 或 2。一次测试将 `外扩` 设为 0.35，一个低头的侧脸被重画成了正对镜头。设为 0 时保住了原来的角度和动作，还快了三分之一。外扩即使只有 0.06 也会丢掉大部分效果，加大采样羽化或把 `参考范围` 降到 1.2 也一样。

提示词里也要写明画风，比如 *live-action*：从 1 开始时，模型看不到蒙版里原来的画风，默认提示词只要求画风不变，结果一张写实的脸变成了动画风格。从 0.7 开始时原来的画风还在，不需要写。

## 替换整个人
替换整个人物时，`贴回方式` 用 `mask`，可先把 `外扩` 和两项羽化都设为 0.10。`外扩` 调大会重画更多背景，调小会切到人物。`bbox` 会连框里的背景一起重画，方框边缘看得出来。自适应的 `参考范围` 默认 2.5，让模型看到人物周围的画面。使用完整 Pika 六步时，参考图可以同时改变脸、发型和服装。快动作中要检查人物姿势和手里拿的道具。降低起始 sigma 会保留更多原来的姿势和衣着。

把「精修片段」与成片停在同一帧。精修片段里头部已经偏大、手已经举错时，先核对参考图使用的底模，再写清哪只手拿道具、何时遮住脸、镜头怎样移动。精修片段里手臂完整、成片里却缺了一截时，再检查原蒙版和外扩。外扩按区域大小换算。区域尺寸为 438 像素时，0.05、0.12、0.25 对应每侧约 21、52、109 个原片像素。道具离开人体选区后，如果新旧位置不同，回贴会把原位置的道具留在画面里。

单个蒙版外扩碰到画面内部的裁框边缘时，节点会在跟踪框外可用的背景范围内，向裁框边缘逐渐降低采样强度，让模型在生成时参考该处的原片。

接上主体蒙版和对应的主体参考图，在提示词中写 `<Video 1>`，就能让 H3 参考原动作。用 `<Picture 1>` 指定人物外观，用 `<Video 1>` 指定双手的动作、时机和取景。节点给每个采样窗口裁取对应的原片帧，按比例缩小、补边至不超过 256 × 256，再与主体参考图一起送入同一轮采样。

提示词写什么保持不变，不要写地点：写了地点之后，每个镜头（包括特写）都会画成那个地点。"in place of the person in this shot, with the same pose, framing and light" 这样的写法有效。人物不该走动时加上 "stands still"：否则新人物可能走出蒙版，在边缘被切掉。只接要替换的那一个对象：用 SAM3 Track to Mask 的 `object_indices` 选定，因为 SAM3 提示词里的 `:1` 这类限制仍会跟踪到别的对象。倒影是单独的对象，不会跟着改变。特写会比较软，因为比 `精修尺寸` 大的裁切框是缩小后重画的。

## 带参考图的主体
每个主体接一个单独的 SAM3 Track to Mask，连到主体蒙版1、2……，图片连到主体参考图1、2……。在 `提示词` 里描述主体：每张图片对它自己的主体来说都是 `<Picture 1>`。编号就是唯一的对应关系，不用判断什么对应什么。主体跨镜头换了跟踪编号时，在 `object_indices` 里全部写上，例如 `2,7,13`。

## 哪些部分会被重画
普通蒙版和主体蒙版都先按轨迹筛选。区域框长边的第 10 百分位小于或等于 `最大尺寸` 时入选。修复范围包含尺寸合格的帧，以及尺寸过渡所覆盖的相邻超限帧。两种蒙版重叠时，主体蒙版优先。主体因尺寸超限跳过的部分也不会交给普通蒙版回填。

原生 SAM3 Track to Mask 直连普通蒙版口，且 `合并尺寸` 为 0 时，报告会标出各裁切框对应的 SAM 编号。同一编号的近邻区域被遮挡分开时仍共用一个裁框，例如手扫过脸时露出的耳朵和正脸。两块之间的原始蒙版空隙会保留，之后再按设置外扩和羽化。在 `object_indices` 填 `5,9` 就能用一根线分别重绘两只手，手相接时也按各自编号处理。如果中间接了蒙版处理节点，局部重绘会按处理后的像素识别连通区域。

重画的内容是新画的，不是还原的。不同种子下可能不一样。
"""))

