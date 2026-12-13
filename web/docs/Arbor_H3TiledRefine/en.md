# Tiled Refine for MiniMax H3

Reduce memory use by sampling MiniMax H3 in overlapping spatial tiles and blending them at each step. Each tile covers the current time window. Guides, denoise masks and matching reference videos are cropped to the tile.

## Inputs

- **model** · *MODEL*  
  A MiniMax H3 model, after its LoRAs and attention patches (Chunk FeedForward, Block Sparse Attention).
- **tiles_x** · *INT*  
  Tiles across. Set both axes to 0 for automatic sizing. Short sparse-attention reference passes can use fewer tiles. Set both to 1 to disable splitting.
- **tiles_y** · *INT*  
  Tiles down. 0 = auto.
- **overlap** · *INT*  
  Shared pixels between adjacent tiles. Start at 128. A smaller overlap saves work but gives moving subjects less shared context. A value of 0 can expose seams.
- **guide_mask** · *MASK, optional*  
  Where the guide counts, at any size, one mask per frame or one for all. The guide is a second copy of the video's tokens; only those inside the mask (grown by a token) go in. The masked area follows the guide; the rest keeps only what the start latent holds, so at high start noise it is redrawn (new faces, new detail) and at low noise it stays close. Fewer tokens run faster: with a third of the frame masked a step takes about half as long. For more margin than the one guide token (32 px) always kept around it, grow the mask first with Grow Mask. Not connected: the whole guide.

## Outputs

- **model** · *MODEL*  
  The model, patched to sample in tiles. Connect it to the guider (BasicGuider).

## What it is for
Re-sampling an existing video at low denoise — detail repair, an upscale pass — so the result stays close to the original. The encoded original is the start latent, a few steps from sigma ≈ 0.5–0.7. That latent already fixes composition and motion, so every tile only has to add local detail.

## How it works
Each tile covers the current time window. Arbor places video, guide and reference patches in the original frame's coordinates. The same point has the same position in both tiles. Audio covers the whole window and its predictions are averaged. Set the audio noise mask to 0 to keep the original soundtrack.

H3 works in 2 × 2 latent patches. Arbor includes the final partial patch and blends predictions with complementary cosine weights across the actual overlap. If a tile returns NaN or infinity, valid neighbours supply the affected cells. Where none remain, Arbor keeps the input to that step and logs a warning.

## Using context windows
Connect **MiniMax H3 Context Windows → Tiled Refine for MiniMax H3 → BasicGuider**. Either order of the two model patches works. ComfyUI first selects a time window, then Arbor tiles its frames. Supply the guide mask for the full clip, including when using sequential steps. Windows overlap in frames and tiles overlap in pixels. Each window runs once per tile at a joint sampling step.

## Choosing an overlap
Start with 2 × 2 tiles and 128 px of overlap for a 2K refinement. A wider overlap gives adjacent tiles more context and costs more time.

For a close-up, take the same short interval from the reference video and starting latent. Hold the seed, prompt and schedule fixed. Compare 2 × 2 against 1 × 1 without a guide mask, using 39 frames or 22 if memory is tight. If only the tiled result distorts the eyes or mouth, try a grid that keeps the face in one tile. For a centred portrait, one tile across and two down removes the vertical seam. Check where the horizontal seam falls. If the face still spans two tiles, compare 160 or 192 px of overlap.

## Auto tiles
With both axes set to 0, Arbor can use fewer, larger tiles for a single synchronized reference video. This applies to dynamic VRAM on CUDA cards with at least 15 GiB of VRAM and native Model Sparse Attention, with a prebuilt H3 layout and no guide frames or guide mask. Arbor estimates the number of video, reference, prompt and audio tokens. Short clips can fit in a single pass. If the larger tiles run out of memory, Arbor retries with the standard grid.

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
Connect the source video to **MiniMax H3 Reference to Video**. For a reference of the same duration and within 3% of the target aspect ratio, each tile uses the matching crop and the corresponding visual tokens in the prompt. The text keeps its original positions even across context windows. Other references go to each tile in full.

If lettering appears inside a tile, check the same frame in the source. When only a video is connected, try a short refinement prompt referring to `<Video 1>` and leave out references to disconnected images. Keep the first pass unchanged. With **Model Sparse Attention**, statistics are kept separately for each tile and time window. Bypass sparse attention in a separate short run to isolate its effect.
