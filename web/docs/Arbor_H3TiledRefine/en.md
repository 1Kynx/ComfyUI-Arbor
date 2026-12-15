# Tiled Refine for MiniMax H3

Sample the MiniMax H3 starting latent in overlapping spatial tiles to reduce memory use. Each tile keeps the whole time window and all reference pictures. Guides, denoise masks and matching reference videos are cropped to the tile. Predictions are blended at each step.

## Inputs

- **model** · *MODEL*  
  A MiniMax H3 model, after its LoRAs and attention patches (Chunk FeedForward, Block Sparse Attention).
- **tiles_x** · *INT*  
  Tiles across. Set both axes to 0 for automatic sizing. Sparse attention can use fewer tiles with reference pictures or one synchronized video. Set both to 1 to disable splitting.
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
