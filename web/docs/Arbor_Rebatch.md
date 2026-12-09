# Split and Merge for MiniMax H3

Split one clip into MiniMax H3 windows or merge a list of processed windows using the same length and overlap.

## Inputs

- **Input** `media` · *IMAGE / LATENT*  
  Connect an image batch, an H3 video latent or an H3 AV latent. One clip is split or passed through if it fits. A list of two or more windows is merged in order.
- **Context length** `context_length` · *INT*  
  Window length in video frames. Default 124, minimum 22, step 17.
- **Context overlap** `context_overlap` · *INT*  
  Shared video frames between adjacent windows. Default and minimum 5, step 17. Limited to context length minus 17.
- **Blend overlaps** `blend` · *BOOLEAN*  
  Merge only. Pyramid weights favor the center of each window. Turn off to cut at the middle of each overlap if motion causes ghosting.

## Outputs

- **Batches** `batches` · *IMAGE / LATENT ×N*  
  A native list of the input type. One batch per window when splitting, one complete batch after merging.

## Two-pass sampling
1. Split the first pass’s AV latent once. Use the same output for both paths. VAE-decode the video for the reference node’s `ref_video` and upscale the latents for the second sampler.
2. If you only use conditioning from **MiniMax H3 Reference to Video**, set `length` to the context length. If you also use its empty latent, connect the batch count from `GetImageSize` to `length` so the final window gets its actual length.
3. Merge the second sampler’s **LATENT** output before VAE Decode to avoid keeping all decoded windows alongside the final image batch. Match length and overlap on both nodes and keep the windows in order. With 362 frames, **124 / 5** gives three equal windows.

For long high-resolution clips, connect the merged latent to **Streaming Decode for MiniMax H3**, then **Save Video**. Regular VAE Decode can still allocate a full video worth of pixels. Already decoded images can be merged directly if they fit in memory.

## Window placement
Length and overlap round down to the nearest 17n + 5. Each window advances by length minus overlap. The last window keeps only the remaining frames. For 243 frames, **124 / 5** gives two windows of 124 and **124 / 39** gives 124, 124 and 73. For 1,450 frames, **260 / 22** gives six windows of 260.

Image batches keep their exact length without padding. H3 Reference to Video can trim unaligned images at the end. Split the H3 latent before decoding to keep even the last window aligned.
