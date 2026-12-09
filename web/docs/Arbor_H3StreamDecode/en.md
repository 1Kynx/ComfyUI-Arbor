# Streaming Decode for MiniMax H3

Decode a merged MiniMax H3 latent in short blocks and write the video as frames become available.

## Inputs

- **Latent** `samples` · *LATENT*  
  One H3 video or AV latent. Merge the sampler’s latent list before decoding.
- **Video VAE** `vae` · *VAE*  
  The matching MiniMax H3 video VAE for the final resolution.
- **Audio** `audio` · *AUDIO, optional*  
  Optional full-length mono or stereo audio. For AV latents, supply the decoded audio separately.
- **Frames per decode** `decode_frames` · *INT*  
  Limit the latent input per block, measured in video frames. Default 39. Try 22 for lower memory use. Independent of the sampling context.
- **Frame rate** `fps` · *FLOAT, optional*  
  Playback frames per second. Keep 24 for the original H3 timing. Changing this changes the duration without interpolating frames or stretching audio.
- **Bit depth** `bit_depth` · *COMBO (auto · 8 · 10), optional*  
  Auto selects 8-bit for sRGB or 10-bit for HDR. The encoder may fall back to a supported depth.
- **Color space** `color_space` · *COMBO (sRGB · HDR · HDR PQ), optional*  
  Choose the color space of the decoded frames. Leave sRGB for standard H3 output. HDR and HDR PQ require corresponding HDR input.
- **Chroma subsampling** `chroma_subsampling` · *COMBO (auto · 444 · 422 · 420 · none), optional*  
  444 keeps full color detail, 422 halves horizontal color resolution and 420 halves both axes. Both auto and none use the codec default.
- **Codec** `codec` · *COMBO (auto · h264 · av1 · prores), optional*  
  Auto writes H.264 MP4. AV1 also uses MP4. For ProRes, select MOV and ProRes in Save Video.
- **CRF** `crf` · *INT, optional*  
  Lower values retain more detail and usually produce larger files. Default 18. H.264 accepts 0–51 and AV1 accepts 0–63. ProRes ignores CRF.

## Outputs

- **Video** `video` · *VIDEO*  
  Temporary video file. Connect directly to Save Video and save before clearing temporary files.

## Long clips
1. Connect the second sampler’s latent list to **Split and Merge for MiniMax H3**. Match the length and overlap used for splitting.
2. Connect its merged latent and the video VAE here. A single unsplit H3 latent can also go straight in.
3. Connect **Video** to **Save Video**. Set both format and codec to auto for H.264 and AV1. For ProRes, select MOV and ProRes. These settings let the saver reuse the encoded stream.

## Timing and quality
Keep **24 fps** for H3 audio sync. Higher frame rates play the same frames faster. Under **Advanced**, the default output is H.264 MP4 at CRF 18 with 8-bit sRGB and 4:2:0 chroma. ProRes and 4:4:4 or 4:2:2 chroma require ComfyUI 0.44 or later.

The native H3 MT decoder blends five overlapping frames with the original VAE weights before clipping pixel values. Sol and other decoders may show motion changes at block boundaries. Converting the output back to a full image batch can exhaust memory again.
