# Mask Track Preview

Preview a white mask over the full frame or follow it in a crop. Output the frames and the preview video.

## Inputs

- **images** · *IMAGE*  
  Connect an image or a batch of video frames in playback order.
- **mask** · *MASK*  
  Connect one mask per frame or one mask for the whole clip. The mask can have a different resolution.
- **opacity** · *FLOAT*  
  White overlay strength from 0 to 1, default 0.5. At 0 the mask still guides the crop and the image stays clean.
- **frame rate** `fps` · *FLOAT*  
  Playback speed for the MP4, default 24 fps. All input frames are kept.
- **expand** · *FLOAT*  
  0 shows the full frame. Positive values follow the mask's typical aspect ratio. At 0.10 the target margin is 10% per side, where space permits. The mask itself stays unchanged.

## Outputs

- **images** · *IMAGE*  
  One image per source frame, with the same crop and overlay as the preview, before video compression.
- **video** · *VIDEO*  
  The silent preview MP4 at the selected frame rate. Connect it directly to Video Grid or Save Video.

## Check a tracked mask
Connect the images from Get Video Components and the mask from SAM3 Track to Mask. Use the same frame rate as your video. Set **expand** to 0 to check the whole shot or try 0.10 to inspect the edges up close.

## Export clean crops
Set **opacity** to 0. The framing stays the same and the overlay disappears from both the video and the image output. Use the player to download the temporary MP4.

## Multiple objects
SAM3 Track to Mask combines IDs such as `0,1` into one mask per frame. To get separate crops, supply a ComfyUI list of independent mask sequences. Each list item produces one image batch and one video.

## Framing
Each frame gets one box around all selected objects. The preview uses Region Redraw's small-region filter and smoothing to follow the subject continuously across cuts. Filtering affects framing only. The overlay uses the original mask. Frames without detections use the previous selection as a guide, or the first visible selection at the beginning. An empty mask sequence shows the full frame.

The median box aspect ratio sets one shape for the clip. A tall bottle in a wide video gets a portrait crop. The crop stays close to the mask center and shifts inward at the source edges. If several objects need more space, the aspect ratio adjusts to fit them all.

Cropped outputs use even dimensions for video encoding. Full-frame image outputs retain their original dimensions. Only the MP4 repeats the last row or column if needed.
