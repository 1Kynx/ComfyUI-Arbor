# Region Redraw for MiniMax H3

Repair masked details in a finished video, including faces, hands and objects. You can also replace a masked subject using a reference picture.

## Inputs

- **images** · *IMAGE*  
  The finished video's frames.
- **model** · *MODEL*  
  The H3 model, after its LoRAs. Connect it before Tiled Refine: a crop needs no tiling.
- **clip** · *CLIP*  
  The H3 text encoder.
- **vae** · *VAE*  
  The H3 video VAE.
- **masks** · *MASK, optional*  
  One mask per frame. To repair several tracked objects separately, connect the native SAM3 Track to Mask output here, enter their IDs (e.g. `5,9`) in its `object_indices`, and set group size to 0. Subject masks take precedence where they overlap.
- **subject_masks** · *MASK × N, optional, grows as you connect*  
  One mask per subject. Each is filtered by max_size and redrawn separately using the reference of the same number, or the prompt when no reference is connected. Subject masks take precedence over ordinary masks.
- **subject_references** · *IMAGE × N, optional, grows as you connect*  
  Use `<Picture 1>` for the matching subject. Before H3 encoding, Lanczos enlarges small pictures proportionally until the short edge reaches `refine_size` or the long edge reaches twice that size. Dimensions align to 32 pixels. Larger pictures keep H3’s native sizing. Motion references are unchanged.
- **audio** · *AUDIO / LATENT, optional*  
  Optional soundtrack starting at frame 0, or a MiniMax H3 audio or AV latent. All regions use the same timeline at 24 fps. Leave disconnected for silent sampling.
- **audio VAE** `audio_vae` · *VAE, optional*  
  Connect the MiniMax H3 audio VAE for raw AUDIO. A pre-encoded H3 latent needs no audio VAE.
- **sampler** · *SAMPLER*  
  From KSamplerSelect, as on a custom sampler. Tested with `lcm`.
- **sigmas** · *SIGMAS*  
  New nodes use every supplied step. Set the starting sigma and number of steps upstream. For two steps, try `0.7, 0.494118, 0` in Manual Sigmas.
- **prompt** · *STRING*  
  Describe the masked detail in H3's prompt format. The default follows the source appearance, motion and style for faces, hands and other subjects. With a subject reference, `<Picture 1>` is that subject's picture. Include `<Video 1>` to use the same subject's source crop as a motion reference.
- **seed** · *INT*  
  Noise seed, fixed at 0 by default. Each crop adds an offset based on its processing order. When several crops share a sampling pass, it uses the first crop's seed.
- **refine_size** · *INT*  
  Short edge of the redraw canvas for one region, rounded to the nearest multiple of 32. The default is 480 pixels. A shared crop can use a larger canvas. The subject keeps its aspect ratio at frame edges.
- **context** · *FLOAT*  
  Preferred crop size relative to the region (1.0–6.0, default 2.5). For a tight crop, set context to 1.0 and grow to 0. The crop can still include background to preserve the canvas aspect ratio, stabilize motion and fit the mask edges.
- **max_size** · *INT*  
  Long-edge limit for the bounding box of an ordinary or subject mask, in source pixels (16–2048, default 480). A track qualifies when its 10th percentile is at or below the limit. The same size filter applies to subjects with a reference picture.
- **group_size** · *INT*  
  At the default 0, H3 samples each crop window independently. A positive value limits the width and height of a shared crop in source pixels. Nearby regions can share a canvas of up to 1536 pixels, and compatible crop windows can share a sampling pass.
- **min_frames** · *INT, optional*  
  Skip sections with this many tracked frames or fewer after size filtering and its transition. Each region is counted separately before crops are grouped or split into sampling windows. Missing detections do not count. The range is 0–362 frames. The default of 5 skips sections of 1–5 frames. Set 0 to disable the length filter.
- **paste** · *COMBO (mask · bbox)*  
  `mask` follows the selection on each source frame. With zero mask growth, feathering stays inside the selection and an empty frame gets no repair. `bbox` uses a steady rectangle around the region.
- **grow** · *FLOAT*  
  Expands the outline used for sampling and pasting, even when both feather values are 0. Measured as a fraction of region size in source pixels. New nodes default to 0.15. In mask mode the outline grows by a uniform Euclidean distance.
- **sampling feather** `feather` · *FLOAT*  
  Width of the transition around the sampling mask, as a fraction of region size. New nodes default to 0 for hard sampling. A higher value softens the transition in the decoded crop.
- **temporal_blend** · *INT, optional*  
  Maximum number of tracked frames above max_size to use for a transition at a size crossing. The default is 8. Set to 0 to stop the repair at the size limit. Applies to ordinary and subject masks.
- **paste feather** `image_feather` · *FLOAT, optional*  
  Width of the blend back into the original pixels, measured inward from the grown outline as a fraction of region size. Range 0 to 0.5, default 0.05. Set 0 for a hard paste edge. With a fixed seed and cached crops, changing just this value skips sampling and VAE decoding.

## Outputs

- **images** · *IMAGE*  
  The video with the regions redrawn and pasted back at the source resolution.
- **original_clips** · *IMAGE ×N*  
  One source clip per crop at the sampling size, in report order. Cached in CPU memory on the first run.
- **refined_clips** · *IMAGE ×N*  
  The matching crops straight from the H3 VAE decoder, with the sampled edge, before alignment and compositing. Connect after a run to read the cached frames.
- **report** · *STRING*  
  One line per region with its number, frames, position, size and repair status, followed by the crops in playback order.

## What it is for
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
