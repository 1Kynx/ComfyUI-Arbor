"""Run with ComfyUI's embedded Python and the path to ComfyUI as the first argument."""

import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])

import numpy as np
import torch
from comfy.cli_args import args

args.cpu = True
import folder_paths
from comfy_api.latest import InputImpl, Types
from arbor import media, nodes_image


def test_video_grid_cell_size():
    cell = next(i for i in nodes_image.VideoGrid.define_schema().inputs if i.id == "cell_size")
    assert cell.default == 0
    clips = [torch.zeros(2, 24, 64, 3), torch.ones(2, 48, 32, 3)]
    with tempfile.TemporaryDirectory() as tmp, patch.object(folder_paths, "get_temp_directory", return_value=tmp):
        # With no gap, the two cells use the widest and tallest inputs. A saved 512 still sets the long side.
        for size, expected in [(cell.default, (128, 48)), (512, (1024, 384))]:
            grid, = nodes_image.VideoGrid.execute(clips, "fit", size, 0, 8, "dark", False, 24, "none").result
            assert grid.get_dimensions() == expected


def test_video_grid():
    images = torch.linspace(0, 1, 41)[:, None, None, None].expand(-1, 16, 16, 3)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "short.mp4")
        src = (np.full((16, 16, 3), value, np.uint8) for value in (0, 255))
        media.encode_mp4(src, 2, 12, 16, 16, None, path=path)
        video = InputImpl.VideoFromFile(path)
        component = InputImpl.VideoFromComponents(Types.VideoComponents(images=images, frame_rate=Fraction(24)))

        def capture(frames, count, fps, width, height, audio):
            assert fps == 24 and audio is None
            frames = list(frames)
            assert len(frames) == len(images)
            assert [int(frame[8, 8, 0]) for frame in frames] == (images[:, 0, 0, 0] * 255).round().tolist()
            for x in range(24, width, 16):
                assert all(frame[8, x, 0] < 5 for frame in frames[:2])
                assert all(frame[8, x, 0] > 250 for frame in frames[2:])
            return path

        # Include more files than the live decoder limit. Ignore misleading frame count metadata.
        with patch.object(media, "encode_mp4", capture), patch.object(video, "get_frame_count", return_value=200):
            nodes_image.VideoGrid.execute([component] + [video] * 17, "fit", 16, 0, 8, "dark", False, 0, "none")


if __name__ == "__main__":
    test_video_grid_cell_size()
    test_video_grid()
    print("video grid streaming: OK")
