"""Compose same-seed CPS video recordings at their original playback rate."""
import argparse
from contextlib import ExitStack
from collections import deque
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("clips", nargs="+", help="Label=path.mp4")
    options = parser.parse_args()
    if options.output.exists():
        raise FileExistsError(options.output)
    clips = [item.split("=", 1) for item in options.clips]
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        readers = [stack.enter_context(imageio.get_reader(path, format="FFMPEG")) for _, path in clips]
        if any(not np.isclose(reader.get_meta_data()["fps"], 10) for reader in readers):
            raise ValueError("Expected common CPS Push-T 10 fps recordings")
        streams = [iter(reader) for reader in readers]
        frames = deque([next(stream, None) for stream in streams])
        if any(frame is None for frame in frames):
            raise ValueError("Empty input video")
        output = stack.enter_context(imageio.get_writer(options.output, fps=10, codec="libx264"))
        while True:
            panels = []
            for (name, _), frame in zip(clips, frames, strict=True):
                panel = np.full((frame.shape[0] + 32, frame.shape[1], 3), (18, 27, 38), np.uint8)
                panel[32:] = frame
                cv2.putText(panel, name, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, .6,
                            (225, 240, 246), 1, cv2.LINE_AA)
                panels.append(panel)
            output.append_data(np.concatenate(panels, axis=1))
            next_frames = [next(stream, None) for stream in streams]
            if all(frame is None for frame in next_frames):
                break
            frames = deque(next_frame if next_frame is not None else previous
                           for next_frame, previous in zip(next_frames, frames, strict=True))


if __name__ == "__main__":
    main()
