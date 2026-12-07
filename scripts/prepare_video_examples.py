import argparse
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", compression=ZIP_STORED) as archive:
        for clip in sorted(Path("examples/videos").glob("*.mp4")):
            video = cv2.VideoCapture(str(clip))
            try:
                fps = video.get(cv2.CAP_PROP_FPS)
                count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
                assert fps > 0 and count > 0, clip
                sampled = []
                stride = max(1, int(fps))
                index = 0
                while video.grab():
                    if index % stride == 0:
                        ok, frame = video.retrieve()
                        if ok:
                            is_png, encoded = cv2.imencode(".png", frame)
                            assert is_png, (clip, index)
                            sampled.append((index, encoded.tobytes()))
                    index += 1
                assert sampled, clip
                decoded_count = index
                picks = np.linspace(0, len(sampled) - 1, min(5, len(sampled)), dtype=int)
                paths = []
                for pick in picks:
                    index, encoded = sampled[pick]
                    name = f"{clip.stem}/{index:05d}.png"
                    archive.writestr(name, encoded)
                    paths.append(name)
                manifest[clip.stem] = {"paths": paths, "fps": fps, "source_frames": decoded_count}
                print(clip.name, len(paths), flush=True)
            finally:
                video.release()
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
