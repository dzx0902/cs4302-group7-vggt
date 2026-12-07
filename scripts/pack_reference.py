import json
from pathlib import Path
import tarfile
import tempfile
import sys

import numpy as np

source, target = map(Path, sys.argv[1:])
target.parent.mkdir(parents=True, exist_ok=True)
expected = {
    "images_kitchen", "images_llff_fern", "images_llff_flower", "images_room",
    "images_single_cartoon", "images_single_oil_painting", "pair_kitchen",
    "pair_llff_fern", "pair_llff_flower", "video_Colosseum", "video_fern",
    "video_great_wall", "video_kitchen", "video_pyramid", "video_room",
    "video_single_cartoon", "video_single_oil_painting",
}
paths = sorted(path for path in source.glob("*.npz") if path.stem in expected)
assert {path.stem for path in paths} == expected
omit = {"unprojected_points", "depth_conf", "world_points_conf"}
archive_path = target.with_suffix(".tar.tmp")
with tempfile.TemporaryDirectory(dir=target.parent) as temp, tarfile.open(archive_path, "w") as archive:
    temp = Path(temp)
    for path in paths:
        with np.load(path) as data:
            arrays = {key: data[key] for key in data.files}
            for key, array in arrays.items():
                if np.issubdtype(array.dtype, np.number):
                    assert np.isfinite(array).all(), (path, key)
            selected = {key: array for key, array in arrays.items() if key not in omit}
            selected["verified_shapes"] = np.array(json.dumps({key: list(arrays[key].shape) for key in omit}))
            output = temp / path.name
            np.savez_compressed(output, **selected)
            archive.add(output, arcname=path.name)
            output.unlink()
            print(path.stem, flush=True)
archive_path.replace(target)
print(target, target.stat().st_size, flush=True)
