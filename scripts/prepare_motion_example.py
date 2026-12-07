import json
from pathlib import Path
import sys
from zipfile import ZIP_STORED, ZipFile
from io import BytesIO

import numpy as np
from PIL import Image

root = Path(sys.argv[1])
height, width = 350, 518
rng = np.random.default_rng(197)
background = np.asarray(Image.fromarray(rng.integers(30, 210, (35, 52, 3), dtype=np.uint8)).resize(
    (width, height), Image.Resampling.BILINEAR
))
patch = np.asarray(Image.fromarray(rng.integers(20, 240, (44, 56, 3), dtype=np.uint8)).resize(
    (220, 166), Image.Resampling.NEAREST
))
manifest = {"synthetic_motion": {"paths": []}}
with ZipFile(root / "synthetic-motion-input.zip", "w", compression=ZIP_STORED) as archive:
    for frame in range(5):
        image = background.copy()
        x, y = 145 + frame * 8, 90 + frame * 4
        image[y:y+166, x:x+220] = patch
        buffer = BytesIO()
        Image.fromarray(image).save(buffer, format="PNG")
        name = f"synthetic_motion/{frame:02}.png"
        archive.writestr(name, buffer.getvalue())
        manifest["synthetic_motion"]["paths"].append(name)
    archive.writestr("manifest.json", json.dumps(manifest))
