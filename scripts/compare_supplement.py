import argparse
import json
from pathlib import Path

import numpy as np


def relative_rotation_degrees(reference, candidate):
    product = candidate.astype(np.float64) @ reference.astype(np.float64).swapaxes(-1, -2)
    skew = np.stack((product[..., 2, 1] - product[..., 1, 2],
                     product[..., 0, 2] - product[..., 2, 0],
                     product[..., 1, 0] - product[..., 0, 1]), axis=-1)
    trace = np.trace(product, axis1=-2, axis2=-1)
    return np.rad2deg(np.arctan2(np.linalg.norm(skew, axis=-1), trace - 1))


def point_p95(reference, candidate):
    delta = candidate.astype(np.float64) - reference
    return float(np.percentile(np.linalg.norm(delta, axis=-1), 95))


def compare_case(reference, candidate):
    for key in ("image_paths", "input_sha256"):
        np.testing.assert_array_equal(reference[key], candidate[key])
    keys = ("depth", "world_points", "pose_enc", "extrinsic", "intrinsic")
    optional = ("depth_conf", "world_points_conf", "unprojected_points")
    shapes_verified_at_source = (json.loads(str(reference["verified_shapes"]))
                                 if "verified_shapes" in reference else {})
    for key in (*keys, *optional):
        if key in reference:
            assert reference[key].shape == candidate[key].shape, key
            assert np.isfinite(reference[key]).all(), key
        else:
            assert shapes_verified_at_source[key] == list(candidate[key].shape), key
        assert np.isfinite(candidate[key]).all(), key
    original_depth = reference["depth"].astype(np.float64)
    depth_delta = candidate["depth"].astype(np.float64) - original_depth
    valid_depth = original_depth > 0
    assert valid_depth.any()

    if "unprojected_points" in reference:
        reference_unprojected = reference["unprojected_points"]
    else:
        from vggt.utils.geometry import unproject_depth_map_to_point_map
        reference_unprojected = unproject_depth_map_to_point_map(
            reference["depth"][0], reference["extrinsic"][0], reference["intrinsic"][0]
        )
    assert np.isfinite(reference_unprojected).all()
    depth_absrel = np.abs(depth_delta[valid_depth]) / np.maximum(original_depth[valid_depth], 1e-6)
    ar, br = (data["extrinsic"][..., :3] for data in (reference, candidate))
    result = {
        "frames": len(reference["image_paths"]),
        "image_paths": reference["image_paths"].tolist(),
        "input_sha256": str(reference["input_sha256"]),
        "depth_absrel_percent": float(100 * depth_absrel.mean()),
        "depth_rmse": float(np.sqrt(np.mean(depth_delta[valid_depth] ** 2))),
        "depth_valid_pixel_count": int(valid_depth.sum()),
        "direct_point_distance_p95": point_p95(reference["world_points"], candidate["world_points"]),
        "unprojected_point_distance_p95": point_p95(reference_unprojected, candidate["unprojected_points"]),
        "max_rotation_difference_deg": float(relative_rotation_degrees(ar, br).max()),
    }
    if result["frames"] == 1:
        assert all("track" not in data for data in (reference, candidate))
        return result

    for key in ("track", "vis", "conf", "query_points"):
        assert reference[key].shape == candidate[key].shape, key
        assert np.isfinite(reference[key]).all() and np.isfinite(candidate[key]).all(), key
    np.testing.assert_array_equal(reference["query_points"], candidate["query_points"])
    # Tracking starts from the same queries in the first frame. Score target frames only.
    av, bv = (data["vis"][0, 1:] >= 0.5 for data in (reference, candidate))
    endpoint_distance = np.linalg.norm(candidate["track"][0, 1:].astype(np.float64)
                                       - reference["track"][0, 1:], axis=-1)
    common = av & bv
    result["tracking"] = {
        "query_count": len(reference["query_points"]),
        "target_point_count": int(common.size),
        "both_visible_count": int(common.sum()),
        "visibility_agreement_percent": float(100 * (av == bv).mean()),
        "distance_p50_px_common": float(np.median(endpoint_distance[common])) if common.any() else None,
        "distance_p95_px_common": float(np.percentile(endpoint_distance[common], 95)) if common.any() else None,
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = sorted(path for path in args.reference.glob("*.npz")
                   if path.stem != "video_synthetic_motion")
    candidates = {path.stem for path in args.candidate.glob("*.npz")
                  if path.stem != "video_synthetic_motion"}
    assert len(cases) == 17 and {path.stem for path in cases} == candidates
    comparison = {}
    for path in cases:
        with (np.load(path) as reference,
              np.load(args.candidate / path.name) as candidate):
            comparison[path.stem] = compare_case(reference, candidate)
        result = comparison[path.stem]
        print(path.stem, result["frames"], f'{result["depth_absrel_percent"]:.4f}%',
              result.get("tracking"), flush=True)
    assert sum("tracking" in result for result in comparison.values()) == 13
    args.output.write_text(json.dumps({"cases": comparison}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
