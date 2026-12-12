#!/usr/bin/env python3
"""
Fixed-size crop/pad preprocessing for NIfTI volumes listed in a split JSON.

This is a minimally adapted version of the previous preprocessing script so it can
work directly with the new JSON produced by the split-generation code.

Key points:
  - Reads records from one or more JSON sections: training / validation / testing
  - Expects the paths in the JSON to be relative to --data-root
  - Saves results under --out_root while preserving the same relative folder structure
  - Applies the same crop/pad plan to all keys in a record so CT/SUV/mask stay aligned
  - NO resampling / interpolation

Dependencies: SimpleITK, numpy

Example:
  python create_new_data_miccai_v4_from_split_json.py \
    --json ./data/REPLACE_WITH_LOCAL_PATH \
    --data-root ./data/REPLACE_WITH_LOCAL_PATH \
    --out_root ./data/REPLACE_WITH_LOCAL_PATH \
    --splits training,validation,testing \
    --keys image,image2,label \
    --label_keys label \
    --min_pad_keys image2 \
    --target_zyx 512,256,256 \
    --z_mode center
"""
import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import SimpleITK as sitk


# -------------------- IO helpers --------------------
def resolve(root: Optional[str], p: str) -> str:
    return os.path.join(root, p) if (root and p and not os.path.isabs(p)) else p


def out_path_for(in_path: str, out_root: str) -> str:
    # Preserve subfolders exactly as they appear in the JSON relative path.
    return os.path.join(out_root, in_path)


def ensure_parent_dir(p: str):
    os.makedirs(os.path.dirname(p), exist_ok=True)


def load_image(path: str) -> sitk.Image:
    return sitk.ReadImage(path)


def compute_min_intensity(img: sitk.Image) -> float:
    f = sitk.StatisticsImageFilter()
    f.Execute(img)
    return float(f.GetMinimum())


def copy_metadata(src: sitk.Image, dst: sitk.Image) -> None:
    for k in src.GetMetaDataKeys():
        try:
            dst.SetMetaData(k, src.GetMetaData(k))
        except Exception:
            pass


def image_size_xyz(img: sitk.Image) -> Tuple[int, int, int]:
    # SimpleITK order is (X, Y, Z)
    sz = list(img.GetSize())
    if len(sz) < 3:
        sz += [1] * (3 - len(sz))
    return (int(sz[0]), int(sz[1]), int(sz[2]))


# -------------------- crop/pad planning --------------------
def compute_crop_pad_plan(
    curr_xyz: Tuple[int, int, int],
    target_xyz: Tuple[int, int, int],
    z_mode: str,
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
    """
    Compute a crop/pad plan for a given input size to reach target size.
    Returns: crop_index_xyz, crop_size_xyz, pad_lower_xyz, pad_upper_xyz
    """
    cx, cy, cz = curr_xyz
    tx, ty, tz = target_xyz

    # ---- Crop plan ----
    crop_index = [0, 0, 0]
    crop_size = [cx, cy, cz]

    # Center crop X/Y if needed
    if cx > tx:
        crop_index[0] = (cx - tx) // 2
        crop_size[0] = tx
    if cy > ty:
        crop_index[1] = (cy - ty) // 2
        crop_size[1] = ty

    # Z crop if needed
    if cz > tz:
        if z_mode == "keep_last":
            crop_index[2] = cz - tz
        elif z_mode == "keep_first":
            crop_index[2] = 0
        elif z_mode == "center":
            crop_index[2] = (cz - tz) // 2
        else:
            raise ValueError(f"Unknown z_mode={z_mode}. Use keep_last|keep_first|center.")
        crop_size[2] = tz

    # Size after crop
    post_crop = (crop_size[0], crop_size[1], crop_size[2])

    # ---- Pad plan ----
    pad_lower = [0, 0, 0]
    pad_upper = [0, 0, 0]

    # Center pad X/Y if needed
    if post_crop[0] < tx:
        d = tx - post_crop[0]
        pad_lower[0] = d // 2
        pad_upper[0] = d - pad_lower[0]
    if post_crop[1] < ty:
        d = ty - post_crop[1]
        pad_lower[1] = d // 2
        pad_upper[1] = d - pad_lower[1]

    # Z pad if needed
    if post_crop[2] < tz:
        d = tz - post_crop[2]
        if z_mode == "keep_last":
            pad_lower[2] = d
            pad_upper[2] = 0
        elif z_mode == "keep_first":
            pad_lower[2] = 0
            pad_upper[2] = d
        elif z_mode == "center":
            pad_lower[2] = d // 2
            pad_upper[2] = d - pad_lower[2]
        else:
            raise ValueError(f"Unknown z_mode={z_mode}. Use keep_last|keep_first|center.")

    return (tuple(crop_index), tuple(crop_size), tuple(pad_lower), tuple(pad_upper))


def apply_crop_pad(
    img: sitk.Image,
    crop_index_xyz: Tuple[int, int, int],
    crop_size_xyz: Tuple[int, int, int],
    pad_lower_xyz: Tuple[int, int, int],
    pad_upper_xyz: Tuple[int, int, int],
    pad_value: float,
) -> sitk.Image:
    if any(ci != 0 for ci in crop_index_xyz) or crop_size_xyz != image_size_xyz(img):
        img = sitk.RegionOfInterest(img, size=list(crop_size_xyz), index=list(crop_index_xyz))

    if any(p != 0 for p in pad_lower_xyz) or any(p != 0 for p in pad_upper_xyz):
        img = sitk.ConstantPad(img, list(pad_lower_xyz), list(pad_upper_xyz), constant=float(pad_value))

    return img


# -------------------- per-record processing --------------------
def parse_const_pad_map(pairs: List[str]) -> Dict[str, float]:
    """
    Parse repeated --const_pad entries like: key=value
    Example: --const_pad image=-1000 --const_pad image2=0
    """
    out: Dict[str, float] = {}
    for s in pairs or []:
        if "=" not in s:
            raise ValueError(f"--const_pad must be key=value, got: {s}")
        k, v = s.split("=", 1)
        out[k.strip()] = float(v)
    return out


def preprocess_record(
    item: dict,
    data_root: Optional[str],
    out_root: str,
    keys: List[str],
    label_keys: List[str],
    min_pad_keys: List[str],
    const_pad_map: Dict[str, float],
    target_zyx: Tuple[int, int, int],
    z_mode: str,
) -> None:
    """
    Apply a shared crop/pad plan to all keys in this record.
    """
    tz, ty, tx = target_zyx
    target_xyz = (tx, ty, tz)

    ref_key, ref_rel, ref_img = None, None, None
    for k in keys:
        rel = item.get(k)
        if not rel:
            continue
        full = resolve(data_root, rel)
        if os.path.exists(full):
            ref_key, ref_rel = k, rel
            ref_img = load_image(full)
            break

    if ref_img is None:
        print("[WARN] No existing files found for record; skipping.")
        return

    ref_size = image_size_xyz(ref_img)
    crop_idx, crop_sz, pad_lo, pad_hi = compute_crop_pad_plan(ref_size, target_xyz, z_mode=z_mode)

    print(
        f"[PLAN] ref_key={ref_key} ref={ref_rel} size={ref_size} -> target(XYZ)={target_xyz} "
        f"crop_idx={crop_idx} crop_sz={crop_sz} pad_lo={pad_lo} pad_hi={pad_hi} (z_mode={z_mode})"
    )

    for k in keys:
        rel = item.get(k)
        if not rel:
            continue

        src_path = resolve(data_root, rel)
        dst_path = out_path_for(rel, out_root)

        if not os.path.exists(src_path):
            print(f"[WARN] Missing source: {src_path}")
            continue

        try:
            img = load_image(src_path)

            this_size = image_size_xyz(img)
            use_crop_idx, use_crop_sz, use_pad_lo, use_pad_hi = crop_idx, crop_sz, pad_lo, pad_hi
            if this_size != ref_size:
                print(
                    f"[WARN] {rel} size {this_size} != ref size {ref_size}. "
                    "Recomputing crop/pad plan for this key (alignment may be affected)."
                )
                use_crop_idx, use_crop_sz, use_pad_lo, use_pad_hi = compute_crop_pad_plan(
                    this_size, target_xyz, z_mode=z_mode
                )

            is_label = k in label_keys

            if k in const_pad_map:
                pad_val = const_pad_map[k]
            elif is_label:
                pad_val = 0.0
            elif k in min_pad_keys:
                pad_val = compute_min_intensity(img)
            else:
                pad_val = 0.0

            out = apply_crop_pad(img, use_crop_idx, use_crop_sz, use_pad_lo, use_pad_hi, pad_value=pad_val)
            copy_metadata(img, out)

            ensure_parent_dir(dst_path)
            sitk.WriteImage(out, dst_path)
            print(f"[OK] Wrote: {dst_path}  (key={k}, pad={pad_val})")
        except Exception as e:
            print(f"[ERROR] Failed {src_path} -> {dst_path}: {e}")


# -------------------- main --------------------
def main():
    parser = argparse.ArgumentParser(
        description="Fixed-size crop+pad preprocessing (NO resampling) for NIfTI volumes listed in a split JSON."
    )
    parser.add_argument("--json", required=True, help="Path to split JSON.")
    parser.add_argument(
        "--data-root",
        "--root",
        dest="data_root",
        required=True,
        help="Root directory to prepend to relative paths stored in the JSON.",
    )
    parser.add_argument("--out_root", required=True, help="Output root directory (subfolders preserved).")
    parser.add_argument(
        "--splits",
        default="training,validation,testing",
        help="Comma-separated JSON sections to process. Default: training,validation,testing",
    )

    parser.add_argument(
        "--keys",
        required=True,
        help="Comma-separated keys to process per record, e.g. image,image2,label",
    )
    parser.add_argument(
        "--label_keys",
        default="label,label2",
        help="Comma-separated keys that are labels/masks (pad value = 0).",
    )
    parser.add_argument(
        "--min_pad_keys",
        default="image2,image4",
        help="Comma-separated keys whose pad value should be the per-volume minimum intensity.",
    )
    parser.add_argument(
        "--const_pad",
        action="append",
        default=[],
        help="Override pad value for a key as key=value. Repeatable. Example: --const_pad image=-1000",
    )
    parser.add_argument(
        "--target_zyx",
        default="512,256,256",
        help="Target size as Z,Y,X (default: 512,256,256).",
    )
    parser.add_argument(
        "--z_mode",
        default="center",
        choices=["keep_last", "keep_first", "center"],
        help="How to crop/pad along Z when enforcing target Z. Default: center.",
    )

    args = parser.parse_args()

    keys = [k.strip() for k in args.keys.split(",") if k.strip()]
    label_keys = [k.strip() for k in args.label_keys.split(",") if k.strip()]
    min_pad_keys = [k.strip() for k in args.min_pad_keys.split(",") if k.strip()]
    const_pad_map = parse_const_pad_map(args.const_pad)
    selected_splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    valid_splits = {"training", "validation", "testing"}
    invalid_splits = [s for s in selected_splits if s not in valid_splits]
    if invalid_splits:
        print(
            f"ERROR: Invalid split(s): {invalid_splits}. Choose from training, validation, testing.",
            file=sys.stderr,
        )
        sys.exit(1)

    target_zyx = tuple(int(x) for x in args.target_zyx.split(","))
    if len(target_zyx) != 3:
        print("ERROR: --target_zyx must be three integers: Z,Y,X (e.g., 512,256,256).", file=sys.stderr)
        sys.exit(1)

    with open(args.json, "r") as f:
        data = json.load(f)

    entries = []
    for split_name in selected_splits:
        split_entries = data.get(split_name, [])
        if not isinstance(split_entries, list):
            print(f"ERROR: JSON field '{split_name}' is not a list.", file=sys.stderr)
            sys.exit(1)
        print(f"[INFO] Loaded {len(split_entries)} records from split '{split_name}'.")
        entries.extend(split_entries)

    if len(entries) == 0:
        print("ERROR: No records found in the selected split(s).", file=sys.stderr)
        sys.exit(1)

    for idx, item in enumerate(entries):
        rec_id = item.get("id") or item.get(keys[0]) or f"record_{idx}"
        print(f"\n=== Record {idx}: {rec_id} ===")
        preprocess_record(
            item=item,
            data_root=args.data_root,
            out_root=args.out_root,
            keys=keys,
            label_keys=label_keys,
            min_pad_keys=min_pad_keys,
            const_pad_map=const_pad_map,
            target_zyx=target_zyx,
            z_mode=args.z_mode,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
