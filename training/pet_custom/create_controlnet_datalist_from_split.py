#!/usr/bin/env python3
import argparse
import glob
import json
import os
from pathlib import Path

import nibabel as nib


def _to_rel_under_base(path_in: str, base_dir: str) -> str:
    p = os.path.normpath(path_in)
    b = os.path.normpath(base_dir)

    if not os.path.isabs(p):
        return p.replace("\\", "/").lstrip("/")

    try:
        rel = os.path.relpath(p, b)
        if not rel.startswith(".."):
            return rel.replace("\\", "/")
    except Exception:
        pass

    parts = p.replace("\\", "/").split("/")
    tail = "/".join(parts[-3:]) if len(parts) >= 3 else "/".join(parts)
    return tail.lstrip("/")


def _add_emb_suffix(filename: str) -> str:
    name = os.path.basename(filename)
    if name.endswith("_emb.nii.gz") or name.endswith("_emb.nii"):
        return name
    if name.endswith(".nii.gz"):
        return name[:-7] + "_emb.nii.gz"
    if name.endswith(".nii"):
        return name[:-4] + "_emb.nii"
    root, ext = os.path.splitext(name)
    return f"{root}_emb{ext}"


def _find_embedding_for_image(image_rel_or_abs: str, data_base_dir_images: str, embedding_base_dir: str) -> str:
    rel_image_path = _to_rel_under_base(image_rel_or_abs, data_base_dir_images)
    rel_dir = os.path.dirname(rel_image_path)
    image_name = os.path.basename(rel_image_path)
    emb_name = _add_emb_suffix(image_name)

    cand = os.path.join(embedding_base_dir, rel_dir, emb_name)
    if os.path.exists(cand):
        return os.path.abspath(cand)

    emb_dir = os.path.join(embedding_base_dir, rel_dir)
    if os.path.isdir(emb_dir):
        root = image_name
        if root.endswith(".nii.gz"):
            root = root[:-7]
            patt = os.path.join(emb_dir, f"{root}_emb.nii.gz")
            if os.path.exists(patt):
                return os.path.abspath(patt)
        elif root.endswith(".nii"):
            root = root[:-4]
            patt = os.path.join(emb_dir, f"{root}_emb.nii")
            if os.path.exists(patt):
                return os.path.abspath(patt)

        base_no_ext = image_name
        if base_no_ext.endswith(".nii.gz"):
            base_no_ext = base_no_ext[:-7]
        elif base_no_ext.endswith(".nii"):
            base_no_ext = base_no_ext[:-4]
        candidates = sorted(glob.glob(os.path.join(emb_dir, f"{base_no_ext}*emb*.nii*")))
        if candidates:
            return os.path.abspath(candidates[0])

    raise FileNotFoundError(
        "Could not find embedding for image.\n"
        f"  image (in): {image_rel_or_abs}\n"
        f"  image (rel): {rel_image_path}\n"
        f"  expected emb: {cand}\n"
        f"  hint: embeddings should mirror the image tree under embedding_base_dir and use the '_emb' suffix."
    )


def _read_dim_spacing_from_sidecar(emb_path: str):
    sidecar = emb_path + ".json"
    if os.path.exists(sidecar):
        with open(sidecar, "r") as f:
            j = json.load(f)
        return (
            j.get("dim"),
            j.get("spacing"),
            j.get("top_region_index"),
            j.get("bottom_region_index"),
        )
    img = nib.load(emb_path)
    dim = list(img.shape[:3])
    spacing = list(map(float, img.header.get_zooms()[:3]))
    return dim, spacing, None, None


def _abs_or_join(base: str, p: str) -> str:
    return os.path.abspath(p if os.path.isabs(p) else os.path.join(base, p))


def _build_entries(items, data_root, embedding_root, image_key, label_key, include_body_region,
                   default_top_region=(0, 1, 0, 0), default_bottom_region=(0, 0, 1, 0)):
    out_list = []
    seen_images = set()

    for it in items:
        if image_key not in it or label_key not in it:
            continue

        img_abs = _abs_or_join(data_root, it[image_key])
        lbl_abs = _abs_or_join(data_root, it[label_key])

        emb_abs = _find_embedding_for_image(img_abs, data_root, embedding_root)
        try:
            label_emb_abs = _find_embedding_for_image(lbl_abs, data_root, embedding_root)
        except FileNotFoundError:
            print(f"[WARN] label embedding not found for {lbl_abs}; using image embedding instead: {emb_abs}")
            label_emb_abs = emb_abs

        _, spacing, top_r, bot_r = _read_dim_spacing_from_sidecar(emb_abs)
        lbl_img = nib.load(lbl_abs)
        dim = list(lbl_img.shape[:3])

        entry = {
            "image": emb_abs,
            "label": lbl_abs,
            "label_emb": label_emb_abs,
            "image_original": img_abs,
            "fold": int(it.get("fold", 1)),
            "dim": dim,
            "spacing": spacing,
        }

        if include_body_region:
            entry["top_region_index"] = list(top_r) if top_r is not None else list(default_top_region)
            entry["bottom_region_index"] = list(bot_r) if bot_r is not None else list(default_bottom_region)

        if entry["image"] not in seen_images:
            out_list.append(entry)
            seen_images.add(entry["image"])

    return out_list


def main():
    parser = argparse.ArgumentParser(description="Create a ControlNet datalist from the split JSON.")
    parser.add_argument("--split-json", required=True, help="Input split JSON with training/validation/testing.")
    parser.add_argument("--data-root", required=True, help="Root of the mirrored preprocessed dataset referenced by the split JSON.")
    parser.add_argument("--embedding-root", required=True, help="Root of the embedding tree mirroring the dataset structure.")
    parser.add_argument("--output-json", required=True, help="Output ControlNet datalist JSON.")
    parser.add_argument("--image-key", default="image", help="Image key in the split JSON.")
    parser.add_argument("--label-key", default="label", help="Label key in the split JSON.")
    parser.add_argument("--include-body-region", action="store_true", help="Include top/bottom body region indices.")
    args = parser.parse_args()

    with open(args.split_json, "r") as f:
        split = json.load(f)

    train_items = split.get("training", [])
    val_items = split.get("validation", [])

    out = {
        "training": _build_entries(
            train_items, args.data_root, args.embedding_root, args.image_key, args.label_key, args.include_body_region
        ),
        "validation": _build_entries(
            val_items, args.data_root, args.embedding_root, args.image_key, args.label_key, args.include_body_region
        ),
    }

    if not out["training"]:
        raise RuntimeError("No valid training entries were built. Check split JSON keys, data-root, and embedding-root.")

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(out, f, indent=4)

    print(f"Wrote {len(out['training'])} training and {len(out['validation'])} validation entries to {args.output_json}")


if __name__ == "__main__":
    main()
