# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple

import monai
import nibabel as nib
import numpy as np
import torch
import torch.distributed as dist
from monai.transforms import Compose
from monai import transforms as mt
from monai.utils import set_determinism

from .diff_model_setting import initialize_distributed, load_config, setup_logging
from .utils import define_instance, dynamic_infer

from monai.inferers.inferer import SlidingWindowInferer

# Known keys in your PET/CT schema
KNOWN_IMAGE_KEYS = ["image", "image2", "image3", "image4","label", "label2"]
KNOWN_LABEL_KEYS = ["label", "label2"]

# Set the random seed for reproducibility
set_determinism(seed=0)

def create_transforms(dim: tuple = None, intensity_mode: str = "ct") -> Compose:
    load_block = [
        mt.LoadImaged(keys="image"),
        mt.EnsureChannelFirstd(keys="image"),
        mt.Orientationd(keys="image", axcodes="RAS",labels=(('L','R'),('P','A'),('I','S'))),#labels=(('L','R'),('P','A'),('I','S'))
    ]

    if dim is None:
        return Compose(load_block)

    post: List = []
    if intensity_mode.lower() == "ct":
        post.append(mt.ScaleIntensityRanged(keys="image", a_min=-1000, a_max=1000,
                                            b_min=0.0, b_max=1.0, clip=True))
    elif intensity_mode.lower() == "pet":
        post.append(mt.ScaleIntensityRanged(keys="image", a_min=0, a_max=40,
                                            b_min=0.0, b_max=1.0, clip=True))
    # keep NumPy all the way
    return Compose(load_block + post)


def round_number(number: int, base_number: int = 128) -> int:
    """
    Round the number to the nearest multiple of the base number, with a minimum value of the base number.

    Args:
        number (int): Number to be rounded.
        base_number (int): Number to be common divisor.

    Returns:
        int: Rounded number.
    """
    new_number = max(round(float(number) / float(base_number)), 1.0) * float(base_number)
    return int(new_number)


def _abs_or_join(root: str, p: str) -> str:
    """Return absolute path; resolve relative to root if needed."""
    return p if os.path.isabs(p) else os.path.join(root, p)


def parse_key_list(value: str | None, all_flag: bool, known: List[str], default_if_empty: List[str]) -> List[str]:
    """
    Turn a comma-separated string or 'use all' flag into a concrete key list.
    """
    if all_flag:
        # unique while preserving order
        return list(dict.fromkeys(known))
    if not value:
        return default_if_empty
    keys = [k.strip() for k in value.split(",") if k.strip()]
    return keys if keys else default_if_empty


def load_records(
    data_list_path: str,
    data_base_dir: str,
    image_keys: List[str],
    label_keys: List[str],
) -> List[Dict]:
    """
    Load records from the JSON data list.
    Expands the "training" list into per-image items, carrying labels from the same entry.

    Returns list of dicts with:
      {
        "abs_path": <absolute path to image>,
        "rel_path": <path relative to data_base_dir if possible>,
        "source_key": <which key the image came from>,
        "labels": {<label_key>: value, ...},
        "modality": "ct" | "pet" | "ct" (fallback)
      }
    """
    with open(data_list_path, "r") as file:
        json_data = json.load(file)

    # Training embeddings are the diffusion model's training set.  Fall back
    # to validation only for manifests that contain no training split (for
    # example, an inference-only manifest).
    rows = list(json_data.get("training") or json_data.get("validation", []))
    items: List[Dict] = []
    for rec in rows:
        # Collect labels from the same record
        print(f"Processing record with keys: {list(rec.keys())}")
        print(f"  Image keys present: {[k for k in image_keys if k in rec]}")

        lbls = {}
        for lk in label_keys:
            if lk in rec:
                lbls[lk] = rec[lk]

        for ik in image_keys:
            print(f"  Checking image key: {ik}")
            p = rec.get(ik)
            print(f"    Path: {p}")
            if not p:
                continue
            print(f"    Found path for key '{ik}': {p}")
            abs_p = _abs_or_join(data_base_dir, p)
            print(f"  Found image for key '{ik}': {abs_p}")
            if not os.path.isfile(abs_p):
                print(f"    Warning: file does not exist, skipping.")
                continue
            try:
                rel_p = os.path.relpath(abs_p, start=data_base_dir)

            except ValueError:
                rel_p = p  # if on another drive, etc.
                print(f"    Note: cannot relativize path, using original.")
                print(f"    rel_p: {rel_p}")

            key_lower = ik.lower()
            rel_lower = rel_p.lower()
            print("abs_p:",abs_p)
            # --- detect label volumes ---
            if ik in label_keys or "multi_label" in rel_lower or "label" in rel_lower or 'SEG' in abs_p:
                modality = "label"

            # --- PET ---
            elif "suv.nii.gz" in rel_lower or "suv_aligned" in rel_lower or 'SUV' in abs_p:
                modality = "pet"

            # --- CT ---
            elif "ctres.nii.gz" in rel_lower or "ctres_aligned" in rel_lower  or 'CT' in abs_p:
                modality = "ct"

            # --- fallback ---
            else:
                modality = "ct"
            print(f"Loaded record for key '{ik}': {rel_p} (modality: {modality})")
            items.append(
                {
                    "abs_path": abs_p,
                    "rel_path": rel_p,
                    "source_key": ik,
                    "labels": lbls.copy(),
                    "modality": modality,
                }
            )
        print(f"Expanded record with {len(image_keys)} image keys to {len(items)} items so far.")
        print(f"  Example item: {items[-1] if items else 'N/A'}")

    return items


import math

@torch.inference_mode()
def encode_volume_sliding_window(
    image_5d: torch.Tensor,
    model: torch.nn.Module,
    device: torch.device,
    roi_size: Tuple[int, int, int] = (128, 128, 128),
    overlap: float = 0.25,
    sw_batch_size: int = 1,
) -> torch.Tensor:
    """
    Sliding-window encoder for very large 3D volumes to avoid OOM.

    Args:
        image_5d: torch.Tensor with shape (1, 1, D, H, W) on `device`, dtype fp16/fp32.
        model:    module exposing `encode_stage_2_inputs(x)` -> latent (B, Cz, Dz, Hz, Wz)
        device:   torch.device
        roi_size: input patch size in voxels (D, H, W)
        overlap:  fractional overlap between 0 and <1 (e.g., 0.25 => 25% overlap)
        sw_batch_size: how many patches to encode per forward pass

    Returns:
        Latent tensor with shape (1, Cz, Dz, Hz, Wz) on CPU (float16).
    """
    assert image_5d.ndim == 5 and image_5d.shape[0] == 1 and image_5d.shape[1] == 1, \
        "Expected shape (1,1,D,H,W)."

    B, C, D, H, W = image_5d.shape
    pd, ph, pw = roi_size

    # --- 1) Probe the model on a (clamped) center patch to learn the downsample factor ---
    cd0 = min(pd, D)
    ch0 = min(ph, H)
    cw0 = min(pw, W)
    sd = (D - cd0) // 2
    sh = (H - ch0) // 2
    sw = (W - cw0) // 2
    probe = image_5d[:, :, sd:sd+cd0, sh:sh+ch0, sw:sw+cw0]

    with torch.amp.autocast(
        device_type="cuda",
        enabled=(device.type == "cuda"),
        dtype=torch.float16,
        cache_enabled=False,
    ):
        z_probe = model.encode_stage_2_inputs(probe)

    # infer integer spatial downsample factor f = in/out per dimension
    _, cz, dz0, hz0, wz0 = z_probe.shape
    fz_d = max(cd0 // dz0, 1)
    fz_h = max(ch0 // hz0, 1)
    fz_w = max(cw0 // wz0, 1)
    # sanity: require consistent integer factors
    for nin, nout, name in [(cd0, dz0, "D"), (ch0, hz0, "H"), (cw0, wz0, "W")]:
        if nin % nout != 0:
            raise RuntimeError(
                f"Non-integer downsample factor along {name}: in={nin}, out={nout}. "
                "Adjust roi_size so that (roi_size / latent_size) is an integer."
            )

    # latent canvas size (ceil to cover the right/bottom/back edges)
    Dz = math.ceil(D / fz_d)
    Hz = math.ceil(H / fz_h)
    Wz = math.ceil(W / fz_w)

    # output & weights on CPU (to save GPU mem); accumulate then normalize
    out_latent = torch.zeros((1, cz, Dz, Hz, Wz), dtype=torch.float32, device="cpu")
    out_weight = torch.zeros_like(out_latent)

    # precompute Gaussian-like weights in latent space for blending overlaps
    def _make_weight(shape_3d: Tuple[int, int, int]) -> torch.Tensor:
        # simple separable tent window in 3D latent space
        dz, hz, wz = shape_3d
        def tent(n):
            x = torch.linspace(-1, 1, n)
            return (1 - x.abs()).clamp_min(0)
        wz_d = tent(dz)[:, None, None]
        wz_h = tent(hz)[None, :, None]
        wz_w = tent(wz)[None, None, :]
        w = wz_d * wz_h * wz_w
        return w
    # weight for the *latent* patch size produced by one input roi
    latent_patch_shape = (pd // fz_d, ph // fz_h, pw // fz_w)
    base_weight = _make_weight(latent_patch_shape).to(dtype=torch.float32, device="cpu")

    # strides in input space
    sd_in = max(int(pd * (1.0 - overlap)), 1)
    sh_in = max(int(ph * (1.0 - overlap)), 1)
    sw_in = max(int(pw * (1.0 - overlap)), 1)

    # sliding window ranges (inclusive starts)
    d_starts = list(range(0, max(D - pd, 0) + 1, sd_in))
    h_starts = list(range(0, max(H - ph, 0) + 1, sh_in))
    w_starts = list(range(0, max(W - pw, 0) + 1, sw_in))
    # ensure we cover the tail exactly
    if d_starts[-1] != D - pd:
        d_starts.append(max(D - pd, 0))
    if h_starts[-1] != H - ph:
        h_starts.append(max(H - ph, 0))
    if w_starts[-1] != W - pw:
        w_starts.append(max(W - pw, 0))

    # --- 2) Iterate patches (optionally batched) ---
    batch_imgs: List[torch.Tensor] = []
    batch_meta: List[Tuple[int, int, int]] = []

    def _flush_batch():
        nonlocal batch_imgs, batch_meta
        if not batch_imgs:
            return
        x = torch.stack(batch_imgs, dim=0).to(device=device, non_blocking=True)
        with torch.amp.autocast(
            device_type="cuda",
            enabled=(device.type == "cuda"),
            dtype=torch.float16,
            cache_enabled=False,
        ):
            z = model.encode_stage_2_inputs(x)   # (B, cz, dz, hz, wz)
        z = z.to("cpu", dtype=torch.float32)

        for i, (ds, hs, ws) in enumerate(batch_meta):
            dzs, hzs, wzs = ds // fz_d, hs // fz_h, ws // fz_w
            z_i = z[i]  # (cz, dz, hz, wz)
            dz_i, hz_i, wz_i = z_i.shape[-3:]
            out_latent[0, :, dzs:dzs+dz_i, hzs:hzs+hz_i, wzs:wzs+wz_i] += z_i * base_weight[:dz_i, :hz_i, :wz_i]
            out_weight[0, :, dzs:dzs+dz_i, hzs:hzs+hz_i, wzs:wzs+wz_i] += base_weight[:dz_i, :hz_i, :wz_i]

        # free as we go
        del x, z
        batch_imgs.clear()
        batch_meta.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for ds in d_starts:
        for hs in h_starts:
            for ws in w_starts:
                de, he, we = ds + pd, hs + ph, ws + pw
                patch = image_5d[:, :, ds:de, hs:he, ws:we]  # always exact roi_size (tail handled by starts)
                batch_imgs.append(patch.squeeze(0))  # (1,C,pd,ph,pw) -> (C,pd,ph,pw); we'll stack to (B, C, D, H, W)
                batch_meta.append((ds, hs, ws))
                if len(batch_imgs) >= sw_batch_size:
                    _flush_batch()

    _flush_batch()

    # avoid divide by zero
    mask = out_weight > 0
    out_latent[mask] = out_latent[mask] / out_weight[mask]
    out_latent[~mask] = 0

    # (1, cz, Dz, Hz, Wz) -> fp16 CPU for consistency with rest of pipeline
    return out_latent.to(dtype=torch.float16)


def process_file(
    record: Dict,
    args: argparse.Namespace,
    autoencoder: torch.nn.Module,
    device: torch.device,
    plain_transforms: Compose,
    logger: logging.Logger,
) -> Dict | None:
    """
    Process a single record to create latent embedding and return a manifest row.

    Returns:
        dict or None: {
            "embedding_path": <str>,
            "source_path": <str>,
            "rel_source_path": <str>,
            "labels": {...},
            "source_key": <str>,
            "modality": <str>,
            "dim": [D,H,W],
            "spacing": [sx,sy,sz]
        }
    """
    abs_input_path = record["abs_path"]
    rel_path = record["rel_path"]
    modality = record.get("modality", "ct")

    # Build output path mirroring the input structure
    out_filename_base = rel_path.replace(".nii.gz", "").replace(".nii", "")
    out_filename = os.path.join(args.embedding_base_dir, out_filename_base + "_emb.nii.gz")
    print(f"Processing {rel_path} -> {out_filename}")

    # If exists, still return a manifest row so labels are preserved for training
    if os.path.isfile(out_filename):
        return {
            "embedding_path": out_filename,
            "source_path": abs_input_path,
            "rel_source_path": rel_path,
            "labels": record.get("labels", {}),
            "source_key": record.get("source_key"),
            "modality": modality,
            "dim": None,
            "spacing": None,
        }

    # Read header with plain transforms to get dim/spacing
    test_data = {"image": abs_input_path}
    """transformed_data = create_transforms(dim=None, intensity_mode="none")(test_data)
    nda = transformed_data["image"]

    dim = [int(nda.meta["dim"][i]) for i in range(1, 4)]
    spacing = [float(nda.meta["pixdim"][i]) for i in range(1, 4)]"""
    hdr = nib.load(abs_input_path).header
    dim = list(map(int, hdr.get_data_shape()))  # (H,W,D) or (X,Y,Z) depending on file
    pixdim = hdr.get_zooms()[:3]
    spacing = [float(p) for p in pixdim]


    logger.info(f"{rel_path} | old dim: {dim}, old spacing: {spacing}")

    # Round dimensions up to the configured multiple.
    #new_dim = tuple(round_number(int(dim[i])) for i in range(1, 4))
    new_dim = tuple(round_number(int(x)) for x in dim)

    # Per-modality intensity policy
    intensity_mode = "ct" if modality == "ct" else ("pet" if modality == "pet" else "ct")
    intensity_mode = "label" if modality == "label" else intensity_mode

    new_transforms = create_transforms(new_dim, intensity_mode=intensity_mode)

    new_data = new_transforms(test_data)
    nda_image = new_data["image"]

    new_affine = nda_image.meta["affine"].numpy()
    nda_image = nda_image.numpy().squeeze()

    logger.info(f"{rel_path} | new dim: {nda_image.shape}, intensity: {intensity_mode}")

    autoencoder.eval()

    try:
        out_path = Path(out_filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Saving embedding to: {out_filename}")

        # Ensure contiguous before torch.as_tensor to avoid an extra copy
        nda_image = np.ascontiguousarray(nda_image)

        with torch.inference_mode():  # <- no autograd, huge memory saver
            with torch.amp.autocast(
                device_type="cuda",
                enabled=(device.type == "cuda"),
                dtype=torch.float16,        # bf16 also OK if your GPU supports it (same memory)
                cache_enabled=False
            ):
                # Move as fp16 directly; avoid .float() (fp32) on GPU
                pt_nda = torch.as_tensor(nda_image, dtype=torch.float16, device=device).unsqueeze(0).unsqueeze(0)

                # ---- Sliding-window encode to avoid OOM ----
                """z_sw = encode_volume_sliding_window(
                    image_5d=pt_nda,
                    model=autoencoder,
                    device=device,
                    roi_size=(128, 128, 128),   # tune per your GPU
                    overlap=0.25,               # 25% overlap blends seams & improves quality
                    sw_batch_size=2,            # increase if you have headroom
                )"""
                pt_nda = torch.from_numpy(nda_image).float().to(device).unsqueeze(0).unsqueeze(0)

                # Forward through autoencoder's stage-2 encoder to get latent z.
                inferer = SlidingWindowInferer(
                    roi_size=[160, 160, 160],
                    sw_batch_size=4,
                    progress=True,
                    mode="gaussian",
                    overlap=0.4,
                    sw_device=device,
                    device=device,
                )
                z_sw = dynamic_infer(inferer, autoencoder.encode_stage_2_inputs, pt_nda)
                logger.info(f"z (SW): {tuple(z_sw.shape)}, {z_sw.dtype}")

                # Move to numpy for saving (D,H,W,C) layout
                out_nda = z_sw.squeeze(0).cpu().numpy().transpose(1, 2, 3, 0)

                print(f"Saving embedding with shape {out_nda.shape}, dtype {out_nda.dtype}")

                out_img = nib.Nifti1Image(out_nda.astype(np.float32), affine=new_affine)
                nib.save(out_img, out_filename)

                # Explicit frees help with long loops
                del pt_nda, z_sw, out_nda
                if device.type == "cuda":
                    torch.cuda.empty_cache()


            return {
                "embedding_path": out_filename,
                "source_path": abs_input_path,
                "rel_source_path": rel_path,
                "labels": record.get("labels", {}),
                "source_key": record.get("source_key"),
                "modality": modality,
                "dim": dim,
                "spacing": spacing,
            }
    except Exception as e:
        logger.error(f"Error processing {rel_path}: {e}")
        return None


@torch.inference_mode()
def diff_model_create_training_data(
    env_config_path: str,
    model_config_path: str,
    model_def_path: str,
    num_gpus: int,
    json_image_keys: str | None = None,
    json_label_keys: str | None = None,
    use_all_image_keys: bool = False,
    use_all_label_keys: bool = False,
    embedding_manifest: str | None = None,
    device_key: str = "cuda",
) -> None:
    """
    Create training data for the diffusion model.

    New options:
      - json_image_keys / use_all_image_keys: select which image keys to expand.
      - json_label_keys / use_all_label_keys: select which label keys to carry.
      - embedding_manifest: path to write a manifest mapping embeddings to labels/metadata.

    If keys are not provided, defaults are backward compatible with the original script
    (i.e., uses only the 'image' key and ignores labels).
    """
    args = load_config(env_config_path, model_config_path, model_def_path)

    # CLI overrides (if provided) attach to args
    if json_image_keys is not None:
        setattr(args, "json_image_keys", json_image_keys)
    if json_label_keys is not None:
        setattr(args, "json_label_keys", json_label_keys)
    setattr(args, "use_all_image_keys", bool(use_all_image_keys))
    setattr(args, "use_all_label_keys", bool(use_all_label_keys))
    if embedding_manifest is not None:
        setattr(args, "embedding_manifest", embedding_manifest)

    local_rank, world_size, device = initialize_distributed(num_gpus=num_gpus,device_key=device_key)
    logger = setup_logging("creating training data")
    logger.info(f"Using device {device} (rank {local_rank}/{world_size})")

    autoencoder = define_instance(args, "autoencoder_def").to(device)
    try:
        checkpoint_autoencoder = torch.load(args.trained_autoencoder_path, weights_only=True)
        autoencoder.load_state_dict(checkpoint_autoencoder)
    except Exception:
        logger.error("The trained_autoencoder_path does not exist!")

    Path(args.embedding_base_dir).mkdir(parents=True, exist_ok=True)

    # Resolve key selections
    image_keys = parse_key_list(
        getattr(args, "json_image_keys", None),
        getattr(args, "use_all_image_keys", False),
        KNOWN_IMAGE_KEYS,
        default_if_empty=["image"],
    )
    label_keys = parse_key_list(
        getattr(args, "json_label_keys", None),
        getattr(args, "use_all_label_keys", False),
        KNOWN_LABEL_KEYS,
        default_if_empty=[],
    )
    logger.info(f"Image keys: {image_keys}")
    logger.info(f"Label keys: {label_keys}")
    print(f"Embedding base dir: {args.embedding_base_dir}")
    print(f"Trained autoencoder path: {args.trained_autoencoder_path}")

    print("Image keys:", image_keys)
    print("Label keys:", label_keys)
    # Expand datalist into per-image records with labels
    print("image keys ",image_keys)

    records = load_records(args.json_data_list, args.data_base_dir, image_keys, label_keys)
    logger.info(f"Expanded to {len(records)} image records.")

    plain_transforms = create_transforms(dim=None, intensity_mode="none")

    # Process records (distributed)
    my_manifest: List[Dict] = []
    for i, rec in enumerate(records):
        if i % world_size != local_rank:
            continue
        out_row = process_file(rec, args, autoencoder, device, plain_transforms, logger)
        if out_row is not None:
            my_manifest.append(out_row)

    # Gather manifest rows to rank 0
    if dist.is_initialized():
        # Serialize lists as JSON bytes and all_gather
        payload = json.dumps(my_manifest).encode("utf-8")
        payload_tensor = torch.tensor(list(payload), dtype=torch.uint8, device=device)
        size_tensor = torch.tensor([payload_tensor.numel()], dtype=torch.long, device=device)
        sizes = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(world_size)]
        dist.all_gather(sizes, size_tensor)
        max_size = int(torch.stack(sizes).max().item())
        send_buf = torch.zeros(max_size, dtype=torch.uint8, device=device)
        send_buf[: payload_tensor.numel()] = payload_tensor
        recv_bufs = [torch.zeros(max_size, dtype=torch.uint8, device=device) for _ in range(world_size)]
        dist.all_gather(recv_bufs, send_buf)

        if dist.get_rank() == 0:
            merged: List[Dict] = []
            for buf, sz in zip(recv_bufs, sizes):
                n = int(sz.item())
                if n == 0:
                    continue
                s = bytes(buf[:n].tolist()).decode("utf-8")
                merged.extend(json.loads(s))
            my_manifest = merged

    # Rank 0 writes manifest
    if (not dist.is_initialized()) or dist.get_rank() == 0:
        manifest_path = getattr(args, "embedding_manifest", None) or os.path.join(
            args.embedding_base_dir, "embeddings_manifest.json"
        )
        Path(os.path.dirname(manifest_path)).mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w") as f:
            json.dump(my_manifest, f, indent=2)
        logger.info(f"Wrote manifest: {manifest_path} with {len(my_manifest)} rows.")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diffusion Model Training Data Creation (with labels & key selection)")
    parser.add_argument(
        "--env_config",
        type=str,
        default="./configs/environment_maisi_diff_model_fold0.json",
        help="Path to environment configuration file",
    )
    parser.add_argument(
        "--model_config",
        type=str,
        default="./configs/config_maisi_diff_model_fold0.json",
        help="Path to model training/inference configuration",
    )
    parser.add_argument(
        "--model_def", type=str, default="./configs/config_maisi.json", help="Path to model definition file"
    )
    parser.add_argument("--num_gpus", type=int, default=1, help="Number of GPUs to use for distributed training")
    # New optional controls
    parser.add_argument(
        "--json_image_keys",
        type=str,
        default=None,
        help=f"Comma-separated image keys to load (e.g. 'image2-CT2,image4-CT1'). Known: {KNOWN_IMAGE_KEYS}",
    )
    parser.add_argument(
        "--json_label_keys",
        type=str,
        default=None,
        help=f"Comma-separated label keys to load (e.g. 'label-target,label2-baseline'). Known: {KNOWN_LABEL_KEYS}",
    )
    parser.add_argument("--use_all_image_keys", action="store_true", help="Use all known image keys.")
    parser.add_argument("--use_all_label_keys", action="store_true", help="Use all known label keys.")
    parser.add_argument(
        "--embedding_manifest",
        type=str,
        default=None,
        help="Where to save a manifest JSON listing embeddings and labels (default under embedding_base_dir).",
    )
    parser.add_argument(
        "--device_key",
        type=str,
        default=None,
        help="Where to save a manifest JSON listing embeddings and labels (default under embedding_base_dir).",
    )

    args = parser.parse_args()
    diff_model_create_training_data(
        env_config_path=args.env_config,
        model_config_path=args.model_config,
        model_def_path=args.model_def,
        num_gpus=args.num_gpus,
        json_image_keys=args.json_image_keys,
        json_label_keys=args.json_label_keys,
        use_all_image_keys=args.use_all_image_keys,
        use_all_label_keys=args.use_all_label_keys,
        embedding_manifest=args.embedding_manifest,
        device_key=args.device_key,
    )
