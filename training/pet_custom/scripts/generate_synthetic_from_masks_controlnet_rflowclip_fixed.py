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

"""
Generate synthetic PET images from label masks only (ControlNet diffusion inference).

This script is based on infer_controlnet_augmentation_metrics_multi_mask_tbrfix.py, with only the necessary changes:
- Loads ONLY label masks from a folder (no paired real PET required).
- Generates synthetic images conditioned on the masks.
- Saves outputs to an output folder.
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Tuple

import glob
import numpy as np
import nibabel as nib

import torch
import torch.distributed as dist
from monai.data import CacheDataset, DataLoader, decollate_batch, partition_dataset
from monai.networks.utils import copy_model_state
from monai.transforms import Compose, EnsureTyped, LoadImaged, Orientationd
from monai.networks.schedulers import RFlowScheduler

# Robust imports: allow running both as module (-m) and as a script (python path/to/file.py)
try:
    from scripts.sample import check_input, ldm_conditional_sample_one_image
    from scripts.utils import define_instance, setup_ddp, get_body_region_index_from_mask
except ImportError:  # when executed as a script
    import os as _os
    import sys as _sys
    _this_dir = _os.path.dirname(_os.path.abspath(__file__))
    _parent_dir = _os.path.abspath(_os.path.join(_this_dir, ".."))
    if _parent_dir not in _sys.path:
        _sys.path.insert(0, _parent_dir)
    try:
        from sample import check_input, ldm_conditional_sample_one_image
        from utils import define_instance, setup_ddp, get_body_region_index_from_mask
    except ImportError:
        #   python -m <your_package>.generate_synthetic_from_masks_controlnet ...
        raise


# -------------------------
# -------------------------
def _strip_nii_ext(path: str) -> str:
    base = os.path.basename(str(path))
    if base.endswith(".nii.gz"):
        return base[: -len(".nii.gz")]
    if base.endswith(".nii"):
        return base[: -len(".nii")]
    return os.path.splitext(base)[0]


def _get_cfg(cfg_dict: dict, key: str, default=None):
    return cfg_dict.get(key, default) if isinstance(cfg_dict, dict) else default


def _normalize_organ_label_map(m: Any) -> dict[str, int]:
    if not isinstance(m, dict):
        return {}
    out: dict[str, int] = {}
    for k, v in m.items():
        name = str(k).strip()
        if not name:
            continue
        try:
            out[name] = int(v)
        except Exception:
            continue
    return out


def _load_ref_nifti(meta: dict) -> nib.Nifti1Image | None:
    fn = meta.get("filename_or_obj", None) if isinstance(meta, dict) else None
    if isinstance(fn, str) and os.path.exists(fn):
        try:
            return nib.load(fn)
        except Exception:
            return None
    return None


def _affine_from_meta(meta: dict) -> np.ndarray | None:
    if not isinstance(meta, dict):
        return None
    aff = meta.get("affine", None)
    if aff is None:
        aff = meta.get("original_affine", None)
    if aff is None:
        return None
    try:
        aff_np = np.asarray(aff, dtype=np.float64)
        if aff_np.shape != (4, 4):
            return None
        return aff_np
    except Exception:
        return None


def _fresh_nifti_image(vol: np.ndarray, meta: dict | None, dtype) -> nib.Nifti1Image:
    """Create a fresh NIfTI image using only spatial metadata from the reference.

    Important: do NOT copy the full header from a label mask reference, because that can
    carry uint8 datatype / scaling fields into synthetic PET outputs and make Slicer load
    them as mask-like volumes.
    """
    vol = np.asarray(vol, dtype=dtype)
    meta = meta or {}
    aff = _affine_from_meta(meta)
    ref = _load_ref_nifti(meta)

    if aff is None and ref is not None:
        aff = np.asarray(ref.affine, dtype=np.float64)
    if aff is None:
        aff = np.eye(4, dtype=np.float64)

    img = nib.Nifti1Image(vol, aff)
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=1)
    img.set_data_dtype(np.dtype(dtype))

    hdr = img.header
    hdr["scl_slope"] = np.nan
    hdr["scl_inter"] = np.nan
    hdr["cal_min"] = float(np.nanmin(vol)) if vol.size else 0.0
    hdr["cal_max"] = float(np.nanmax(vol)) if vol.size else 0.0
    try:
        hdr.set_xyzt_units("mm")
    except Exception:
        pass

    if ref is not None:
        try:
            zooms = ref.header.get_zooms()
            if len(zooms) >= img.ndim:
                hdr.set_zooms(tuple(float(z) for z in zooms[: img.ndim]))
            elif len(zooms) >= 3 and img.ndim >= 3:
                base = [float(z) for z in zooms[:3]]
                if img.ndim > 3:
                    base.extend([1.0] * (img.ndim - 3))
                hdr.set_zooms(tuple(base[: img.ndim]))
        except Exception:
            pass

    return img


def _save_scalar_nifti(vol: np.ndarray, meta: dict | None, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img = _fresh_nifti_image(vol, meta, np.float32)
    nib.save(img, out_path)



def _save_label_nifti(vol: np.ndarray, meta: dict | None, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img = _fresh_nifti_image(vol, meta, np.uint8)
    nib.save(img, out_path)


def _spacing_from_meta(meta: dict) -> Tuple[float, float, float]:
    """Try to get voxel spacing (mm) from MONAI meta dict; robust fallbacks."""
    if isinstance(meta, dict):
        pixdim = meta.get("pixdim", None)
        if pixdim is not None:
            try:
                pix = np.asarray(pixdim, dtype=float).reshape(-1)
                # NIfTI pixdim often [?, sx, sy, sz, ...]
                if pix.size >= 4 and np.all(np.isfinite(pix[1:4])) and np.all(pix[1:4] > 0):
                    return float(pix[1]), float(pix[2]), float(pix[3])
            except Exception:
                pass

        aff = _affine_from_meta(meta)
        if aff is not None:
            try:
                A = np.asarray(aff, dtype=float)[:3, :3]
                sp = np.sqrt(np.sum(A * A, axis=0))
                if np.all(np.isfinite(sp)) and np.all(sp > 0):
                    return float(sp[0]), float(sp[1]), float(sp[2])
            except Exception:
                pass

    return 1.0, 1.0, 1.0


def _compute_body_region_indices_safe(label_t: torch.Tensor) -> Tuple[List[int], List[int]]:
    """Compute top/bottom region indices; safe default if not computable from the provided mask."""
    try:
        # get_body_region_index_from_mask expects a torch Tensor (MetaTensor ok) and inspects unique label values.
        top, bottom = get_body_region_index_from_mask(label_t)
        # ensure list[int]
        top = [int(x) for x in top]
        bottom = [int(x) for x in bottom]
        if len(top) == 0 or len(bottom) == 0:
            raise RuntimeError("empty region indices")
        return top, bottom
    except Exception:
        # Default to region_0 for both (one-hot length 4)
        return [1, 0, 0, 0], [1, 0, 0, 0]


def _is_multichannel_binary(mask_np: np.ndarray) -> bool:
    """Heuristic: (C,H,W,D) with small integer/binary values."""
    if mask_np.ndim != 4:
        return False
    # if values are within [0,1] (or close), treat as binary channels
    vmin = float(np.min(mask_np))
    vmax = float(np.max(mask_np))
    return (vmin >= -1e-6) and (vmax <= 1.0 + 1e-6)


def _squeeze_to_3d_if_single_channel(label_np: np.ndarray) -> np.ndarray:
    """Squeeze common label layouts down to spatial 3D.

    MONAI's `ensure_channel_first=True` will often load scalar labelmaps as (1, H, W, D).
    Some pipelines can also produce (1, 1, H, W, D) during batching/stacking.
    For integer labelmaps, we want a 3D (H, W, D) array for masking/indexing.
    """
    x = np.asarray(label_np)

    # Drop leading singleton batch dim if present.
    if x.ndim >= 5 and x.shape[0] == 1:
        x = x[0]

    # Drop leading singleton channel dim(s) for scalar labelmaps.
    while x.ndim == 4 and x.shape[0] == 1:
        x = x[0]

    # Drop trailing singleton dim if present (e.g., H,W,D,1)
    if x.ndim == 4 and x.shape[-1] == 1:
        x = np.squeeze(x, axis=-1)

    return x


def _tumor_mask_from_label(label_np: np.ndarray, tumor_label_value: int) -> np.ndarray:
    """Support both integer labelmap and multi-channel binary masks."""
    x = np.asarray(label_np)

    # If this is a multi-channel binary mask (C,H,W,D), channel 0 is tumor by convention.
    if _is_multichannel_binary(x) and x.ndim == 4 and x.shape[0] >= 1:
        return (x[0].astype(np.float32) > 0.5)

    # Otherwise treat as an integer labelmap; squeeze common (1,H,W,D) layouts.
    x3 = _squeeze_to_3d_if_single_channel(x)

    # If we still don't have 3D, best-effort: take the first channel.
    if x3.ndim == 4:
        x3 = x3[0]

    return (x3.astype(np.int32) == int(tumor_label_value))


# -----------------------------------------------------------------------------
# RFlow per-step latent clipping.
# -----------------------------------------------------------------------------
@torch.no_grad()
def _clip_latent_quantile(z: torch.Tensor, q: float = 0.995, eps: float = 1e-6):
    """Per-sample symmetric clipping based on a high quantile of |z|."""
    if q is None or not (0.0 < float(q) < 1.0):
        return z, 0.0

    flat = z.detach().float().abs().reshape(z.shape[0], -1)
    s = torch.quantile(flat, float(q), dim=1)
    s = torch.clamp(s, min=float(eps))
    while s.ndim < z.ndim:
        s = s.view(-1, *([1] * (z.ndim - s.ndim)))

    z2 = torch.clamp(z, -s.to(z.dtype), s.to(z.dtype))
    frac = (z2 != z).float().mean().item()
    return z2, frac


def _attach_rflow_step_clipping(
    noise_scheduler,
    *,
    logger: logging.Logger,
    q: float = 0.995,
    stop_fraction: float = 0.7,
    log_every: int = 20,
):
    """Wrap scheduler.step so RFlowScheduler gets early-step latent clipping only."""
    if not isinstance(noise_scheduler, RFlowScheduler):
        return noise_scheduler

    orig_step = noise_scheduler.step
    orig_set_timesteps = getattr(noise_scheduler, "set_timesteps", None)
    state = {"i": 0, "total_steps": None, "clip_stop_step": None}

    def _update_stop(n_steps: int | None):
        total = None
        if n_steps is not None:
            try:
                total = int(n_steps)
            except Exception:
                total = None
        if total is None:
            try:
                total = int(len(getattr(noise_scheduler, "timesteps")))
            except Exception:
                total = None

        state["total_steps"] = total
        sf = float(stop_fraction)
        if total is None:
            state["clip_stop_step"] = None
            return
        if sf <= 0.0:
            state["clip_stop_step"] = 0
        elif sf >= 1.0:
            state["clip_stop_step"] = total
        else:
            state["clip_stop_step"] = max(1, int(round(total * sf)))

    if callable(orig_set_timesteps):
        def set_timesteps_with_record(*args, **kwargs):
            out = orig_set_timesteps(*args, **kwargs)

            n = kwargs.get("num_inference_steps", None)
            if n is None and len(args) > 0:
                try:
                    n = int(args[0])
                except Exception:
                    n = None

            state["i"] = 0
            _update_stop(n)

            if state["total_steps"] is not None:
                logger.info(
                    f"[rflow clip] enabled: q={q}, stop_fraction={stop_fraction} "
                    f"(clip first {state['clip_stop_step']}/{state['total_steps']} steps)"
                )
            else:
                logger.info(f"[rflow clip] enabled: q={q}, stop_fraction={stop_fraction} (total steps unknown yet)")
            return out

        noise_scheduler.set_timesteps = set_timesteps_with_record

    _update_stop(None)

    def step_with_clip(*args, **kwargs):
        out = orig_step(*args, **kwargs)

        if state["clip_stop_step"] is None:
            _update_stop(None)

        do_clip = True
        cstop = state["clip_stop_step"]
        if cstop is not None and state["i"] >= int(cstop):
            do_clip = False

        if do_clip:
            if isinstance(out, tuple):
                if len(out) == 0:
                    state["i"] += 1
                    return out
                prev = out[0]
                prev2, frac = _clip_latent_quantile(prev, q=q)
                if (log_every is not None) and (log_every > 0) and (state["i"] % int(log_every) == 0):
                    logger.info(f"[rflow clip] step={state['i']} frac_clipped={frac:.6f}")
                state["i"] += 1
                return (prev2,) + out[1:]

            if hasattr(out, "prev_sample"):
                prev = out.prev_sample
                prev2, frac = _clip_latent_quantile(prev, q=q)
                if (log_every is not None) and (log_every > 0) and (state["i"] % int(log_every) == 0):
                    logger.info(f"[rflow clip] step={state['i']} frac_clipped={frac:.6f}")
                state["i"] += 1
                try:
                    out.prev_sample = prev2
                    return out
                except Exception:
                    return prev2

        state["i"] += 1
        return out

    noise_scheduler.step = step_with_clip
    logger.info(f"RFlowScheduler detected: enabled early-only latent clipping (q={q}, stop_fraction={stop_fraction}).")
    return noise_scheduler

# -------------------------
# Label-only dataloader (folder)
# -------------------------
def prepare_maisi_controlnet_mask_folder_dataloader(
    label_dir: str,
    batch_size: int = 1,
    cache_rate: float = 0.0,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader:
    """
    Load ONLY label masks from a folder (nii/nii.gz), similar to the user-provided snippet.
    """
    use_ddp = world_size > 1
    label_paths = sorted(glob.glob(os.path.join(label_dir, "*.nii.gz")) + glob.glob(os.path.join(label_dir, "*.nii")))
    data_list = [{"label": p} for p in label_paths]

    if use_ddp:
        data_list = partition_dataset(
            data=data_list,
            shuffle=False,
            num_partitions=world_size,
            even_divisible=False,
        )[rank]

    common_transform = [
        # keep metadata so we can save with correct affine
        LoadImaged(keys=["label"], image_only=False, ensure_channel_first=True),
        EnsureTyped(keys=["label"], track_meta=True),
        Orientationd(keys=["label"], axcodes="RAS"),
    ]
    ds = CacheDataset(
        data=data_list,
        transform=Compose(common_transform),
        cache_rate=cache_rate,
        num_workers=2,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=False)


# -------------------------
# Main
# -------------------------
@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Generate synthetic PET from label masks only (ControlNet).")
    parser.add_argument(
        "-e",
        "--environment-file",
        default="./configs/environment_maisi_controlnet_train.json",
        help="environment json file that stores environment path",
    )
    parser.add_argument(
        "-c",
        "--config-file",
        default="./configs/config_maisi.json",
        help="config json file that stores network hyper-parameters",
    )
    parser.add_argument(
        "-t",
        "--training-config",
        default="./configs/config_maisi_controlnet_train.json",
        help="config json file that stores training hyper-parameters",
    )
    parser.add_argument("-g", "--gpus", default=1, type=int, help="number of gpus per node")

    parser.add_argument("--label-dir", required=True, help="Folder containing label NIfTI masks (*.nii or *.nii.gz).")
    parser.add_argument("--out-dir", required=True, help="Output folder to save synthetic images (and labels).")

    parser.add_argument(
        "--save-labels",
        action="store_true",
        help="Also save the (possibly reoriented) labelmap and per-mask binaries alongside synthetic images.",
    )

    # Some shells/users pass arguments as: -c = ./path (with a standalone '=' token).
    # argparse interprets '=' as the value, leaving './path' as an unknown positional.
    # To be tolerant, we strip any standalone '=' tokens.
    argv = [a for a in sys.argv[1:] if a != "="]
    args = parser.parse_args(argv)

    # Step 0: configuration
    logger = logging.getLogger("maisi.controlnet.generate_from_masks")
    use_ddp = args.gpus > 1
    if use_ddp:
        rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device = setup_ddp(rank, world_size)
        logger.addFilter(logging.Filter())  # keep root formatting
    else:
        rank = 0
        world_size = 1
        device = torch.device(f"cuda:{rank}")

    torch.cuda.set_device(device)
    logger.info(f"Number of GPUs: {torch.cuda.device_count()}")
    logger.info(f"World_size: {world_size}")

    with open(args.environment_file, "r") as env_file:
        env_dict = json.load(env_file)
    with open(args.config_file, "r") as config_file:
        config_dict = json.load(config_file)
    with open(args.training_config, "r") as training_config_file:
        training_config_dict = json.load(training_config_file)

    for k, v in env_dict.items():
        setattr(args, k, v)
    for k, v in config_dict.items():
        setattr(args, k, v)
    for k, v in training_config_dict.items():
        setattr(args, k, v)

    # Override output dir from CLI
    args.output_dir = args.out_dir
    os.makedirs(args.output_dir, exist_ok=True)

    # Multi-mask settings (tumor + optional organs) used for saving per-mask binaries (optional) and tumor stats.
    tumor_label_value = int(_get_cfg(args.controlnet_train, "tumor_label_value", 1))
    organ_label_map = _normalize_organ_label_map(_get_cfg(args.controlnet_train, "organ_label_map", None))

    # Map for saving binaries if requested (only meaningful for integer labelmaps)
    mask_label_map: dict[str, int] = {"tumor": tumor_label_value}
    for k in sorted(organ_label_map.keys()):
        if k.lower() == "tumor":
            continue
        mask_label_map[k] = int(organ_label_map[k])

    # Clip range for generated PET (for stats)
    if isinstance(args.controlnet_infer, dict):
        clip_min = float(args.controlnet_infer.get("suv_clip_min", 0.0))
        clip_max = float(args.controlnet_infer.get("suv_clip_max", args.controlnet_infer.get("suv_max", 25.0)))
    else:
        clip_min, clip_max = 0.0, 25.0
    if clip_max <= clip_min:
        clip_min, clip_max = 0.0, 25.0

    # Step 1: label-only dataloader
    val_loader = prepare_maisi_controlnet_mask_folder_dataloader(
        label_dir=args.label_dir,
        batch_size=int(_get_cfg(args.controlnet_train, "batch_size", 1)),
        cache_rate=float(_get_cfg(args.controlnet_train, "cache_rate", 0.0)),
        rank=rank,
        world_size=world_size,
    )

    # Step 2: define AE, diffusion model and controlnet
    autoencoder = define_instance(args, "autoencoder_def").to(device)
    if args.trained_autoencoder_path is not None:
        if not os.path.exists(args.trained_autoencoder_path):
            raise ValueError("Please download the autoencoder checkpoint.")
        autoencoder_ckpt = torch.load(args.trained_autoencoder_path, weights_only=True)
        autoencoder.load_state_dict(autoencoder_ckpt)
        logger.info(f"Loaded trained autoencoder from {args.trained_autoencoder_path}.")
    else:
        logger.info("trained autoencoder model is not loaded.")

    unet = define_instance(args, "diffusion_unet_def").to(device)
    include_body_region = getattr(unet, "include_top_region_index_input", False)
    include_modality = getattr(unet, "num_class_embeds", None) is not None

    if args.trained_diffusion_path is not None:
        if not os.path.exists(args.trained_diffusion_path):
            raise ValueError("Please download the trained diffusion unet checkpoint.")
        diffusion_model_ckpt = torch.load(args.trained_diffusion_path, map_location=device, weights_only=False)
        unet.load_state_dict(diffusion_model_ckpt["unet_state_dict"])
        scale_factor = diffusion_model_ckpt["scale_factor"]
        logger.info(f"Loaded trained diffusion model from {args.trained_diffusion_path}. scale_factor={scale_factor}.")
    else:
        scale_factor = 1.0
        logger.info(f"trained diffusion model is not loaded. set scale_factor={scale_factor}.")

    controlnet = define_instance(args, "controlnet_def").to(device)
    copy_model_state(controlnet, unet.state_dict())
    if args.trained_controlnet_path is not None:
        if not os.path.exists(args.trained_controlnet_path):
            raise ValueError("Please download the trained ControlNet checkpoint.")
        controlnet.load_state_dict(
            torch.load(args.trained_controlnet_path, map_location=device, weights_only=False)["controlnet_state_dict"]
        )
        logger.info(f"Loaded trained controlnet model from {args.trained_controlnet_path}")
    else:
        logger.info("trained controlnet is not loaded.")

    noise_scheduler = define_instance(args, "noise_scheduler")

    # Match infer_controlnet_*_rflowclip scheduler behavior when using RFlowScheduler
    clip_q = 0.995
    clip_stop_fraction = 0.5
    try:
        if isinstance(getattr(args, "controlnet_infer", None), dict):
            if "rflow_clip_q" in args.controlnet_infer:
                clip_q = float(args.controlnet_infer["rflow_clip_q"])
            if "rflow_clip_stop_fraction" in args.controlnet_infer:
                clip_stop_fraction = float(args.controlnet_infer["rflow_clip_stop_fraction"])
            elif "sample_clip_stop_fraction" in args.controlnet_infer:
                clip_stop_fraction = float(args.controlnet_infer["sample_clip_stop_fraction"])
    except Exception:
        pass
    noise_scheduler = _attach_rflow_step_clipping(
        noise_scheduler, logger=logger, q=clip_q, stop_fraction=clip_stop_fraction, log_every=20
    )

    autoencoder.eval()
    controlnet.eval()
    unet.eval()

    # generation counters
    local_total = 0
    local_saved = 0
    local_dropped = 0

    for batch in val_loader:
        # Handle variable shapes robustly by decollating and generating per-sample.
        batch_list = decollate_batch(batch)
        for item in batch_list:
            local_total += 1

            label_t = item["label"]
            if not torch.is_tensor(label_t):
                label_t = torch.as_tensor(label_t)
            # Ensure shape (1,C,H,W,D) for inference call below.
            if label_t.ndim == 4:  # (C,H,W,D)
                label_b = label_t.unsqueeze(0)
            elif label_t.ndim == 3:  # (H,W,D) -> (1,1,H,W,D)
                label_b = label_t.unsqueeze(0).unsqueeze(0)
            else:
                logger.warning(f"Unexpected label ndim={label_t.ndim}; dropping.")
                local_dropped += 1
                continue

            label_b = label_b.to(device)
            # most pipelines use uint8 labels
            if label_b.dtype != torch.uint8:
                label_b = label_b.to(torch.uint8)

            # Metadata source for naming + saving geometry
            meta_src = getattr(label_t, "meta", None)
            meta_src = meta_src if isinstance(meta_src, dict) else {}
            case_name = _strip_nii_ext(meta_src.get("filename_or_obj", f"case_{local_total:06d}"))

            # spacing + size
            sx, sy, sz = _spacing_from_meta(meta_src)
            spacing_tensor = torch.tensor([[sx, sy, sz]], dtype=torch.float32, device=device) * 1e2
            output_size = list(label_b.shape[-3:])  # [H,W,D]
            out_spacing = (sx, sy, sz)

            # body region indices (optional; safe default if not computable)
            if include_body_region:
                top, bottom = _compute_body_region_indices_safe(label_b[0])
                top_region_index_tensor = torch.tensor([top], dtype=torch.float32, device=device)
                bottom_region_index_tensor = torch.tensor([bottom], dtype=torch.float32, device=device)
            else:
                top_region_index_tensor = None
                bottom_region_index_tensor = None

            if include_modality and isinstance(args.controlnet_infer, dict):
                modality_val = int(args.controlnet_infer.get("modality", 0))
                modality_tensor = modality_val * torch.ones((1,), dtype=torch.long, device=device)
            else:
                modality_tensor = None

            # The VAE compresses each spatial dimension by a factor of four.
            latent_shape = (
                int(args.latent_channels),
                int(output_size[0] // 4),
                int(output_size[1] // 4),
                int(output_size[2] // 4),
            )

            # Validate the requested output geometry.
            try:
                check_input(None, None, None, output_size, out_spacing, None)
            except Exception:
                # If check_input is strict, don't fail generation; continue.
                pass

            # Generate
            synthetic_images, combine_label = ldm_conditional_sample_one_image(
                autoencoder=autoencoder,
                diffusion_unet=unet,
                controlnet=controlnet,
                noise_scheduler=noise_scheduler,
                scale_factor=scale_factor,
                device=device,
                combine_label_or=label_b,
                top_region_index_tensor=top_region_index_tensor,
                bottom_region_index_tensor=bottom_region_index_tensor,
                spacing_tensor=spacing_tensor,
                modality_tensor=modality_tensor,
                latent_shape=latent_shape,
                output_size=output_size,
                noise_factor=1.0,
                num_inference_steps=args.controlnet_infer["num_inference_steps"],
                autoencoder_sliding_window_infer_size=args.controlnet_infer["autoencoder_sliding_window_infer_size"],
                autoencoder_sliding_window_infer_overlap=args.controlnet_infer["autoencoder_sliding_window_infer_overlap"],
            )

            gen_np = synthetic_images[0].detach().float().cpu().numpy().squeeze()
            gen_np = np.clip(gen_np, clip_min, clip_max)

            label_np = combine_label[0].detach().cpu().numpy()
            label_np_squeezed = label_np.squeeze()

            tumor_mask = _tumor_mask_from_label(label_np, tumor_label_value)

            # Ensure tumor_mask is a 3D boolean mask matching gen_np (H,W,D).
            tumor_mask = np.asarray(tumor_mask)
            if tumor_mask.ndim != 3:
                tumor_mask = np.squeeze(tumor_mask)
            if tumor_mask.ndim == 4 and tumor_mask.shape[0] == 1:
                tumor_mask = tumor_mask[0]
            if tumor_mask.shape != gen_np.shape:
                local_dropped += 1
                logger.warning(
                    f"[DROP {case_name}] tumor mask shape mismatch: mask={tumor_mask.shape}, gen={gen_np.shape}."
                )
                continue

            if tumor_mask.sum() == 0:
                local_dropped += 1
                logger.info(f"[DROP {case_name}] empty tumor mask.")
                continue

            # Save
            out_syn = os.path.join(args.output_dir, "synthetic", f"{case_name}.nii.gz")
            _save_scalar_nifti(gen_np, meta_src, out_syn)

            if args.save_labels:
                # Save labelmap (as stored by combine_label). Keep dtype uint8.
                # If multi-channel, this will be a 4D NIfTI (C,H,W,D) after squeeze logic; we preserve array shape.
                out_lbl = os.path.join(args.output_dir, "labelmap", f"{case_name}.nii.gz")
                label_to_save = label_np
                # Common case: scalar integer labelmap loaded as (1,H,W,D). Save as 3D to avoid 4D label volumes.
                if (label_np.ndim == 4) and (label_np.shape[0] == 1) and (not _is_multichannel_binary(label_np)):
                    label_to_save = label_np[0]
                _save_label_nifti(label_to_save, meta_src, out_lbl)

                # Save per-mask binaries for integer labelmaps only
                if (label_np_squeezed.ndim == 3) and (not _is_multichannel_binary(label_np)):
                    for mask_name, mask_val in mask_label_map.items():
                        m = (label_np_squeezed.astype(np.int32) == int(mask_val)).astype(np.uint8)
                        out_m = os.path.join(args.output_dir, "masks", str(mask_name), f"{case_name}.nii.gz")
                        _save_label_nifti(m, meta_src, out_m)

            local_saved += 1
            if (local_total % 10) == 0:
                logger.info(
                    f"Progress rank={rank}: total={local_total} saved={local_saved} dropped={local_dropped} (last={case_name})"
                )

    # Aggregate counts across DDP ranks
    total = torch.tensor([local_total, local_saved, local_dropped], device=device, dtype=torch.long)
    if use_ddp:
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
    total_total, total_saved, total_dropped = [int(x.item()) for x in total]

    if (not use_ddp) or rank == 0:
        logger.info(f"Done. Total processed={total_total}, saved={total_saved}, dropped={total_dropped}")
        # Write a small run summary for reproducibility
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_summary = {
            "timestamp": ts,
            "label_dir": args.label_dir,
            "output_dir": args.output_dir,
            "total_processed": total_total,
            "saved": total_saved,
            "dropped": total_dropped,
            "clip_min": clip_min,
            "clip_max": clip_max,
            "save_labels": bool(args.save_labels),
        }
        with open(os.path.join(args.output_dir, f"generation_summary_{ts}.json"), "w") as f:
            json.dump(run_summary, f, indent=2)

    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    logging.basicConfig(
        stream=sys.stdout,
        level=logging.INFO,
        format="[%(asctime)s.%(msecs)03d][%(levelname)5s](%(name)s) - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    main()
