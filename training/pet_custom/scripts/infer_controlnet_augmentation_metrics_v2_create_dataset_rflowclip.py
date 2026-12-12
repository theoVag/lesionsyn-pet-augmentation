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

import argparse
import csv
import json
import logging
import os
import sys
from datetime import datetime
from typing import Any

import numpy as np
from skimage.metrics import structural_similarity as skimage_ssim

# PET/SUV evaluation conventions
SUV_CLIP_MIN = 0.0
SUV_CLIP_MAX = 25.0
# Body mask threshold for PET background (excludes air/outside-body zeros)
BODY_SUV_THRESHOLD = 0.1


import torch
import torch.distributed as dist
from monai.data import MetaTensor, decollate_batch
from monai.networks.utils import copy_model_state
from monai.transforms import SaveImage
from monai.utils import RankFilter

# ------------------------------
# ------------------------------
from monai.networks.schedulers import RFlowScheduler


@torch.no_grad()
def _rflow_clip_latent_quantile(z: torch.Tensor, q: float = 0.995, eps: float = 1e-6):
    """Per-sample symmetric clipping based on a high quantile of |z|."""
    if q is None or not (0.0 < float(q) < 1.0):
        return z, 0.0
    flat = z.detach().float().abs().reshape(z.shape[0], -1)
    s = torch.quantile(flat, float(q), dim=1)  # (B,)
    s = torch.clamp(s, min=float(eps))
    while s.ndim < z.ndim:
        s = s.view(-1, *([1] * (z.ndim - 1)))
    z2 = torch.clamp(z, -s.to(z.dtype), s.to(z.dtype))
    frac = (z2 != z).float().mean().item()
    return z2, frac


def _attach_rflow_step_clipping(
    noise_scheduler,
    *,
    logger: logging.Logger,
    q: float = 0.995,
    log_every: int = 20,
):
    """
    Wrap noise_scheduler.step so that for RFlowScheduler we clip the returned latent each step.
    This keeps your whole pipeline unchanged because ldm_conditional_sample_one_image still drives sampling.
    """
    if not isinstance(noise_scheduler, RFlowScheduler):
        return noise_scheduler

    orig_step = noise_scheduler.step
    step_count = {"i": 0}

    def step_with_clip(*args, **kwargs):
        out = orig_step(*args, **kwargs)

        # Scheduler step returns the updated sample and optional predicted original sample.
        if isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], torch.Tensor):
            prev2, frac = _rflow_clip_latent_quantile(out[0], q=q)
            if log_every and (step_count["i"] % int(log_every) == 0):
                logger.info(f"[rflow clip] step={step_count['i']} frac_clipped={frac:.6f}")
            step_count["i"] += 1
            return (prev2,) + out[1:]

        # SchedulerOutput-like objects
        if hasattr(out, "prev_sample"):
            prev = out.prev_sample
            if isinstance(prev, torch.Tensor):
                prev2, frac = _rflow_clip_latent_quantile(prev, q=q)
                if log_every and (step_count["i"] % int(log_every) == 0):
                    logger.info(f"[rflow clip] step={step_count['i']} frac_clipped={frac:.6f}")
                step_count["i"] += 1
                try:
                    out.prev_sample = prev2
                    return out
                except Exception:
                    return prev2

        step_count["i"] += 1
        return out

    noise_scheduler.step = step_with_clip
    logger.info(f"RFlowScheduler detected: enabled per-step latent clipping (quantile q={q}).")
    return noise_scheduler
# ------------------------------

from .sample import check_input, ldm_conditional_sample_one_image
from .utils import (
    define_instance,
    inv_log01_torch,
    prepare_maisi_controlnet_json_dataloader,
    setup_ddp,
    prepare_maisi_controlnet_json_dataloader_infer_dataset,
)


def _strip_nii_ext(path: str) -> str:
    base = os.path.basename(str(path))
    if base.endswith(".nii.gz"):
        return base[: -len(".nii.gz")]
    if base.endswith(".nii"):
        return base[: -len(".nii")]
    return os.path.splitext(base)[0]


def _safe_mean(x: np.ndarray) -> float:
    return float(np.mean(x)) if x.size else float("nan")


def _safe_max(x: np.ndarray) -> float:
    return float(np.max(x)) if x.size else float("nan")


def _safe_median(x: np.ndarray) -> float:
    return float(np.median(x)) if x.size else float("nan")


def _safe_pctl(x: np.ndarray, p: float) -> float:
    return float(np.percentile(x, p)) if x.size else float("nan")


def _masked_mae(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    sel = m.astype(bool)
    if sel.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs(a[sel] - b[sel])))


def _masked_psnr(a: np.ndarray, b: np.ndarray, m: np.ndarray, data_range: float) -> float:
    sel = m.astype(bool)
    if sel.sum() == 0:
        return float("nan")
    mse = float(np.mean((a[sel] - b[sel]) ** 2))
    if mse == 0.0:
        return float("inf")
    dr = float(data_range)
    if dr <= 0:
        dr = float(np.max(a[sel]) - np.min(a[sel]))
        if dr <= 0:
            return float("nan")
    return float(20.0 * np.log10(dr) - 10.0 * np.log10(mse))


def _slicewise_ssim(real: np.ndarray, gen: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Average SSIM over slices; optionally average SSIM-map within `mask` per slice."""
    # expect (H, W, D)
    if real.shape != gen.shape:
        return float("nan")
    if real.ndim != 3:
        return float("nan")
    vals: list[float] = []
    for k in range(real.shape[-1]):
        r = real[..., k]
        g = gen[..., k]
        dr = float(max(r.max(), g.max()) - min(r.min(), g.min()))
        if dr <= 0:
            continue
        if mask is None:
            v = float(skimage_ssim(r, g, data_range=dr))
            vals.append(v)
        else:
            mk = mask[..., k].astype(bool)
            if mk.sum() == 0:
                continue
            _, ssim_map = skimage_ssim(r, g, data_range=dr, full=True)
            vals.append(float(np.mean(ssim_map[mk])))
    return float(np.mean(vals)) if vals else float("nan")


def _compute_lpips_slicewise(
    lpips_model: Any,
    real: np.ndarray,
    gen: np.ndarray,
    device: torch.device,
    stride: int = 4,
) -> float:
    """LPIPS is 2D; compute it slice-wise and average (optionally every `stride` slices)."""
    if lpips_model is None:
        return float("nan")
    if real.shape != gen.shape or real.ndim != 3:
        return float("nan")

    lo = float(SUV_CLIP_MIN)
    hi = float(SUV_CLIP_MAX)
    if hi - lo <= 1e-8:
        return float("nan")

    vals: list[float] = []
    with torch.no_grad():
        for k in range(0, real.shape[-1], max(int(stride), 1)):
            r = real[..., k]
            g = gen[..., k]
            r = (r - lo) / (hi - lo) * 2.0 - 1.0
            g = (g - lo) / (hi - lo) * 2.0 - 1.0
            rt = torch.from_numpy(r).float().to(device)[None, None, ...].repeat(1, 3, 1, 1)
            gt = torch.from_numpy(g).float().to(device)[None, None, ...].repeat(1, 3, 1, 1)
            d = lpips_model(gt, rt)
            vals.append(float(d.mean().item()))
    return float(np.mean(vals)) if vals else float("nan")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="maisi.controlnet.infer")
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

    args = parser.parse_args()

    # Step 0: configuration
    logger = logging.getLogger("maisi.controlnet.infer")
    # whether to use distributed data parallel
    use_ddp = args.gpus > 1
    if use_ddp:
        rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device = setup_ddp(rank, world_size)
        logger.addFilter(RankFilter())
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

    # Step 1: set data loader
    _, val_loader = prepare_maisi_controlnet_json_dataloader_infer_dataset(
        json_data_list=args.json_data_list,
        data_base_dir=args.data_base_dir_generated_masks,
        rank=rank,
        world_size=world_size,
        batch_size=args.controlnet_train["batch_size"],
        cache_rate=args.controlnet_train["cache_rate"],
        fold=args.controlnet_train["fold"],
    )

    # Step 2: define AE, diffusion model and controlnet
    # define AE
    autoencoder = define_instance(args, "autoencoder_def").to(device)
    # load trained autoencoder model
    print("Loading autoencoder from:", args.trained_autoencoder_path)
    if args.trained_autoencoder_path is not None:
        if not os.path.exists(args.trained_autoencoder_path):
            raise ValueError("Please download the autoencoder checkpoint.")
        autoencoder_ckpt = torch.load(args.trained_autoencoder_path, weights_only=True)
        autoencoder.load_state_dict(autoencoder_ckpt)
        logger.info(f"Load trained diffusion model from {args.trained_autoencoder_path}.")
    else:
        logger.info("trained autoencoder model is not loaded.")

    # define diffusion Model
    unet = define_instance(args, "diffusion_unet_def").to(device)
    include_body_region = unet.include_top_region_index_input
    include_modality = unet.num_class_embeds is not None

    # load trained diffusion model
    if args.trained_diffusion_path is not None:
        if not os.path.exists(args.trained_diffusion_path):
            raise ValueError("Please download the trained diffusion unet checkpoint.")
        diffusion_model_ckpt = torch.load(args.trained_diffusion_path, map_location=device, weights_only=False)
        unet.load_state_dict(diffusion_model_ckpt["unet_state_dict"])
        # load scale factor from diffusion model checkpoint
        scale_factor = diffusion_model_ckpt["scale_factor"]
        logger.info(f"Load trained diffusion model from {args.trained_diffusion_path}.")
        logger.info(f"loaded scale_factor from diffusion model ckpt -> {scale_factor}.")
    else:
        logger.info("trained diffusion model is not loaded.")
        scale_factor = 1.0
        logger.info(f"set scale_factor -> {scale_factor}.")

    # define ControlNet
    controlnet = define_instance(args, "controlnet_def").to(device)
    # copy weights from the DM to the controlnet
    copy_model_state(controlnet, unet.state_dict())
    # load trained controlnet model if it is provided
    if args.trained_controlnet_path is not None:
        if not os.path.exists(args.trained_controlnet_path):
            raise ValueError("Please download the trained ControlNet checkpoint.")
        controlnet.load_state_dict(
            torch.load(args.trained_controlnet_path, map_location=device, weights_only=False)["controlnet_state_dict"]
        )
        logger.info(f"load trained controlnet model from {args.trained_controlnet_path}")
    else:
        logger.info("trained controlnet is not loaded.")

    noise_scheduler = define_instance(args, "noise_scheduler")

    # ------------------------------
    # RFlow latent clipping helpers.
    # ------------------------------
    # Optional config: args.controlnet_infer["rflow_clip_q"] (default 0.995)
    clip_q = 0.995
    try:
        if isinstance(getattr(args, "controlnet_infer", None), dict) and "rflow_clip_q" in args.controlnet_infer:
            clip_q = float(args.controlnet_infer["rflow_clip_q"])
    except Exception:
        pass
    noise_scheduler = _attach_rflow_step_clipping(noise_scheduler, logger=logger, q=clip_q, log_every=20)
    # ------------------------------

    # Step 3: inference
    autoencoder.eval()
    controlnet.eval()
    unet.eval()

    # Optional: LPIPS (2D perceptual distance) computed slice-wise for 3D volumes.
    # If the `lpips` package isn't available, we will still compute MAE/PSNR/SSIM + SUV stats.
    try:
        import lpips  # type: ignore

        lpips_model: Any | None = lpips.LPIPS(net="alex").to(device)
        lpips_model.eval()
        logger.info("LPIPS enabled (net=alex).")
    except Exception as e:  # pragma: no cover
        lpips_model = None
        logger.warning(f"LPIPS disabled (could not import/init lpips): {e}")

    os.makedirs(args.output_dir, exist_ok=True)
    images_out_dir = os.path.join(args.output_dir, "images_gen")
    labels_out_dir = os.path.join(args.output_dir, "labels_gen")
    os.makedirs(images_out_dir, exist_ok=True)
    os.makedirs(labels_out_dir, exist_ok=True)
    local_rows: list[dict[str, Any]] = []
    lpips_stride = 4  # compute LPIPS every N slices to keep runtime reasonable for 3D

    for batch in val_loader:
        # get label mask
        """print("len of batch:", len(batch["label_emb"]))
        print("batch keys:", batch.keys())
        print("batch label_emb shape:", batch["label_emb"].shape)"""
        labels = batch["label"].to(device)
        print("labels shape:", labels.shape, "unique:", torch.unique(labels))
        # get corresponding conditions
        if include_body_region:
            top_region_index_tensor = batch["top_region_index"].to(device)
            bottom_region_index_tensor = batch["bottom_region_index"].to(device)
        else:
            top_region_index_tensor = None
            bottom_region_index_tensor = None
        # NOTE: the MAISi UNet expects `spacing_tensor` to include a batch dimension: (B, 3).
        # Passing a plain (3,) vector triggers a dimension mismatch when embeddings are concatenated.
        spacing_value = torch.tensor(
            [2.0364201068878174 * 1e2, 2.0364201068878174 * 1e2, 3.0 * 1e2],
            dtype=torch.float32,
        )
        spacing_tensor = spacing_value.to(device).unsqueeze(0).repeat(labels.shape[0], 1)

        modality_tensor = args.controlnet_infer["modality"] * torch.ones(
            (labels.shape[0],), dtype=torch.long, device=device
        )

        # `check_input` expects an unbatched 3-tuple in mm.
        out_spacing = tuple((spacing_tensor[0].detach().cpu().numpy() / 100).tolist())
        # get target dimension (H, W, D)
        output_size = (256, 256, 512)
        print("output_size:", output_size, "out_spacing:", out_spacing)

        latent_shape = (
            int(args.latent_channels),
            output_size[0] // 4,
            output_size[1] // 4,
            output_size[2] // 4,
        )
        print("latent_shape:", latent_shape)

        # check if output_size and out_spacing are valid.
        check_input(None, None, None, output_size, out_spacing, None)
        # generate a single synthetic image using a latent diffusion model with controlnet.
        print("spacing_tensor",spacing_tensor)
        print("modality_tensor",modality_tensor)
        print("labels",labels.shape)
        print("output_size",output_size)
        print("first combine_label unique:", torch.unique(labels))

        synthetic_images, combine_label = ldm_conditional_sample_one_image(
            autoencoder=autoencoder,
            diffusion_unet=unet,
            controlnet=controlnet,
            noise_scheduler=noise_scheduler,
            scale_factor=scale_factor,
            device=device,
            combine_label_or=labels,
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

        # If the PET autoencoder/diffusion were trained in log-SUV01 space,
        # invert back to SUV here so that saved outputs + metrics are in SUV.
        """try:
            if int(args.controlnet_infer.get("modality", 1)) == 1:
                synthetic_images = inv_log01_torch(synthetic_images, suv_max=SUV_CLIP_MAX)
        except Exception:
            # Preserve the generated values if SUV inversion is unavailable.
            pass"""
        print(type(combine_label))
        print("combine_label unique:", torch.unique(combine_label))
        print("synthetic_images shape:", synthetic_images.shape)
        print("combine_label sape:", combine_label.shape)

        # -------------------------
        # Metrics (paired evaluation)
        # -------------------------
        real_key = "image_original" if "image_original" in batch else ("image" if "image" in batch else None)
        if real_key is None:
            logger.warning("No paired target image found in batch (expected 'image_original' or 'image'); skipping metrics.")
        else:
            real_images_t = batch[real_key]  # expected shape (B, 1, H, W, D)
            # Use decollated meta to name cases; fall back to timestamp index.
            batch_list = decollate_batch(batch)
            B = int(synthetic_images.shape[0])
            for bi in range(B):
                meta_src = None
                if real_key in batch_list[bi] and hasattr(batch_list[bi][real_key], "meta"):
                    meta_src = batch_list[bi][real_key].meta
                elif "label" in batch_list[bi] and hasattr(batch_list[bi]["label"], "meta"):
                    meta_src = batch_list[bi]["label"].meta

                case_name = _strip_nii_ext(meta_src.get("filename_or_obj", f"case_{len(local_rows)}")) if meta_src else f"case_{len(local_rows)}"

                # to numpy volumes (H,W,D)
                real_np = real_images_t[bi].detach().float().cpu().numpy().squeeze()
                gen_np = synthetic_images[bi].detach().float().cpu().numpy().squeeze()
                mask_np = (labels[bi].detach().cpu().numpy().squeeze() > 0)

                if real_np.shape != gen_np.shape:
                    logger.warning(f"Shape mismatch for {case_name}: real={real_np.shape}, gen={gen_np.shape}; skipping metrics.")
                    continue
                if real_np.shape != mask_np.shape:
                    logger.warning(f"Mask shape mismatch for {case_name}: mask={mask_np.shape}, image={real_np.shape}; skipping metrics.")
                    continue

                # Clip to a consistent SUV range before computing metrics (generated images are typically already clipped).
                real_np = np.clip(real_np, SUV_CLIP_MIN, SUV_CLIP_MAX)

                # Background within-body (avoid air/outside-body zeros dominating background stats)
                body_mask = real_np > BODY_SUV_THRESHOLD
                bg_mask = np.logical_and(body_mask, np.logical_not(mask_np))
                if bg_mask.sum() == 0:
                    # fallback: if body mask is empty, use non-ROI everywhere
                    bg_mask = np.logical_not(mask_np)

                # Use fixed data range consistent with clipping for PSNR
                data_range = float(SUV_CLIP_MAX - SUV_CLIP_MIN)

                mae_full = float(np.mean(np.abs(real_np - gen_np)))
                mae_roi = _masked_mae(real_np, gen_np, mask_np)
                mae_bg = _masked_mae(real_np, gen_np, bg_mask)

                psnr_full = _masked_psnr(real_np, gen_np, np.ones_like(mask_np, dtype=bool), data_range=data_range)
                psnr_roi = _masked_psnr(real_np, gen_np, mask_np, data_range=data_range)
                psnr_bg = _masked_psnr(real_np, gen_np, bg_mask, data_range=data_range)

                ssim_full = _slicewise_ssim(real_np, gen_np, mask=None)
                ssim_roi = _slicewise_ssim(real_np, gen_np, mask=mask_np)
                ssim_bg = _slicewise_ssim(real_np, gen_np, mask=bg_mask)

                lpips_val = _compute_lpips_slicewise(lpips_model, real_np, gen_np, device=device, stride=lpips_stride)

                # FDG-PET intensity (SUV) stats in tumor ROI
                real_roi = real_np[mask_np]
                gen_roi = gen_np[mask_np]
                real_bg = real_np[bg_mask]
                gen_bg = gen_np[bg_mask]

                suvmean_real = _safe_mean(real_roi)
                suvmax_real = _safe_max(real_roi)
                suvmed_real = _safe_median(real_roi)
                suv95_real = _safe_pctl(real_roi, 95)

                suvmean_gen = _safe_mean(gen_roi)
                suvmax_gen = _safe_max(gen_roi)
                suvmed_gen = _safe_median(gen_roi)
                suv95_gen = _safe_pctl(gen_roi, 95)

                bgmean_real = _safe_mean(real_bg)
                bgmean_gen = _safe_mean(gen_bg)
                tbr_real = float(suvmean_real / bgmean_real) if (np.isfinite(suvmean_real) and np.isfinite(bgmean_real) and bgmean_real != 0) else float("nan")
                tbr_gen = float(suvmean_gen / bgmean_gen) if (np.isfinite(suvmean_gen) and np.isfinite(bgmean_gen) and bgmean_gen != 0) else float("nan")

                # MTV/TLG (mask-defined): use physical spacing if available (mm -> mL)
                spacing_mm = None
                if "spacing" in batch:
                    try:
                        sp = batch["spacing"][bi].detach().cpu().numpy().astype(float).reshape(-1)
                        if sp.size >= 3:
                            spacing_mm = (sp[:3] / 100.0)  # spacing was scaled by 1e2 in transforms
                    except Exception:
                        spacing_mm = None
                voxel_vol_ml = float(np.prod(spacing_mm) / 1000.0) if (spacing_mm is not None and np.all(np.isfinite(spacing_mm))) else float("nan")
                mtv_ml = float(mask_np.sum() * voxel_vol_ml) if np.isfinite(voxel_vol_ml) else float("nan")
                tlg_real = float(suvmean_real * mtv_ml) if (np.isfinite(suvmean_real) and np.isfinite(mtv_ml)) else float("nan")
                tlg_gen = float(suvmean_gen * mtv_ml) if (np.isfinite(suvmean_gen) and np.isfinite(mtv_ml)) else float("nan")

                # Case-wise SUV errors (absolute)
                suvmean_abs_err = float(abs(suvmean_gen - suvmean_real)) if (np.isfinite(suvmean_gen) and np.isfinite(suvmean_real)) else float("nan")
                suvmax_abs_err = float(abs(suvmax_gen - suvmax_real)) if (np.isfinite(suvmax_gen) and np.isfinite(suvmax_real)) else float("nan")
                suvp95_abs_err = float(abs(suv95_gen - suv95_real)) if (np.isfinite(suv95_gen) and np.isfinite(suv95_real)) else float("nan")
                tlg_abs_err = float(abs(tlg_gen - tlg_real)) if (np.isfinite(tlg_gen) and np.isfinite(tlg_real)) else float("nan")

                row = {
                    "case": case_name,
                    "mae_full": mae_full,
                    "mae_roi": mae_roi,
                    "mae_bg": mae_bg,
                    "psnr_full": psnr_full,
                    "psnr_roi": psnr_roi,
                    "psnr_bg": psnr_bg,
                    "ssim_full": ssim_full,
                    "ssim_roi": ssim_roi,
                    "ssim_bg": ssim_bg,
                    "lpips": lpips_val,
                    "suvmean_real": suvmean_real,
                    "suvmean_gen": suvmean_gen,
                    "suvmax_real": suvmax_real,
                    "suvmax_gen": suvmax_gen,
                    "suvmedian_real": suvmed_real,
                    "suvmedian_gen": suvmed_gen,
                    "suvp95_real": suv95_real,
                    "suvp95_gen": suv95_gen,
                    "tbr_mean_real": tbr_real,
                    "tbr_mean_gen": tbr_gen,
                    "mtv_ml": mtv_ml,
                    "tlg_real": tlg_real,
                    "tlg_gen": tlg_gen,
                    "suvmean_abs_err": suvmean_abs_err,
                    "suvmax_abs_err": suvmax_abs_err,
                    "suvp95_abs_err": suvp95_abs_err,
                    "tlg_abs_err": tlg_abs_err,
                }
                local_rows.append(row)

                logger.info(
                    f"[{case_name}] SSIM={ssim_full:.4f} PSNR={psnr_full:.2f} MAE={mae_full:.4f} "
                    f"| ROI(SSIM={ssim_roi:.4f} PSNR={psnr_roi:.2f} MAE={mae_roi:.4f}) "
                    f"| LPIPS={lpips_val:.4f} | SUVmean real/gen={suvmean_real:.3f}/{suvmean_gen:.3f}"
                )

        # save image/label pairs
        batch_list = decollate_batch(batch)
        B = int(synthetic_images.shape[0])

        # Ensure `combine_label` has a batch dimension matching `synthetic_images`.
        if hasattr(combine_label, "shape") and int(combine_label.shape[0]) != B and B == 1:
            combine_label_b = combine_label.unsqueeze(0)
        else:
            combine_label_b = combine_label

        for bi in range(B):
            label_mt = batch_list[bi]["label"]
            label_meta = dict(getattr(label_mt, "meta", {}) or {})

            src = label_meta.get("filename_or_obj", f"case_{bi}")
            src_str = str(src)
            base_name = _strip_nii_ext(src_str)
            out_ext = ".nii.gz" if src_str.endswith(".nii.gz") else (".nii" if src_str.endswith(".nii") else ".nii.gz")

            # Use the loaded label's name (base) for BOTH the generated image and label outputs.
            label_meta["filename_or_obj"] = base_name + out_ext

            img_mt = MetaTensor(synthetic_images[bi], meta=label_meta)
            lbl_mt = MetaTensor(combine_label_b[bi], meta=label_meta)

            img_saver = SaveImage(
                output_dir=images_out_dir,
                output_postfix="",
                output_ext=out_ext,
                separate_folder=False,
            )
            label_saver = SaveImage(
                output_dir=labels_out_dir,
                output_postfix="",
                output_ext=out_ext,
                separate_folder=False,
            )
            img_saver(img_mt)
            label_saver(lbl_mt)

    # -----------------
    # Aggregate + save metrics
    # -----------------
    all_rows = local_rows
    if use_ddp:
        gathered: list[list[dict[str, Any]]] = [None for _ in range(world_size)]  # type: ignore
        dist.all_gather_object(gathered, local_rows)
        all_rows = [r for part in gathered if part for r in part]

    if (not use_ddp) or rank == 0:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(args.output_dir, f"metrics_{ts}.csv")
        json_path = os.path.join(args.output_dir, f"metrics_summary_{ts}.json")

        # write per-case csv
        if all_rows:
            fieldnames = list(all_rows[0].keys())
            with open(csv_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(all_rows)

        # summary (nan-aware)
        def _nanmean(key: str) -> float:
            vals = np.array([r.get(key, np.nan) for r in all_rows], dtype=float)
            return float(np.nanmean(vals)) if vals.size else float("nan")

        def _nancorr(key_x: str, key_y: str) -> float:
            xs = np.array([r.get(key_x, np.nan) for r in all_rows], dtype=float)
            ys = np.array([r.get(key_y, np.nan) for r in all_rows], dtype=float)
            m = np.isfinite(xs) & np.isfinite(ys)
            if int(m.sum()) < 2:
                return float("nan")
            c = np.corrcoef(xs[m], ys[m])[0, 1]
            return float(c)

        summary = {
            "n": len(all_rows),
            "mae_full_mean": _nanmean("mae_full"),
            "mae_roi_mean": _nanmean("mae_roi"),
            "mae_bg_mean": _nanmean("mae_bg"),
            "psnr_full_mean": _nanmean("psnr_full"),
            "psnr_roi_mean": _nanmean("psnr_roi"),
            "psnr_bg_mean": _nanmean("psnr_bg"),
            "ssim_full_mean": _nanmean("ssim_full"),
            "ssim_roi_mean": _nanmean("ssim_roi"),
            "ssim_bg_mean": _nanmean("ssim_bg"),
            "lpips_mean": _nanmean("lpips"),
            "suvmean_real_mean": _nanmean("suvmean_real"),
            "suvmean_gen_mean": _nanmean("suvmean_gen"),
            "suvmax_real_mean": _nanmean("suvmax_real"),
            "suvmax_gen_mean": _nanmean("suvmax_gen"),
            "suvp95_real_mean": _nanmean("suvp95_real"),
            "suvp95_gen_mean": _nanmean("suvp95_gen"),
            "tbr_mean_real_mean": _nanmean("tbr_mean_real"),
            "tbr_mean_gen_mean": _nanmean("tbr_mean_gen"),
            "mtv_ml_mean": _nanmean("mtv_ml"),
            "tlg_real_mean": _nanmean("tlg_real"),
            "tlg_gen_mean": _nanmean("tlg_gen"),
            # Case-wise absolute errors (mean over cases)
            "suvmean_abs_err_mean": _nanmean("suvmean_abs_err"),
            "suvmax_abs_err_mean": _nanmean("suvmax_abs_err"),
            "suvp95_abs_err_mean": _nanmean("suvp95_abs_err"),
            "tlg_abs_err_mean": _nanmean("tlg_abs_err"),
            # Case-wise correlations (real vs generated)
            "suvmean_corr": _nancorr("suvmean_real", "suvmean_gen"),
            "suvmax_corr": _nancorr("suvmax_real", "suvmax_gen"),
            "suvp95_corr": _nancorr("suvp95_real", "suvp95_gen"),
            "tlg_corr": _nancorr("tlg_real", "tlg_gen"),
        }
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Wrote metrics CSV -> {csv_path}")
        logger.info(f"Wrote metrics summary -> {json_path}")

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
