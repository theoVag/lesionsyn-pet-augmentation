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
import json
import logging
import os
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import nibabel as nib

import torch
import torch.distributed as dist
import torch.nn.functional as F
from monai.networks.utils import copy_model_state
from monai.utils import RankFilter
from monai.networks.schedulers import RFlowScheduler
from monai.networks.schedulers.ddpm import DDPMPredictionType
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
import torch.multiprocessing as mp
mp.set_sharing_strategy("file_system")

from monai.transforms.utils_morphological_ops import dilate
from .utils import (
    binarize_labels,
    define_instance,
    inv_log01_torch,
    prepare_maisi_controlnet_json_dataloader,
    setup_ddp,
)
from .augmentation import remove_tumors


def _get_cfg(cfg_dict: dict, key: str, default=None):
    """Small helper to read possibly-missing keys from JSON configs."""
    return cfg_dict.get(key, default) if isinstance(cfg_dict, dict) else default


def _make_preview_dirs(base_dir: str, exp_name: str):
    out_dir = os.path.join(base_dir, f"{exp_name}_val_previews")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    return out_dir

import numpy as np
import nibabel as nib
import os

def _affine_from_spacing(sp):
    sp = [float(sp[0]), float(sp[1]), float(sp[2])]
    return np.array([[sp[0], 0, 0, 0],
                     [0, sp[1], 0, 0],
                     [0, 0, sp[2], 0],
                     [0, 0, 0, 1]], dtype=np.float32)

def _resolve_label_ref_nifti(vb, b, labels_b):
    """
    Try to obtain a NIfTI carrying a reasonable affine/header for saving previews.
    Priority:
      1) vb['label_meta_dict']['filename_or_obj'][b]
      2) spacing -> synthetic affine
      3) vb['image_meta_dict']['filename_or_obj'][b] (last resort)
      4) identity affine
    Returns a nib.Nifti1Image whose affine/header we can copy.
    """
    # 1) label path from meta (preferred)
    if "label_meta_dict" in vb and "filename_or_obj" in vb["label_meta_dict"]:
        path = vb["label_meta_dict"]["filename_or_obj"][b]
        if isinstance(path, str) and os.path.exists(path):
            try:
                return nib.load(path)
            except Exception:
                pass

    # 2) synthetic affine from spacing
    if "spacing" in vb:
        sp = vb["spacing"][b].detach().cpu().numpy().tolist()
        try:
            aff = _affine_from_spacing(sp)
            zeros_ref = np.zeros_like(labels_b.detach().cpu().numpy())
            return nib.Nifti1Image(zeros_ref, aff)
        except Exception:
            pass

    # 3) try image meta (may be latent spacing—only as a last resort)
    if "image_meta_dict" in vb and "filename_or_obj" in vb["image_meta_dict"]:
        path = vb["image_meta_dict"]["filename_or_obj"][b]
        if isinstance(path, str) and os.path.exists(path):
            try:
                return nib.load(path)
            except Exception:
                pass

    # 4) identity fallback
    zeros_ref = np.zeros_like(labels_b.detach().cpu().numpy())
    return nib.Nifti1Image(zeros_ref, np.eye(4, dtype=np.float32))


@torch.no_grad()
def _decode_latent_batch(autoencoder, latents, scale_factor: float, apply_inv_log01: bool = False, suv_max: float = 25.0):
    """
    Decode latents -> images using VAE decoder.
    MAISI convention: decode(latents / scale_factor).
    """
    autoencoder.eval()
    # latents: [B, C, D', H', W'] in latent space
    imgs = autoencoder.decode(latents / scale_factor)
    if apply_inv_log01:
        imgs = inv_log01_torch(imgs, suv_max=suv_max)
    return imgs  # [B, 1, D, H, W] typically


def _save_nii_pair(image_t: torch.Tensor, label_t: torch.Tensor, affine_src_nib: nib.Nifti1Image, out_img: str, out_lbl: str):
    """
    Save (image, label) as NIfTI, copying affine/header from a source NIfTI (label recommended).
    image_t: [1, D, H, W] or [D, H, W]
    label_t: [1, D, H, W] or [D, H, W]
    """
    image_np = image_t.squeeze().detach().cpu().float().numpy()
    label_np = label_t.squeeze().detach().cpu().float().numpy()

    # Use the label's affine/header to keep spacing/orientation
    nib_img = nib.Nifti1Image(image_np, affine_src_nib.affine, header=affine_src_nib.header)
    nib.save(nib_img, out_img)

    nib_lbl = nib.Nifti1Image(label_np, affine_src_nib.affine, header=affine_src_nib.header)
    nib.save(nib_lbl, out_lbl)



# ----------------------------------------------------------------------
# --- RFlow "clip" helpers (quantile clipping during sampling) ---
# These are used in the rflowclip diffusion training script; we mirror them
# here so ControlNet can be validated / sampled with the same scheduler.
# ----------------------------------------------------------------------

@torch.no_grad()
def clip_latent_quantile_(
    z: torch.Tensor,
    q: float = 0.995,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    In-place per-sample symmetric clipping based on a high quantile of |z|.

    This is the "option #2" stabilization for latent diffusion / rectified flow:
      - compute s_b = quantile(|z_b|, q) over all voxels+channels for each batch element b
      - clamp z_b to [-s_b, +s_b]
    """
    if q is None or not (0.0 < float(q) < 1.0):
        return z
    flat = z.detach().float().abs().reshape(z.shape[0], -1)
    s = torch.quantile(flat, float(q), dim=1)  # (B,)
    s = torch.clamp(s, min=float(eps))
    while s.ndim < z.ndim:
        s = s.view(-1, *([1] * (z.ndim - 1)))
    z.clamp_(min=-s, max=s)
    return z


def _rflow_set_timesteps_compat(
    scheduler: RFlowScheduler,
    num_inference_steps: int,
    device: torch.device,
    sample_like: torch.Tensor,
) -> None:
    """
    Call scheduler.set_timesteps(...) with best-effort compatibility across MONAI/MAISI variants.
    Some implementations use `input_img_size`, others used `input_img_size_numel` in early code.
    """
    input_img_size = int(torch.tensor(sample_like.shape[-3:], device="cpu").prod().item())

    try:
        scheduler.set_timesteps(num_inference_steps=num_inference_steps, device=device, input_img_size=input_img_size)
        return
    except TypeError:
        pass
    try:
        scheduler.set_timesteps(num_inference_steps=num_inference_steps, device=device, input_img_size_numel=input_img_size)
        return
    except TypeError:
        pass

    scheduler.set_timesteps(num_inference_steps=num_inference_steps, device=device)


@torch.no_grad()
def sample_rflow_latents_with_quantile_clipping_controlnet(
    controlnet: torch.nn.Module,
    unet: torch.nn.Module,
    scheduler: RFlowScheduler,
    latent_shape_like: torch.Tensor,
    labels: torch.Tensor,
    spacing_tensor: torch.Tensor,
    top_region_index_tensor: Optional[torch.Tensor] = None,
    bottom_region_index_tensor: Optional[torch.Tensor] = None,
    class_labels: Optional[torch.Tensor] = None,
    num_inference_steps: int = 30,
    clip_q: float = 0.995,
    clip_stop_fraction: float = 0.7,
    amp: bool = True,
) -> torch.Tensor:
    """
    Rectified-flow sampling loop with ControlNet conditioning + per-step latent quantile clipping.

    This mirrors `sample_rflow_latents_with_quantile_clipping()` in the diffusion rflowclip script,
    but runs ControlNet + frozen diffusion UNet together.
    """
    device = latent_shape_like.device
    include_body_region = getattr(unet, "include_top_region_index_input", False)
    include_modality = getattr(unet, "num_class_embeds", None) is not None

    # init from standard normal
    z = torch.randn_like(latent_shape_like)

    # conditioning mask (binary encoding)
    lbl_tensor = labels.as_tensor() if hasattr(labels, "as_tensor") else labels
    controlnet_cond = binarize_labels(lbl_tensor.to(torch.uint8)).float().to(device)

    # timesteps for inference
    _rflow_set_timesteps_compat(scheduler, num_inference_steps=num_inference_steps, device=device, sample_like=z)
    timesteps = scheduler.timesteps
    if timesteps.device != device:
        timesteps = timesteps.to(device)
    next_timesteps = torch.cat((timesteps[1:], timesteps.new_tensor([0])))

    # Preserve modes
    was_training_unet = unet.training
    was_training_cnet = controlnet.training
    unet.eval()
    controlnet.eval()

    ctx = autocast("cuda", enabled=amp) if device.type == "cuda" else torch.autocast("cpu", enabled=False)

    # Clip only early steps to stabilize; stop near the end to preserve peaks.
    # clip_stop_fraction in [0,1]:
    #   1.0 -> clip every step
    #   0.0 -> never clip
    #   0.7 -> clip first 70% of steps, no clip for last 30%
    clip_stop_fraction = float(clip_stop_fraction)
    if clip_stop_fraction <= 0.0:
        clip_stop_step = 0
    elif clip_stop_fraction >= 1.0:
        clip_stop_step = int(num_inference_steps)
    else:
        clip_stop_step = max(1, int(round(num_inference_steps * clip_stop_fraction)))

    with ctx:
        for step_i, (t, t_next) in enumerate(zip(timesteps, next_timesteps)):
            # networks expect batch-shaped timesteps
            if t.ndim == 0:
                t_batch = torch.full((z.shape[0],), t.item(), device=device, dtype=t.dtype)
            else:
                t_batch = t

            cnet_inputs: Dict[str, Any] = {
                "x": z,
                "timesteps": t_batch,
                "controlnet_cond": controlnet_cond,
            }
            if include_modality:
                if class_labels is None:
                    class_labels = torch.ones((z.shape[0],), dtype=torch.long, device=device)
                cnet_inputs.update({"class_labels": class_labels})

            down_block_res_samples, mid_block_res_sample = controlnet(**cnet_inputs)

            unet_inputs: Dict[str, Any] = {
                "x": z,
                "timesteps": t_batch,
                "spacing_tensor": spacing_tensor,
                "down_block_additional_residuals": down_block_res_samples,
                "mid_block_additional_residual": mid_block_res_sample,
            }
            if include_body_region:
                if top_region_index_tensor is None or bottom_region_index_tensor is None:
                    raise ValueError("include_body_region=True but top/bottom region index tensors were not provided.")
                unet_inputs.update(
                    {
                        "top_region_index_tensor": top_region_index_tensor,
                        "bottom_region_index_tensor": bottom_region_index_tensor,
                    }
                )
            if include_modality:
                unet_inputs.update({"class_labels": class_labels})

            v_pred = unet(**unet_inputs)

            z, _ = scheduler.step(v_pred, t, z, next_timestep=t_next)

            # ---- quantile clipping (Option #2) ----
            if clip_q is not None and step_i < clip_stop_step:
                clip_latent_quantile_(z, q=clip_q)

    # restore modes
    unet.train(was_training_unet)
    controlnet.train(was_training_cnet)
    return z


def _add_tb_image_slices(tbw: SummaryWriter, tag: str, image_t: torch.Tensor, label_t: torch.Tensor, global_step: int):
    """
    Log a middle axial slice of image & label to TensorBoard for quick visual checks.
    image_t/label_t: [B, 1, D, H, W]
    """
    try:
        img = image_t.detach().cpu()
        lbl = label_t.detach().cpu()
        if img.ndim != 5 or lbl.ndim != 5:
            return
        b, c, d, h, w = img.shape
        z = d // 2
        # Normalize image to [0,1] for TB
        i_slice = img[:, 0, z]
        i_min, i_max = i_slice.min(), i_slice.max()
        if (i_max - i_min) > 1e-8:
            i_slice = (i_slice - i_min) / (i_max - i_min)
        l_slice = lbl[:, 0, z].clamp(0, 1)

        # TB expects [N, C, H, W]
        tbw.add_images(f"{tag}/image_mid", i_slice.unsqueeze(1), global_step)
        tbw.add_images(f"{tag}/label_mid", l_slice.unsqueeze(1), global_step)
    except Exception as e:
        # Non-fatal
        print(f"[TB image log skipped] {e}")

# ----------------------------------------------------------------------

def remove_roi(labels):
    """
    Remove ROI voxels from a label tensor.
    Uses scripts.augmentation.remove_tumors as default.

    Args:
        labels (torch.Tensor): Segmentation tensor. Shape is
            [B, 1, X, Y, Z]. Dtype is usually integer/long.

    Returns:
        torch.Tensor: Labels with ROI content removed. Same shape and
        device as `labels`.
    """
    labels_roi_free = []
    for b in range(labels.shape[0]):
        labels_roi_free_b = remove_tumors(labels[b,...])
        labels_roi_free.append(labels_roi_free_b)
    labels_roi_free = torch.cat(labels_roi_free,dim=0)
    return labels_roi_free

def compute_region_contrasive_loss(
    model_output,model_output_roi_free,model_gt,
    roi_contrastive,roi_contrastive_bg,
    max_region_contrasive_loss=2,
    loss_contrastive = torch.nn.L1Loss(reduction = 'none')
):
    """
    Compute region-wise contrastive losses between the model output with and
    without ROIs, promoting differences inside ROI and similarity outside ROI.

    Args:
        model_output (torch.Tensor):
            Network output with ROI present. Shape [B, C, X, Y, Z].
        model_output_roi_free (torch.Tensor):
            Network output for ROI-removed labels (same shape/device).
        model_gt (torch.Tensor):
            Ground truth (e.g., noise or sample) for the background similarity loss.
        roi_contrastive (torch.Tensor):
            Foreground ROI mask (1 inside ROI, 0 outside). Will be resized to
            `model_output.shape[2:]` using nearest-neighbor.
        roi_contrastive_bg (torch.Tensor):
            Background mask (1 outside ROI, 0 inside). Will be resized to
            `model_output.shape[2:]`.
        max_region_contrasive_loss (float, optional):
            Upper-window parameter used to bound the foreground loss via
            `relu(loss + max) - max`. Defaults to 2.
        loss_contrastive (torch.nn.modules.loss._Loss, optional):
            Elementwise regression loss with `reduction='none'` (e.g., L1).
            Defaults to `torch.nn.L1Loss(reduction='none')`.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]:
            - loss_region_contrasive (scalar tensor): foreground contrastive loss.
            - loss_region_bg (scalar tensor): background similarity loss.
    """
    if roi_contrastive.shape[1]!=1 or roi_contrastive_bg.shape[1]!=1:
        raise ValueError(f"Assert roi_contrastive.shape[1]==1 or roi_contrastive_bg.shape[1]==1, yet got {roi_contrastive.shape} and {roi_contrastive_bg.shape}.")

    roi_contrastive = F.interpolate(roi_contrastive.float(), size=model_output.shape[2:], mode="nearest")
    roi_contrastive = roi_contrastive.repeat(1, model_output.shape[1], 1, 1, 1)
    loss_region_contrasive = -(loss_contrastive(model_output, model_output_roi_free)*roi_contrastive).sum()/(torch.sum(roi_contrastive>0)+1e-5)
    loss_region_contrasive = F.relu(loss_region_contrasive+max_region_contrasive_loss)-max_region_contrasive_loss # we do not need it to be extreme

    roi_contrastive_bg = F.interpolate(roi_contrastive_bg.float(), size=model_output.shape[2:], mode="nearest")
    roi_contrastive_bg = roi_contrastive_bg.repeat(1, model_output.shape[1], 1, 1, 1)
    # Background loss compares predictions for the ground-truth and ROI-free labels.
    loss_region_bg = (loss_contrastive(model_output_roi_free, model_gt)*roi_contrastive_bg).sum()/(torch.sum(roi_contrastive_bg>0)+1e-5)
    return loss_region_contrasive, loss_region_bg


def compute_model_output(
    images,labels,noise,timesteps,noise_scheduler,
    controlnet,unet,
    spacing_tensor,
    modality_tensor=None,
    top_region_index_tensor=None,
    bottom_region_index_tensor=None,
    return_controlnet_blocks=False
):
    """
    Run ControlNet + U-Net to obtain the denoising network output (and optionally
    the ControlNet intermediate blocks) for a given noisy latent and conditions.
    """
    # generate random noise
    include_modality = ( modality_tensor is not None )
    include_body_region = ( top_region_index_tensor is not None) and (bottom_region_index_tensor is not None)

    # use binary encoding to encode segmentation mask
    controlnet_cond = binarize_labels(labels.as_tensor().to(torch.uint8)).float()

    # create noisy latent
    noisy_latent = noise_scheduler.add_noise(original_samples=images, noise=noise, timesteps=timesteps)

    # get controlnet output
    # Create a dictionary to store the inputs
    controlnet_inputs = {
        "x": noisy_latent,
        "timesteps": timesteps,
        "controlnet_cond": controlnet_cond,
    }
    if include_modality:
        controlnet_inputs.update(
            {
                "class_labels": modality_tensor,
            }
        )
    down_block_res_samples, mid_block_res_sample = controlnet(**controlnet_inputs)

    # get diffusion network output
    # Create a dictionary to store the inputs
    unet_inputs = {
        "x": noisy_latent,
        "timesteps": timesteps,
        "spacing_tensor": spacing_tensor,
        "down_block_additional_residuals": down_block_res_samples,
        "mid_block_additional_residual": mid_block_res_sample,
    }
    # Add extra arguments if include_body_region is True
    if include_body_region:
        unet_inputs.update(
            {
                "top_region_index_tensor": top_region_index_tensor,
                "bottom_region_index_tensor": bottom_region_index_tensor,
            }
        )
    if include_modality:
        unet_inputs.update(
            {
                "class_labels": modality_tensor,
            }
        )
    model_output = unet(**unet_inputs)
    if return_controlnet_blocks:
        return model_output, down_block_res_samples, mid_block_res_sample
    else:
        return model_output, None, None


def compute_region_balanced_l1_loss(
    model_output: torch.Tensor,
    model_gt: torch.Tensor,
    labels: torch.Tensor,
    roi_label_values,
    roi_fraction: float = 0.5,
    roi_dilate_filter_size: int = 3,
    min_roi_voxels: int = 1,
    eps: float = 1e-6,
):
    """
    Region-balanced L1 loss:
      loss = roi_fraction * mean(|err| in (dilated) ROI) + (1-roi_fraction) * mean(|err| in BG)

    - ROI is defined by `labels` values in `roi_label_values`.
    - ROI mask is optionally dilated to provide supervision around lesion boundaries.
    - If ROI is empty (or too small), falls back to BG-only loss.

    Returns:
      loss_main, roi_loss, bg_loss, roi_voxels
    """
    if labels.shape[1] != 1:
        raise ValueError(f"Expected labels shape [B,1,D,H,W], got {labels.shape}")

    # Ensure labels match model_output spatial size
    if tuple(labels.shape[2:]) != tuple(model_output.shape[2:]):
        lab = F.interpolate(labels.float(), size=model_output.shape[2:], mode="nearest")
    else:
        lab = labels.float()

    roi_mask = torch.zeros_like(lab, dtype=torch.bool)
    for lv in roi_label_values:
        roi_mask |= (lab == float(lv))

    if roi_dilate_filter_size is not None and int(roi_dilate_filter_size) > 1:
        roi_mask = dilate(roi_mask.to(torch.uint8), filter_size=int(roi_dilate_filter_size)).to(torch.bool)

    bg_mask = ~roi_mask

    # Broadcast to channels
    roi_c = roi_mask.repeat(1, model_output.shape[1], 1, 1, 1)
    bg_c = bg_mask.repeat(1, model_output.shape[1], 1, 1, 1)

    err = torch.abs(model_output.float() - model_gt.float())

    roi_vox = roi_c.sum()
    bg_vox = bg_c.sum()

    # If ROI is empty/small, do BG-only
    if int(roi_vox.item()) < int(min_roi_voxels):
        bg_loss = (err * bg_c.float()).sum() / (bg_vox.float() + eps)
        roi_loss = torch.zeros_like(bg_loss)
        return bg_loss, roi_loss, bg_loss, roi_vox

    roi_loss = (err * roi_c.float()).sum() / (roi_vox.float() + eps)
    bg_loss = (err * bg_c.float()).sum() / (bg_vox.float() + eps)

    roi_fraction = float(roi_fraction)
    roi_fraction = max(0.0, min(1.0, roi_fraction))
    loss_main = roi_fraction * roi_loss + (1.0 - roi_fraction) * bg_loss
    return loss_main, roi_loss, bg_loss, roi_vox

# ----------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="maisi.controlnet.training")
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
    logger = logging.getLogger("maisi.controlnet.training")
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
    try:
        torch.set_float32_matmul_precision("highest")
        logger.info("torch.set_float32_matmul_precision -> highest.")
    except Exception:
        pass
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

    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.tfevent_path).mkdir(parents=True, exist_ok=True)

    args.use_region_contrasive_loss = _get_cfg(args.controlnet_train, "use_region_contrasive_loss", False)
    if args.use_region_contrasive_loss:
        args.region_contrasive_loss_delta = _get_cfg(args.controlnet_train, "region_contrasive_loss_delta", 2.0)
        args.region_contrasive_loss_weight = _get_cfg(args.controlnet_train, "region_contrasive_loss_weight", 1.0)
        logger.warning(f"Using region-wise contrastive loss with delta={args.region_contrasive_loss_delta} and weight={args.region_contrasive_loss_weight}")
    else:
        args.region_contrasive_loss_delta = 0.0
        args.region_contrasive_loss_weight = 0.0


    val_save_interval = _get_cfg(args.controlnet_train, "val_save_interval", 1000)           # steps
    num_val_samples_to_save = _get_cfg(args.controlnet_train, "num_val_samples_to_save", 4)  # samples
    log_loss_every = _get_cfg(args.controlnet_train, "log_loss_every", 10)                   # steps

    sample_every = int(_get_cfg(args.controlnet_train, "sample_every", 0) or 0)  # epochs
    sample_num_inference_steps = int(_get_cfg(args.controlnet_train, "sample_num_inference_steps", 30) or 30)
    sample_clip_q = float(_get_cfg(args.controlnet_train, "sample_clip_q", 0.995) or 0.995)
    sample_clip_stop_fraction = float(_get_cfg(args.controlnet_train, "sample_clip_stop_fraction", 0.7) or 0.7)
    sample_batch_size = int(_get_cfg(args.controlnet_train, "sample_batch_size", 1) or 1)
    save_samples = bool(_get_cfg(args.controlnet_train, "save_samples", True))

    # initialize tensorboard writer
    if rank == 0:
        tensorboard_path = os.path.join(args.tfevent_path, args.exp_name)
        Path(tensorboard_path).mkdir(parents=True, exist_ok=True)
        tensorboard_writer = SummaryWriter(tensorboard_path)
        # directory to save validation preview NIfTIs (image + label)
        val_preview_dir = _make_preview_dirs(args.output_dir, args.exp_name)

    # Step 1: set data loader
    train_loader, val_loader = prepare_maisi_controlnet_json_dataloader(
        json_data_list=args.json_data_list,
        data_base_dir=args.data_base_dir,
        rank=rank,
        world_size=world_size,
        batch_size=args.controlnet_train["batch_size"],
        cache_rate=args.controlnet_train["cache_rate"],
        fold=args.controlnet_train["fold"],
    )

    # Step 2: define diffusion model and controlnet
    # define diffusion Model
    unet = define_instance(args, "diffusion_unet_def").to(device)
    include_body_region = getattr(unet, "include_top_region_index_input", False)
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

    autoencoder = None
    if rank == 0 and args.trained_autoencoder_path is not None and os.path.exists(args.trained_autoencoder_path):
        autoencoder = define_instance(args, "autoencoder_def").to(device)
        ae_ckpt = torch.load(args.trained_autoencoder_path, map_location=device, weights_only=False)
        autoencoder.load_state_dict(ae_ckpt["autoencoder_state_dict"] if "autoencoder_state_dict" in ae_ckpt else ae_ckpt)
        autoencoder.eval()
        logger.info(f"Autoencoder loaded for validation previews: {args.trained_autoencoder_path}")
    elif rank == 0:
        logger.warning("No valid trained_autoencoder_path; validation previews will skip image decoding.")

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
        logger.info("train controlnet model from scratch.")
    # we freeze the parameters of the diffusion model.
    for p in unet.parameters():
        p.requires_grad = False

    noise_scheduler = define_instance(args, "noise_scheduler")

    # --- rflowclip sanity: for rectified flow we expect v-prediction ---
    if isinstance(noise_scheduler, RFlowScheduler):
        try:
            # some scheduler impls allow setting this
            noise_scheduler.prediction_type = DDPMPredictionType.V_PREDICTION
        except Exception:
            pass
        if getattr(noise_scheduler, "prediction_type", None) != DDPMPredictionType.V_PREDICTION:
            raise ValueError(
                "RFlowScheduler requires prediction_type=V_PREDICTION (v-target). "
                "Please set this in your noise_scheduler config to match the rflowclip diffusion model."
            )

    logger.info(f"noise_scheduler -> {noise_scheduler.__class__.__name__} | prediction_type -> {getattr(noise_scheduler, 'prediction_type', None)}")

    if use_ddp:
        controlnet = DDP(controlnet, device_ids=[device], output_device=rank, find_unused_parameters=True)

    # Step 3: training config
    weighted_loss = args.controlnet_train["weighted_loss"]
    weighted_loss_label = args.controlnet_train["weighted_loss_label"]

    # Configure region-balanced supervision.
    # Region-balanced supervision emphasizes the ROI without voxel-count weighting.
    # we default to region-balanced loss unless explicitly disabled in the JSON.
    use_region_balanced_loss = bool(_get_cfg(args.controlnet_train, "use_region_balanced_loss", weighted_loss > 1.0))
    roi_loss_fraction = float(_get_cfg(args.controlnet_train, "roi_loss_fraction", 0.5))
    roi_dilate_filter_size = int(_get_cfg(args.controlnet_train, "roi_dilate_filter_size", 3))
    roi_min_voxels = int(_get_cfg(args.controlnet_train, "roi_min_voxels", 1))

    if use_region_balanced_loss:
        logger.info(
            "Using region-balanced L1 loss (dilated ROI supervision): "
            f"roi_fraction={roi_loss_fraction}, roi_dilate_filter_size={roi_dilate_filter_size}, roi_min_voxels={roi_min_voxels}. "
            f"ROI labels={weighted_loss_label}"
        )
    elif weighted_loss > 1.0:
        logger.info(f"Using voxel-weighted L1 loss: weighted_loss={weighted_loss} on labels={weighted_loss_label}")

    optimizer = torch.optim.AdamW(params=controlnet.parameters(), lr=args.controlnet_train["lr"])
    total_steps = (args.controlnet_train["n_epochs"] * len(train_loader.dataset)) / args.controlnet_train["batch_size"]
    logger.info(f"total number of training steps: {total_steps}.")

    lr_scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=total_steps, power=2.0)

    # Step 4: training
    n_epochs = args.controlnet_train["n_epochs"]
    scaler = GradScaler("cuda")
    total_step = 0
    best_loss = 1e4

    # (kept for backward compatibility) weighted_loss only matters if use_region_balanced_loss is False.

    controlnet.train()
    unet.eval()
    prev_time = time.time()

    # ---- helper to dump a few validation previews (decoded image + binary label) ----
    def maybe_save_val_previews(step_idx: int):
        if rank != 0 or val_loader is None:
            return
        if val_save_interval <= 0 or (step_idx % val_save_interval) != 0:
            return
        if autoencoder is None:
            logger.warning("Skipping validation previews: autoencoder not available.")
            return

        saved = 0
        for vb in val_loader:
            # vb["image"] is latent embedding; vb["label"] is label in image space
            latents = vb["image"].to(device) * scale_factor
            labels = vb["label"].to(device)
            # decode latents -> images; if training in log-SUV01 space, invert for human-readable previews
            apply_inv = False
            try:
                apply_inv = hasattr(args, "controlnet_infer") and isinstance(args.controlnet_infer, dict) and int(args.controlnet_infer.get("modality", 1)) == 1
            except Exception:
                apply_inv = False
            imgs = _decode_latent_batch(autoencoder, latents, scale_factor=scale_factor, apply_inv_log01=apply_inv, suv_max=25.0)

            # Log to TB (middle slice) and save a few NIfTIs
            _add_tb_image_slices(tensorboard_writer, "val_preview", imgs, binarize_labels(labels.as_tensor().to(torch.uint8)).float(), step_idx)

            # save NIfTI pairs, use the label's affine/header as spatial ref
            for b in range(min(imgs.shape[0], num_val_samples_to_save)):
                # prepare file paths
                out_img = os.path.join(val_preview_dir, f"step{step_idx:08d}_sample{saved}_image.nii.gz")
                out_lbl = os.path.join(val_preview_dir, f"step{step_idx:08d}_sample{saved}_label.nii.gz")

                # label NIfTI for affine/header
                lbl_nib = _resolve_label_ref_nifti(vb, b, labels[b, 0])


                _save_nii_pair(imgs[b], binarize_labels(labels[b].as_tensor().to(torch.uint8)).float(), lbl_nib, out_img, out_lbl)
                saved += 1
                if saved >= num_val_samples_to_save:
                    break
            break  # one batch is enough for a snapshot

        logger.info(f"[val preview] saved {saved} (image+label) pairs at step {step_idx} -> {val_preview_dir}")

    for epoch in range(n_epochs):
        epoch_loss_ = 0
        for step, batch in enumerate(train_loader):
            # get image embedding and label mask and scale image embedding by the provided scale_factor
            images = batch["image"].to(device) * scale_factor
            labels = batch["label"].to(device)
            if labels.shape[1] != 1:
                raise ValueError(f"We expect labels with shape [B,1,X,Y,Z], yet got {labels.shape}")

            if args.use_region_contrasive_loss:
                labels_roi_free = remove_roi(labels)

            # get corresponding conditions
            if include_body_region:
                top_region_index_tensor = batch["top_region_index"].to(device)
                bottom_region_index_tensor = batch["bottom_region_index"].to(device)
            else:
                top_region_index_tensor = None
                bottom_region_index_tensor = None

            # Use the configured imaging modality.
            if include_modality:
                # Read modality conditioning from the batch when enabled.
                modality_tensor = batch.get("modality", torch.ones((len(images),), dtype=torch.long).to(device))
            else:
                modality_tensor = None

            spacing_tensor = batch["spacing"].to(device)

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=True):
                # generate random noise
                noise_shape = list(images.shape)
                noise = torch.randn(noise_shape, dtype=images.dtype).to(device)

                # create timesteps
                if isinstance(noise_scheduler, RFlowScheduler):
                    timesteps = noise_scheduler.sample_timesteps(images)
                else:
                    timesteps = torch.randint(
                        0, noise_scheduler.num_train_timesteps, (images.shape[0],), device=images.device
                    ).long()

                # --- 1. Compute model output for the conditioned labels ---
                model_output, _, _ = compute_model_output(
                    images,labels,noise,timesteps,noise_scheduler,
                    controlnet,unet,
                    spacing_tensor,
                    modality_tensor,
                    top_region_index_tensor,
                    bottom_region_index_tensor,
                    return_controlnet_blocks=False
                )

                if noise_scheduler.prediction_type == DDPMPredictionType.EPSILON:
                    model_gt = noise
                elif noise_scheduler.prediction_type == DDPMPredictionType.SAMPLE:
                    model_gt = images
                elif noise_scheduler.prediction_type == DDPMPredictionType.V_PREDICTION:
                    model_gt = images - noise
                else:
                    raise ValueError(
                        "noise scheduler prediction type has to be chosen from "
                        f"[{DDPMPredictionType.EPSILON},{DDPMPredictionType.SAMPLE},{DDPMPredictionType.V_PREDICTION}]",
                    )

                # --- 2. Calculate main loss ---
                # Prefer region-balanced supervision (fixed ROI fraction) over per-voxel weighting.
                # This avoids ROI size effects and is typically more stable for tumor masks.
                if use_region_balanced_loss:
                    loss, loss_roi, loss_bg, roi_vox = compute_region_balanced_l1_loss(
                        model_output=model_output,
                        model_gt=model_gt,
                        labels=labels,
                        roi_label_values=weighted_loss_label,
                        roi_fraction=roi_loss_fraction,
                        roi_dilate_filter_size=roi_dilate_filter_size,
                        min_roi_voxels=roi_min_voxels,
                    )

                    # lightweight logging (rank0 only)
                    if rank == 0 and (total_step % log_loss_every) == 0:
                        tensorboard_writer.add_scalar("train/main_loss_roi", float(loss_roi.detach().cpu().item()), total_step)
                        tensorboard_writer.add_scalar("train/main_loss_bg", float(loss_bg.detach().cpu().item()), total_step)
                        tensorboard_writer.add_scalar("train/main_loss_roi_vox", float(roi_vox.detach().cpu().item()), total_step)

                else:
                    # Fallback to voxel-weighted L1 when region-balanced supervision is disabled.
                    if weighted_loss > 1.0:
                        weights = torch.ones_like(images).to(images.device)
                        roi = torch.zeros([noise_shape[0]] + [1] + noise_shape[2:]).to(images.device)
                        interpolate_label = F.interpolate(labels.float(), size=images.shape[2:], mode="nearest")
                        for label in weighted_loss_label:
                            roi[interpolate_label == label] = 1
                        weights[roi.repeat(1, images.shape[1], 1, 1, 1) == 1] = weighted_loss
                        loss = (F.l1_loss(model_output.float(), model_gt.float(), reduction="none") * weights).mean()
                    else:
                        loss = F.l1_loss(model_output.float(), model_gt.float())

                # --- 3. Compute and add Contrastive Loss if enabled ---
                if args.use_region_contrasive_loss:
                    # Compute model output for the *ROI-free* labels
                    model_output_roi_free, _, _ = compute_model_output(
                        images,labels_roi_free,noise,timesteps,noise_scheduler,
                        controlnet,unet,
                        spacing_tensor,
                        modality_tensor,
                        top_region_index_tensor,
                        bottom_region_index_tensor,
                        return_controlnet_blocks=False
                    )

                    # roi_contrastive is the mask of the removed ROI
                    roi_contrastive = (labels_roi_free != labels).to(torch.uint8)  # 0/1 mask
                    # roi_contrastive_bg is the background mask (non-ROI, non-dilated ROI)
                    # dilate filter_size=3 is used in train_controlnet.py
                    roi_contrastive_bg = 1 - dilate(roi_contrastive, filter_size=3).to(torch.uint8)

                    loss_region_contrasive, loss_region_bg = compute_region_contrasive_loss(
                        model_output,model_output_roi_free,model_gt,
                        roi_contrastive,roi_contrastive_bg,
                        max_region_contrasive_loss=args.region_contrasive_loss_delta,
                        loss_contrastive = torch.nn.L1Loss(reduction = 'none')
                    )
                    final_loss_region_contrasive = loss_region_contrasive + loss_region_bg

                    # Log contrastive components
                    if rank == 0:
                        tensorboard_writer.add_scalar("train/loss_region_contrasive_iter", loss_region_contrasive.detach().cpu().item(), total_step)
                        tensorboard_writer.add_scalar("train/loss_region_bg_iter", loss_region_bg.detach().cpu().item(), total_step)

                    loss += args.region_contrasive_loss_weight * final_loss_region_contrasive


            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step()
            total_step += 1

            if rank == 0:
                # write train loss for each batch into tensorboard (throttled)
                if (total_step % log_loss_every) == 0:
                    tensorboard_writer.add_scalar("train/train_controlnet_loss_iter", loss.detach().cpu().item(), total_step)

                batches_done = step + 1
                batches_left = len(train_loader) - batches_done
                time_left = timedelta(seconds=batches_left * (time.time() - prev_time))
                prev_time = time.time()
                logger.info(
                    "\r[Epoch %d/%d] [Batch %d/%d] [LR: %.8f] [loss: %.4f] ETA: %s "
                    % (
                        epoch + 1,
                        n_epochs,
                        step + 1,
                        len(train_loader),
                        lr_scheduler.get_last_lr()[0],
                        loss.detach().cpu().item(),
                        time_left,
                    )
                )

                # ---- save a few decoded (image,label) pairs from validation every N steps ----
                #maybe_save_val_previews(total_step)

            epoch_loss_ += loss.detach()


        # ---- Optional: sample with ControlNet + RFlowScheduler (rflowclip-style) ----
        # Runs on rank0 only, and only when using RFlowScheduler.
        if (
            rank == 0
            and isinstance(noise_scheduler, RFlowScheduler)
            and sample_every > 0
            and ((epoch + 1) % sample_every == 0)
        ):
            try:
                ref_loader = val_loader if val_loader is not None else train_loader
                ref_batch = next(iter(ref_loader))

                # latent target shape in the same scaling space used by training
                ref_latents = (ref_batch["image"].to(device) * scale_factor)
                B = min(sample_batch_size, ref_latents.shape[0])
                ref_latents = ref_latents[:B]

                ref_labels = ref_batch["label"].to(device)[:B]
                ref_spacing = ref_batch["spacing"].to(device)[:B]

                ref_top = None
                ref_bottom = None
                if include_body_region:
                    ref_top = ref_batch["top_region_index"].to(device)[:B]
                    ref_bottom = ref_batch["bottom_region_index"].to(device)[:B]

                ref_class = None
                if include_modality:
                    ref_class = ref_batch.get("modality", torch.ones((B,), dtype=torch.long, device=device))[:B]

                # unwrap DDP if needed
                cnet_for_sample = controlnet.module if hasattr(controlnet, "module") else controlnet

                sampled_latents = sample_rflow_latents_with_quantile_clipping_controlnet(
                    controlnet=cnet_for_sample,
                    unet=unet,
                    scheduler=noise_scheduler,
                    latent_shape_like=ref_latents,
                    labels=ref_labels,
                    spacing_tensor=ref_spacing,
                    top_region_index_tensor=ref_top,
                    bottom_region_index_tensor=ref_bottom,
                    class_labels=ref_class,
                    num_inference_steps=sample_num_inference_steps,
                    clip_q=sample_clip_q,
                    clip_stop_fraction=sample_clip_stop_fraction,
                    amp=True,
                )

                # log simple stats
                tensorboard_writer.add_scalar("sample/latent_mean", float(sampled_latents.mean().item()), total_step)
                tensorboard_writer.add_scalar("sample/latent_std", float(sampled_latents.std().item()), total_step)

                # save samples
                if save_samples:
                    samples_dir = Path(args.model_dir) / "samples"
                    samples_dir.mkdir(parents=True, exist_ok=True)
                    out_path = samples_dir / f"{args.exp_name}_latent_sample_epoch_{epoch + 1:04d}.pt"
                    torch.save(
                        {
                            "epoch": epoch + 1,
                            "latent_scaled": sampled_latents.detach().cpu(),
                            "latent_unscaled": (sampled_latents / scale_factor).detach().cpu(),
                            "sample_num_inference_steps": sample_num_inference_steps,
                            "sample_clip_q": sample_clip_q,
                        },
                        out_path,
                    )
                    logger.info(f"[sample] saved latent sample -> {out_path} (steps={sample_num_inference_steps}, clip_q={sample_clip_q})")

                # decode + save nifti previews if autoencoder is available
                if autoencoder is not None:
                    apply_inv = False
                    try:
                        apply_inv = hasattr(args, "controlnet_infer") and isinstance(args.controlnet_infer, dict) and int(args.controlnet_infer.get("modality", 1)) == 1
                    except Exception:
                        apply_inv = False

                    decoded = _decode_latent_batch(
                        autoencoder,
                        sampled_latents,
                        scale_factor=scale_factor,
                        apply_inv_log01=apply_inv,
                        suv_max=25.0,
                    )

                    # log mid-slice to TB alongside conditioning mask
                    _add_tb_image_slices(
                        tensorboard_writer,
                        "sample",
                        decoded,
                        binarize_labels((ref_labels.as_tensor() if hasattr(ref_labels, "as_tensor") else ref_labels).to(torch.uint8)).float(),
                        total_step,
                    )

                    # save a few nifti pairs
                    for b in range(min(decoded.shape[0], num_val_samples_to_save)):
                        out_img = os.path.join(val_preview_dir, f"sample_epoch{epoch + 1:04d}_b{b}_image.nii.gz")
                        out_lbl = os.path.join(val_preview_dir, f"sample_epoch{epoch + 1:04d}_b{b}_label.nii.gz")
                        # best-effort affine/header from label meta
                        lbl_nib = _resolve_label_ref_nifti(ref_batch, b, ref_labels[b, 0])
                        _save_nii_pair(decoded[b], binarize_labels(((ref_labels[b].as_tensor() if hasattr(ref_labels[b], "as_tensor") else ref_labels[b])).to(torch.uint8)).float(), lbl_nib, out_img, out_lbl)
            except Exception as e:
                logger.warning(f"[sample] sampling failed (epoch {epoch + 1}): {e}")


        epoch_loss = epoch_loss_ / (step + 1)

        if use_ddp:
            dist.barrier()
            dist.all_reduce(epoch_loss, op=torch.distributed.ReduceOp.AVG)

        if rank == 0:
            tensorboard_writer.add_scalar("train/train_controlnet_loss_epoch", epoch_loss.cpu().item(), total_step)
            # save controlnet only on master GPU (rank 0)
            controlnet_state_dict = controlnet.module.state_dict() if world_size > 1 else controlnet.state_dict()
            torch.save(
                {
                    "epoch": epoch + 1,
                    "loss": epoch_loss,
                    "controlnet_state_dict": controlnet_state_dict,
                },
                f"{args.model_dir}/{args.exp_name}_current.pt",
            )

            if epoch_loss < best_loss:
                best_loss = epoch_loss
                logger.info(f"best loss -> {best_loss}.")
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "loss": best_loss,
                        "controlnet_state_dict": controlnet_state_dict,
                    },
                    f"{args.model_dir}/{args.exp_name}_best.pt",
                )

        torch.cuda.empty_cache()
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
