from __future__ import annotations

import argparse
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
from monai.data import DataLoader, partition_dataset
from monai.networks.schedulers import RFlowScheduler
from monai.networks.schedulers.ddpm import DDPMPredictionType
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from .diff_model_setting import initialize_distributed, load_config, setup_logging
from .utils import define_instance
from .data_helpers_weighted_loss import build_train_files_from_datalist, prepare_data
from .diffusion_helpers import (
    create_optimizer,
    create_lr_scheduler,
    calculate_scale_factor,
    load_unet,
    save_checkpoint,
)

# ---------------------------------------
# Helpers (DDP + TensorBoard + loss utils)
# ---------------------------------------

def is_rank0(local_rank: int) -> bool:
    return (not dist.is_initialized()) or local_rank == 0


def ddp_reduce_sums_and_count(
    sums: Dict[str, torch.Tensor], count: torch.Tensor
) -> tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """All-reduce scalar sums + count across ranks (SUM)."""
    if dist.is_initialized():
        for k in sums:
            dist.all_reduce(sums[k], op=torch.distributed.ReduceOp.SUM)
        dist.all_reduce(count, op=torch.distributed.ReduceOp.SUM)
    return sums, count


def latest_checkpoint_file(model_dir: str | Path, suffix: str = ".pt") -> Optional[Path]:
    """Find most recently modified checkpoint in model_dir (best-effort)."""
    model_dir = Path(model_dir)
    files = list(model_dir.glob(f"*{suffix}"))
    if not files:
        return None
    return max(files, key=lambda p: p.stat().st_mtime)


def _broadcast_weight_map(weight_map: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """
    Make weight_map broadcastable to `like` (B,C,Z,Y,X).
    Accepts weight_map of shape:
      - (B,Z,Y,X) or (B,1,Z,Y,X) or (B,C,Z,Y,X)
    Returns (B,C,Z,Y,X).
    """
    w = weight_map.float()
    if w.ndim == like.ndim - 1:
        w = w.unsqueeze(1)
    if w.ndim != like.ndim:
        raise ValueError(f"weight_map shape {tuple(w.shape)} incompatible with target {tuple(like.shape)}")
    if w.shape[1] == 1 and like.shape[1] != 1:
        w = w.expand(-1, like.shape[1], -1, -1, -1)
    return w


def _weighted_mean(x: torch.Tensor, w: torch.Tensor, normalize_by_weight_sum: bool) -> torch.Tensor:
    if normalize_by_weight_sum:
        return (x * w).sum() / (w.sum() + 1e-6)
    return (x * w).mean()


def _finite_diff_grads(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Forward finite differences for 3D tensor x with shape (B,C,Z,Y,X).
    Returns grads aligned to the "left" voxel:
      dz: (B,C,Z-1,Y,X)
      dy: (B,C,Z,Y-1,X)
      dx: (B,C,Z,Y,X-1)
    """
    dz = x[:, :, 1:, :, :] - x[:, :, :-1, :, :]
    dy = x[:, :, :, 1:, :] - x[:, :, :, :-1, :]
    dx = x[:, :, :, :, 1:] - x[:, :, :, :, :-1]
    return dz, dy, dx


def _estimate_x0_hat(
    noise_scheduler: torch.nn.Module,
    noisy_latent: torch.Tensor,
    timesteps: torch.Tensor,
    model_output: torch.Tensor,
    num_train_timesteps: int,
) -> torch.Tensor:
    """
    Estimate x0 (clean latent) from model_output and x_t=noisy_latent.

    - For RFlowScheduler: assume add_noise is linear interpolation between x0 and x1 (noise),
      and training target uses DDPMPredictionType.V_PREDICTION with model_gt = x0 - x1.
      Then: x_t = x0 + t*(x1-x0) = x0 - t*(x0-x1) => x0 = x_t + t*(x0-x1).
      If model_output ~= (x0-x1), x0_hat = x_t + t * model_output.

    - For DDPM-style schedulers: uses alpha_cumprod and prediction_type to compute x0_hat.
    """
    if isinstance(noise_scheduler, RFlowScheduler):
        # timesteps may be float in [0,1] or integer indices [0..T-1]
        t = timesteps.float()
        if t.max() > 1.01:  # likely integer indices
            denom = max(float(num_train_timesteps - 1), 1.0)
            t = t / denom
        # reshape to broadcast (B,1,1,1,1)
        while t.ndim < noisy_latent.ndim:
            t = t.view(-1, *([1] * (noisy_latent.ndim - 1)))
        return noisy_latent + t * model_output

    # --- DDPM-style x0 estimate ---
    pred_type = getattr(noise_scheduler, "prediction_type", None)
    if pred_type is None:
        # fall back: cannot estimate
        return noisy_latent

    # Try to get alphas_cumprod from scheduler (MONAI/DDPM scheduler keeps it)
    alphas_cumprod = None
    for attr in ("alphas_cumprod", "alphas_cumprod_t"):
        if hasattr(noise_scheduler, attr):
            alphas_cumprod = getattr(noise_scheduler, attr)
            break
    if alphas_cumprod is None:
        # common: noise_scheduler.alphas_cumprod
        if hasattr(noise_scheduler, "alphas_cumprod"):
            alphas_cumprod = noise_scheduler.alphas_cumprod

    if alphas_cumprod is None:
        return noisy_latent

    if not torch.is_tensor(alphas_cumprod):
        alphas_cumprod = torch.tensor(alphas_cumprod, device=noisy_latent.device, dtype=noisy_latent.dtype)
    else:
        alphas_cumprod = alphas_cumprod.to(device=noisy_latent.device, dtype=noisy_latent.dtype)

    # timesteps are integer for DDPM
    t_idx = timesteps.long().clamp(0, alphas_cumprod.numel() - 1)
    a = alphas_cumprod.gather(0, t_idx)
    # broadcast
    while a.ndim < noisy_latent.ndim:
        a = a.view(-1, *([1] * (noisy_latent.ndim - 1)))
    sqrt_a = torch.sqrt(a)
    sqrt_one_minus_a = torch.sqrt(1.0 - a)

    if pred_type == DDPMPredictionType.EPSILON:
        eps = model_output
        x0_hat = (noisy_latent - sqrt_one_minus_a * eps) / (sqrt_a + 1e-6)
    elif pred_type == DDPMPredictionType.SAMPLE:
        x0_hat = model_output
    elif pred_type == DDPMPredictionType.V_PREDICTION:
        v = model_output
        x0_hat = sqrt_a * noisy_latent - sqrt_one_minus_a * v
    else:
        x0_hat = noisy_latent
    return x0_hat


# ---------------------------------------
# Sampling helpers (RFlowScheduler + quantile clipping)
# ---------------------------------------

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

    Args:
        z: Tensor (B, C, Z, Y, X) (or any B,C,* shape) in latent space.
        q: Quantile in (0, 1). Typical values: 0.99–0.999. If q<=0 or q>=1, does nothing.
        eps: Lower bound for the clamp scale to avoid degenerate all-zero scales.

    Returns:
        The same tensor `z` (clipped in-place).
    """
    if q is None or not (0.0 < float(q) < 1.0):
        return z
    # quantile is more stable in fp32
    flat = z.detach().float().abs().reshape(z.shape[0], -1)
    s = torch.quantile(flat, float(q), dim=1)  # (B,)
    s = torch.clamp(s, min=float(eps))
    # reshape to broadcast (B, 1, 1, 1, 1)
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
    # H*W*D (or Z*Y*X) of the latent, for timestep transform logic (if enabled)
    input_img_size = int(torch.tensor(sample_like.shape[-3:], device="cpu").prod().item())

    # Try common signatures in order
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

    # Fall back: no extra args
    scheduler.set_timesteps(num_inference_steps=num_inference_steps, device=device)


@torch.no_grad()
def sample_rflow_latents_with_quantile_clipping(
    unet: torch.nn.Module,
    scheduler: RFlowScheduler,
    latent_shape_like: torch.Tensor,
    spacing_tensor: torch.Tensor,
    top_region_index_tensor: Optional[torch.Tensor] = None,
    bottom_region_index_tensor: Optional[torch.Tensor] = None,
    class_labels: Optional[torch.Tensor] = None,
    num_inference_steps: int = 30,
    clip_q: float = 0.995,
    amp: bool = True,
) -> torch.Tensor:
    """
    Rectified-flow sampling loop with per-step latent quantile clipping.

    Notes:
      - Expects the diffusion UNet to output v_pred compatible with RFlowScheduler.step().
      - Runs entirely in latent space (same space your model was trained on).

    Returns:
      sampled_latents: (B, C, Z, Y, X) in the SAME scaling space as `latent_shape_like`.
    """
    device = latent_shape_like.device
    include_body_region = getattr(unet, "include_top_region_index_input", False)
    include_modality = getattr(unet, "num_class_embeds", None) is not None

    # init from standard normal
    z = torch.randn_like(latent_shape_like)

    # timesteps for inference
    _rflow_set_timesteps_compat(scheduler, num_inference_steps=num_inference_steps, device=device, sample_like=z)
    timesteps = scheduler.timesteps

    # Ensure tensor on correct device
    if timesteps.device != device:
        timesteps = timesteps.to(device)

    # next timestep tensor (append 0 at end)
    next_timesteps = torch.cat((timesteps[1:], timesteps.new_tensor([0])))

    # Preserve train/eval mode
    was_training = unet.training
    unet.eval()

    # AMP context
    ctx = autocast("cuda", enabled=amp) if device.type == "cuda" else torch.autocast("cpu", enabled=False)

    with ctx:
        for t, t_next in zip(timesteps, next_timesteps):
            # unet expects a batch-shaped timesteps tensor
            if t.ndim == 0:
                t_batch = torch.full((z.shape[0],), t.item(), device=device, dtype=t.dtype)
            else:
                # already batch-shaped
                t_batch = t

            unet_inputs: Dict[str, Any] = {
                "x": z,
                "timesteps": t_batch,
                "spacing_tensor": spacing_tensor,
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
                if class_labels is None:
                    class_labels = torch.ones((z.shape[0],), dtype=torch.long, device=device)
                unet_inputs.update({"class_labels": class_labels})

            v_pred = unet(**unet_inputs)

            # scheduler.step returns (prev_sample, extra)
            z, _ = scheduler.step(v_pred, t, z, next_timestep=t_next)

            # ---- quantile clipping (Option #2) ----
            clip_latent_quantile_(z, q=clip_q)

    # restore mode
    unet.train(was_training)
    return z


# ---------------------------
# Train / Val loops
# ---------------------------

def train_one_epoch(
    epoch: int,
    unet: torch.nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.PolynomialLR,
    loss_pt: torch.nn.L1Loss,
    scaler: GradScaler,
    scale_factor: torch.Tensor,
    noise_scheduler: torch.nn.Module,
    num_images_per_batch: int,
    num_train_timesteps: int,
    device: torch.device,
    logger: logging.Logger,
    local_rank: int,
    writer: Optional[SummaryWriter] = None,
    amp: bool = True,
    # --- PET-guided losses ---
    compute_loss_weight: bool = True,          # whether dataloader returns loss_weight map
    loss_weight_key: str = "loss_weight",
    normalize_by_weight_sum: bool = True,
    # x0 auxiliary loss (weighted)
    lambda_x0: float = 0.0,
    # anti-speckle regularizers on x0_hat
    lambda_x0_grad: float = 0.0,
    lambda_x0_tv: float = 0.0,
) -> Dict[str, float]:
    """
    IMPORTANT CHANGE vs previous version:
      - Base diffusion loss is ALWAYS unweighted (standard objective).
      - SUV/body weighting is applied ONLY to an auxiliary x0 loss (and optional x0-grad/TV).
    """
    include_body_region = unet.include_top_region_index_input
    include_modality = unet.num_class_embeds is not None

    if is_rank0(local_rank):
        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(f"Epoch {epoch + 1}, lr {current_lr}.")

    # epoch accumulators (SUM over iters; will be DDP-reduced)
    loss_sums: Dict[str, torch.Tensor] = {
        "total": torch.zeros((), dtype=torch.float, device=device),
        "diff": torch.zeros((), dtype=torch.float, device=device),       # unweighted diffusion loss
        "x0": torch.zeros((), dtype=torch.float, device=device),         # weighted x0 loss
        "x0_grad": torch.zeros((), dtype=torch.float, device=device),    # gradient matching loss
        "x0_tv": torch.zeros((), dtype=torch.float, device=device),      # TV loss
    }
    count = torch.zeros((), dtype=torch.float, device=device)

    unet.train()
    for it, train_data in enumerate(train_loader, start=1):
        global_step = epoch * len(train_loader) + (it - 1)
        current_lr = optimizer.param_groups[0]["lr"]

        images = train_data["image"].to(device)
        images = images * scale_factor

        weight_map = None
        if compute_loss_weight and (loss_weight_key in train_data):
            weight_map = train_data[loss_weight_key].to(device)

        if include_body_region:
            top_region_index_tensor = train_data["top_region_index"].to(device)
            bottom_region_index_tensor = train_data["bottom_region_index"].to(device)
        if include_modality:
            modality_tensor = torch.ones((len(images),), dtype=torch.long).to(device)
        spacing_tensor = train_data["spacing"].to(device)

        optimizer.zero_grad(set_to_none=True)

        with autocast("cuda", enabled=amp):
            noise = torch.randn_like(images)

            if isinstance(noise_scheduler, RFlowScheduler):
                timesteps = noise_scheduler.sample_timesteps(images)
            else:
                timesteps = torch.randint(
                    0, num_train_timesteps, (images.shape[0],), device=images.device
                ).long()

            noisy_latent = noise_scheduler.add_noise(
                original_samples=images, noise=noise, timesteps=timesteps
            )

            unet_inputs = {
                "x": noisy_latent,
                "timesteps": timesteps,
                "spacing_tensor": spacing_tensor,
            }
            if include_body_region:
                unet_inputs.update(
                    {
                        "top_region_index_tensor": top_region_index_tensor,
                        "bottom_region_index_tensor": bottom_region_index_tensor,
                    }
                )
            if include_modality:
                unet_inputs.update({"class_labels": modality_tensor})

            model_output = unet(**unet_inputs)

            # --- build diffusion training target (unweighted) ---
            if noise_scheduler.prediction_type == DDPMPredictionType.EPSILON:
                model_gt = noise
            elif noise_scheduler.prediction_type == DDPMPredictionType.SAMPLE:
                model_gt = images
            elif noise_scheduler.prediction_type == DDPMPredictionType.V_PREDICTION:
                if isinstance(noise_scheduler, RFlowScheduler):
                    model_gt = images - noise
                else:
                    # MONAI DDPM V-pred uses v; many schedulers internally define it.
                    # A common convention is v = sqrt(a)*eps - sqrt(1-a)*x0; but we don't have a here.
                    model_gt = images - noise
            else:
                raise ValueError(
                    "noise scheduler prediction type has to be chosen from ",
                    f"[{DDPMPredictionType.EPSILON},{DDPMPredictionType.SAMPLE},{DDPMPredictionType.V_PREDICTION}]",
                )

            # ---- Base diffusion loss (UNWEIGHTED) ----
            diff = loss_pt(model_output.float(), model_gt.float())  # [B,C,Z,Y,X]
            diff_loss = diff.mean()

            # ---- Auxiliary x0 loss (WEIGHTED) ----
            x0_loss = torch.zeros((), device=device)
            x0_grad_loss = torch.zeros((), device=device)
            x0_tv_loss = torch.zeros((), device=device)

            if (lambda_x0 > 0.0 or lambda_x0_grad > 0.0 or lambda_x0_tv > 0.0):
                x0_hat = _estimate_x0_hat(
                    noise_scheduler=noise_scheduler,
                    noisy_latent=noisy_latent,
                    timesteps=timesteps,
                    model_output=model_output,
                    num_train_timesteps=num_train_timesteps,
                )

                if weight_map is not None:
                    w = _broadcast_weight_map(weight_map, like=images)
                else:
                    # no weights provided => uniform weights (in-body logic handled in data)
                    w = torch.ones_like(images)

                if lambda_x0 > 0.0:
                    x0_abs = torch.abs(x0_hat.float() - images.float())
                    x0_loss = _weighted_mean(x0_abs, w, normalize_by_weight_sum) * float(lambda_x0)

                if lambda_x0_grad > 0.0:
                    dz_hat, dy_hat, dx_hat = _finite_diff_grads(x0_hat.float())
                    dz_gt, dy_gt, dx_gt = _finite_diff_grads(images.float())

                    # Weight gradients by average weight of the adjacent voxels (simple + stable).
                    wz, wy, wx = _finite_diff_grads(w)
                    # wz/wy/wx currently are differences; we need mean weights instead:
                    wz = 0.5 * (w[:, :, 1:, :, :] + w[:, :, :-1, :, :])
                    wy = 0.5 * (w[:, :, :, 1:, :] + w[:, :, :, :-1, :])
                    wx = 0.5 * (w[:, :, :, :, 1:] + w[:, :, :, :, :-1])

                    gdiff = (
                        _weighted_mean(torch.abs(dz_hat - dz_gt), wz, normalize_by_weight_sum)
                        + _weighted_mean(torch.abs(dy_hat - dy_gt), wy, normalize_by_weight_sum)
                        + _weighted_mean(torch.abs(dx_hat - dx_gt), wx, normalize_by_weight_sum)
                    ) / 3.0
                    x0_grad_loss = gdiff * float(lambda_x0_grad)

                if lambda_x0_tv > 0.0:
                    dz, dy, dx = _finite_diff_grads(x0_hat.float())
                    # TV uses absolute gradient magnitude (no GT)
                    tv = (
                        _weighted_mean(torch.abs(dz), 0.5 * (w[:, :, 1:, :, :] + w[:, :, :-1, :, :]), normalize_by_weight_sum)
                        + _weighted_mean(torch.abs(dy), 0.5 * (w[:, :, :, 1:, :] + w[:, :, :, :-1, :]), normalize_by_weight_sum)
                        + _weighted_mean(torch.abs(dx), 0.5 * (w[:, :, :, :, 1:] + w[:, :, :, :, :-1]), normalize_by_weight_sum)
                    ) / 3.0
                    x0_tv_loss = tv * float(lambda_x0_tv)

            total_loss = diff_loss + x0_loss + x0_grad_loss + x0_tv_loss

        if amp:
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            optimizer.step()

        lr_scheduler.step()

        # epoch accumulators (detach => no graph)
        loss_sums["total"] += total_loss.detach()
        loss_sums["diff"] += diff_loss.detach()
        loss_sums["x0"] += x0_loss.detach()
        loss_sums["x0_grad"] += x0_grad_loss.detach()
        loss_sums["x0_tv"] += x0_tv_loss.detach()
        count += 1.0

        if is_rank0(local_rank):
            logger.info(
                "[{0}] epoch {1}, iter {2}/{3}, loss: {4:.4f} (diff={5:.4f}, x0={6:.4f}, x0g={7:.4f}, tv={8:.4f}), lr: {9:.12f}.".format(
                    str(datetime.now())[:19],
                    epoch + 1,
                    it,
                    len(train_loader),
                    float(total_loss.detach().item()),
                    float(diff_loss.detach().item()),
                    float(x0_loss.detach().item()),
                    float(x0_grad_loss.detach().item()),
                    float(x0_tv_loss.detach().item()),
                    float(current_lr),
                )
            )
            if writer is not None:
                writer.add_scalar("train/loss_total_iter", float(total_loss.detach().item()), global_step)
                writer.add_scalar("train/loss_diff_iter", float(diff_loss.detach().item()), global_step)
                writer.add_scalar("train/loss_x0_iter", float(x0_loss.detach().item()), global_step)
                writer.add_scalar("train/loss_x0_grad_iter", float(x0_grad_loss.detach().item()), global_step)
                writer.add_scalar("train/loss_x0_tv_iter", float(x0_tv_loss.detach().item()), global_step)
                writer.add_scalar("train/lr", float(current_lr), global_step)

    # DDP reduce => correct epoch averages across all ranks
    loss_sums, count = ddp_reduce_sums_and_count(loss_sums, count)
    loss_avgs = {k: (loss_sums[k] / count).item() for k in loss_sums}

    if is_rank0(local_rank):
        logger.info(
            f"epoch {epoch + 1} average train loss: {loss_avgs['total']:.4f} "
            f"(diff={loss_avgs['diff']:.4f}, x0={loss_avgs['x0']:.4f}, x0g={loss_avgs['x0_grad']:.4f}, tv={loss_avgs['x0_tv']:.4f})."
        )
        if writer is not None:
            writer.add_scalar("train/loss_total_epoch", loss_avgs["total"], epoch)
            writer.add_scalar("train/loss_diff_epoch", loss_avgs["diff"], epoch)
            writer.add_scalar("train/loss_x0_epoch", loss_avgs["x0"], epoch)
            writer.add_scalar("train/loss_x0_grad_epoch", loss_avgs["x0_grad"], epoch)
            writer.add_scalar("train/loss_x0_tv_epoch", loss_avgs["x0_tv"], epoch)
            writer.flush()

    return loss_avgs


@torch.no_grad()
def validate_one_epoch(
    epoch: int,
    unet: torch.nn.Module,
    val_loader: DataLoader,
    loss_pt: torch.nn.L1Loss,
    scale_factor: torch.Tensor,
    noise_scheduler: torch.nn.Module,
    num_train_timesteps: int,
    device: torch.device,
    logger: logging.Logger,
    local_rank: int,
    writer: Optional[SummaryWriter] = None,
    amp: bool = True,
    # optional: evaluate x0 auxiliary too (same settings as train)
    compute_loss_weight: bool = True,
    loss_weight_key: str = "loss_weight",
    normalize_by_weight_sum: bool = True,
    lambda_x0: float = 0.0,
    lambda_x0_grad: float = 0.0,
    lambda_x0_tv: float = 0.0,
) -> Dict[str, float]:
    include_body_region = unet.include_top_region_index_input
    include_modality = unet.num_class_embeds is not None

    loss_sums: Dict[str, torch.Tensor] = {
        "total": torch.zeros((), dtype=torch.float, device=device),
        "diff": torch.zeros((), dtype=torch.float, device=device),
        "x0": torch.zeros((), dtype=torch.float, device=device),
        "x0_grad": torch.zeros((), dtype=torch.float, device=device),
        "x0_tv": torch.zeros((), dtype=torch.float, device=device),
    }
    count = torch.zeros((), dtype=torch.float, device=device)

    unet.eval()
    for it, val_data in enumerate(val_loader, start=1):
        global_step = epoch * len(val_loader) + (it - 1)

        images = val_data["image"].to(device)
        images = images * scale_factor

        weight_map = None
        if compute_loss_weight and (loss_weight_key in val_data):
            weight_map = val_data[loss_weight_key].to(device)

        if include_body_region:
            top_region_index_tensor = val_data["top_region_index"].to(device)
            bottom_region_index_tensor = val_data["bottom_region_index"].to(device)
        if include_modality:
            modality_tensor = torch.ones((len(images),), dtype=torch.long).to(device)
        spacing_tensor = val_data["spacing"].to(device)

        with autocast("cuda", enabled=amp):
            noise = torch.randn_like(images)

            if isinstance(noise_scheduler, RFlowScheduler):
                timesteps = noise_scheduler.sample_timesteps(images)
            else:
                timesteps = torch.randint(
                    0, num_train_timesteps, (images.shape[0],), device=images.device
                ).long()

            noisy_latent = noise_scheduler.add_noise(
                original_samples=images, noise=noise, timesteps=timesteps
            )

            unet_inputs = {
                "x": noisy_latent,
                "timesteps": timesteps,
                "spacing_tensor": spacing_tensor,
            }
            if include_body_region:
                unet_inputs.update(
                    {
                        "top_region_index_tensor": top_region_index_tensor,
                        "bottom_region_index_tensor": bottom_region_index_tensor,
                    }
                )
            if include_modality:
                unet_inputs.update({"class_labels": modality_tensor})

            model_output = unet(**unet_inputs)

            if noise_scheduler.prediction_type == DDPMPredictionType.EPSILON:
                model_gt = noise
            elif noise_scheduler.prediction_type == DDPMPredictionType.SAMPLE:
                model_gt = images
            elif noise_scheduler.prediction_type == DDPMPredictionType.V_PREDICTION:
                if isinstance(noise_scheduler, RFlowScheduler):
                    model_gt = images - noise
                else:
                    model_gt = images - noise
            else:
                raise ValueError(
                    "noise scheduler prediction type has to be chosen from ",
                    f"[{DDPMPredictionType.EPSILON},{DDPMPredictionType.SAMPLE},{DDPMPredictionType.V_PREDICTION}]",
                )

            diff_loss = loss_pt(model_output.float(), model_gt.float()).mean()

            x0_loss = torch.zeros((), device=device)
            x0_grad_loss = torch.zeros((), device=device)
            x0_tv_loss = torch.zeros((), device=device)

            if (lambda_x0 > 0.0 or lambda_x0_grad > 0.0 or lambda_x0_tv > 0.0):
                x0_hat = _estimate_x0_hat(
                    noise_scheduler=noise_scheduler,
                    noisy_latent=noisy_latent,
                    timesteps=timesteps,
                    model_output=model_output,
                    num_train_timesteps=num_train_timesteps,
                )

                if weight_map is not None:
                    w = _broadcast_weight_map(weight_map, like=images)
                else:
                    w = torch.ones_like(images)

                if lambda_x0 > 0.0:
                    x0_abs = torch.abs(x0_hat.float() - images.float())
                    x0_loss = _weighted_mean(x0_abs, w, normalize_by_weight_sum) * float(lambda_x0)

                if lambda_x0_grad > 0.0:
                    dz_hat, dy_hat, dx_hat = _finite_diff_grads(x0_hat.float())
                    dz_gt, dy_gt, dx_gt = _finite_diff_grads(images.float())
                    wz = 0.5 * (w[:, :, 1:, :, :] + w[:, :, :-1, :, :])
                    wy = 0.5 * (w[:, :, :, 1:, :] + w[:, :, :, :-1, :])
                    wx = 0.5 * (w[:, :, :, :, 1:] + w[:, :, :, :, :-1])
                    gdiff = (
                        _weighted_mean(torch.abs(dz_hat - dz_gt), wz, normalize_by_weight_sum)
                        + _weighted_mean(torch.abs(dy_hat - dy_gt), wy, normalize_by_weight_sum)
                        + _weighted_mean(torch.abs(dx_hat - dx_gt), wx, normalize_by_weight_sum)
                    ) / 3.0
                    x0_grad_loss = gdiff * float(lambda_x0_grad)

                if lambda_x0_tv > 0.0:
                    dz, dy, dx = _finite_diff_grads(x0_hat.float())
                    tv = (
                        _weighted_mean(torch.abs(dz), 0.5 * (w[:, :, 1:, :, :] + w[:, :, :-1, :, :]), normalize_by_weight_sum)
                        + _weighted_mean(torch.abs(dy), 0.5 * (w[:, :, :, 1:, :] + w[:, :, :, :-1, :]), normalize_by_weight_sum)
                        + _weighted_mean(torch.abs(dx), 0.5 * (w[:, :, :, :, 1:] + w[:, :, :, :, :-1]), normalize_by_weight_sum)
                    ) / 3.0
                    x0_tv_loss = tv * float(lambda_x0_tv)

            total_loss = diff_loss + x0_loss + x0_grad_loss + x0_tv_loss

        loss_sums["total"] += total_loss.detach()
        loss_sums["diff"] += diff_loss.detach()
        loss_sums["x0"] += x0_loss.detach()
        loss_sums["x0_grad"] += x0_grad_loss.detach()
        loss_sums["x0_tv"] += x0_tv_loss.detach()
        count += 1.0

        if is_rank0(local_rank) and writer is not None:
            writer.add_scalar("val/loss_total_iter", float(total_loss.item()), global_step)
            writer.add_scalar("val/loss_diff_iter", float(diff_loss.item()), global_step)
            writer.add_scalar("val/loss_x0_iter", float(x0_loss.item()), global_step)
            writer.add_scalar("val/loss_x0_grad_iter", float(x0_grad_loss.item()), global_step)
            writer.add_scalar("val/loss_x0_tv_iter", float(x0_tv_loss.item()), global_step)

    loss_sums, count = ddp_reduce_sums_and_count(loss_sums, count)
    loss_avgs = {k: (loss_sums[k] / count).item() for k in loss_sums}

    if is_rank0(local_rank):
        logger.info(
            f"epoch {epoch + 1} average val loss: {loss_avgs['total']:.4f} "
            f"(diff={loss_avgs['diff']:.4f}, x0={loss_avgs['x0']:.4f}, x0g={loss_avgs['x0_grad']:.4f}, tv={loss_avgs['x0_tv']:.4f})."
        )
        if writer is not None:
            writer.add_scalar("val/loss_total_epoch", loss_avgs["total"], epoch)
            writer.add_scalar("val/loss_diff_epoch", loss_avgs["diff"], epoch)
            writer.add_scalar("val/loss_x0_epoch", loss_avgs["x0"], epoch)
            writer.add_scalar("val/loss_x0_grad_epoch", loss_avgs["x0_grad"], epoch)
            writer.add_scalar("val/loss_x0_tv_epoch", loss_avgs["x0_tv"], epoch)
            writer.flush()

    return loss_avgs


# ---------------------------
# Main
# ---------------------------

def diff_model_train(
    env_config_path: str,
    model_config_path: str,
    model_def_path: str,
    num_gpus: int,
    amp: bool = True,
    device_key: str = "device",
) -> None:
    args = load_config(env_config_path, model_config_path, model_def_path)
    local_rank, world_size, device = initialize_distributed(num_gpus, device_key)
    logger = setup_logging("training")

    logger.info(f"Using {device} of {world_size}")

    if local_rank == 0:
        logger.info(f"[config] ckpt_folder -> {args.model_dir}.")
        logger.info(f"[config] data_root -> {args.embedding_base_dir}.")
        logger.info(f"[config] data_list -> {args.json_data_list}.")
        logger.info(f"[config] lr -> {args.diffusion_unet_train['lr']}.")
        logger.info(f"[config] num_epochs -> {args.diffusion_unet_train['n_epochs']}.")
        logger.info(f"[config] num_train_timesteps -> {args.noise_scheduler['num_train_timesteps']}.")
        Path(args.model_dir).mkdir(parents=True, exist_ok=True)

    # TensorBoard (rank0 only)
    writer: Optional[SummaryWriter] = None
    if is_rank0(local_rank):
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        tb_logdir = Path(args.model_dir) / "runs" / run_id
        tb_logdir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(tb_logdir))
        logger.info(f"[tensorboard] logdir -> {tb_logdir}")

    unet = load_unet(args, device, logger)
    noise_scheduler = define_instance(args, "noise_scheduler")
    include_body_region = unet.include_top_region_index_input

    train_files = build_train_files_from_datalist(
        args.json_data_list, args.data_base_dir, args.embedding_base_dir
    )
    if local_rank == 0:
        logger.info(f"num_files_train: {len(train_files)}")

    if dist.is_initialized():
        train_files = partition_dataset(
            data=train_files, shuffle=True, num_partitions=dist.get_world_size(), even_divisible=True
        )[local_rank]

    # Whole-volume loader (latent + PET used ONLY to build loss_weight map)
    keep_pet = args.diffusion_unet_train.get("keep_pet", False)
    align_pet = args.diffusion_unet_train.get("align_pet", "shape")

    compute_loss_weight = bool(args.diffusion_unet_train.get("use_weighted_loss", True))
    loss_weight_key = args.diffusion_unet_train.get("loss_weight_key", "loss_weight")
    normalize_by_weight_sum = bool(args.diffusion_unet_train.get("normalize_by_weight_sum", True))

    body_threshold = args.diffusion_unet_train.get("body_threshold", 0.05)
    weight_outside = args.diffusion_unet_train.get("weight_outside", 0.05)

    suv_thresholds = (
        args.diffusion_unet_train.get("suv_thresholds")
        or args.diffusion_unet_train.get("suv_tiers")
        or None
    )
    suv_threshold_weights = (
        args.diffusion_unet_train.get("suv_threshold_weights")
        or args.diffusion_unet_train.get("tier_weights")
        or None
    )
    suv_high_threshold = args.diffusion_unet_train.get("suv_high_threshold", 2.5)
    weight_low = args.diffusion_unet_train.get("weight_low", 1.0)
    weight_high = args.diffusion_unet_train.get("weight_high", 3.0)
    suv_very_high_threshold = args.diffusion_unet_train.get("suv_very_high_threshold", 8.0)
    weight_very_high = args.diffusion_unet_train.get("weight_very_high", 5.0)

    normalize_in_body_mean_to_one = args.diffusion_unet_train.get("normalize_in_body_mean_to_one", True)
    divisible_pad_k = args.diffusion_unet_train.get("divisible_pad_k", 16)

    # Auxiliary loss weights (NEW)
    # These are applied in LATENT space (no decode required).
    lambda_x0 = float(args.diffusion_unet_train.get("lambda_x0", 0.10))
    lambda_x0_grad = float(args.diffusion_unet_train.get("lambda_x0_grad", 0.01))
    lambda_x0_tv = float(args.diffusion_unet_train.get("lambda_x0_tv", 0.0))

    if local_rank == 0:
        logger.info(
            f"[loss] diffusion base UNWEIGHTED; aux x0: lambda_x0={lambda_x0}, "
            f"lambda_x0_grad={lambda_x0_grad}, lambda_x0_tv={lambda_x0_tv}."
        )

    train_loader = prepare_data(
        train_files,
        device,
        args.diffusion_unet_train["cache_rate"],
        batch_size=args.diffusion_unet_train["batch_size"],
        include_body_region=include_body_region,
        compute_loss_weight=compute_loss_weight,
        keep_pet=keep_pet,
        align_pet=align_pet,
        body_threshold=body_threshold,
        weight_outside=weight_outside,
        suv_thresholds=suv_thresholds,
        suv_threshold_weights=suv_threshold_weights,
        suv_high_threshold=suv_high_threshold,
        weight_low=weight_low,
        weight_high=weight_high,
        suv_very_high_threshold=suv_very_high_threshold,
        weight_very_high=weight_very_high,
        normalize_in_body_mean_to_one=normalize_in_body_mean_to_one,
        divisible_pad_k=divisible_pad_k,
    )

    # Optional validation loader (best-effort)
    val_loader: Optional[DataLoader] = None
    val_list_path = getattr(args, "json_data_list_val", None)
    if val_list_path is None and isinstance(getattr(args, "diffusion_unet_train", None), dict):
        val_list_path = args.diffusion_unet_train.get("json_data_list_val") or args.diffusion_unet_train.get("val_json")

    if val_list_path:
        try:
            val_files = build_train_files_from_datalist(val_list_path, args.data_base_dir, args.embedding_base_dir)
            if local_rank == 0:
                logger.info(f"num_files_val: {len(val_files)}")

            if dist.is_initialized():
                val_files = partition_dataset(
                    data=val_files, shuffle=False, num_partitions=dist.get_world_size(), even_divisible=True
                )[local_rank]

            val_cache_rate = args.diffusion_unet_train.get("val_cache_rate", args.diffusion_unet_train["cache_rate"])
            val_loader = prepare_data(
                val_files,
                device,
                val_cache_rate,
                batch_size=args.diffusion_unet_train["batch_size"],
                include_body_region=include_body_region,
                compute_loss_weight=compute_loss_weight,
                keep_pet=False,
                align_pet=align_pet,
                body_threshold=body_threshold,
                weight_outside=weight_outside,
                suv_thresholds=suv_thresholds,
                suv_threshold_weights=suv_threshold_weights,
                suv_high_threshold=suv_high_threshold,
                weight_low=weight_low,
                weight_high=weight_high,
                suv_very_high_threshold=suv_very_high_threshold,
                weight_very_high=weight_very_high,
                normalize_in_body_mean_to_one=normalize_in_body_mean_to_one,
                divisible_pad_k=divisible_pad_k,
            )
        except Exception as e:
            if is_rank0(local_rank):
                logger.warning(f"Could not build val_loader from {val_list_path}: {e}")
            val_loader = None

    scale_factor = calculate_scale_factor(train_loader, device, logger)
    optimizer = create_optimizer(unet, args.diffusion_unet_train["lr"])

    total_steps = (args.diffusion_unet_train["n_epochs"] * len(train_loader.dataset)) / args.diffusion_unet_train["batch_size"]
    lr_scheduler = create_lr_scheduler(optimizer, total_steps)

    loss_pt = torch.nn.L1Loss(reduction="none")
    scaler = GradScaler("cuda")

    torch.set_float32_matmul_precision("highest")
    logger.info("torch.set_float32_matmul_precision -> highest.")

    best_score = float("inf")
    model_name = getattr(args, "model_name", None)
    if model_name is None and isinstance(getattr(args, "diffusion_unet_train", None), dict):
        model_name = args.diffusion_unet_train.get("model_name") or args.diffusion_unet_train.get("name")
    if not model_name:
        model_name = "diffusion_unet"

    for epoch in range(args.diffusion_unet_train["n_epochs"]):
        train_losses = train_one_epoch(
            epoch,
            unet,
            train_loader,
            optimizer,
            lr_scheduler,
            loss_pt,
            scaler,
            scale_factor,
            noise_scheduler,
            args.diffusion_unet_train["batch_size"],
            args.noise_scheduler["num_train_timesteps"],
            device,
            logger,
            local_rank,
            writer=writer,
            amp=amp,
            compute_loss_weight=compute_loss_weight,
            loss_weight_key=loss_weight_key,
            normalize_by_weight_sum=normalize_by_weight_sum,
            lambda_x0=lambda_x0,
            lambda_x0_grad=lambda_x0_grad,
            lambda_x0_tv=lambda_x0_tv,
        )

        val_losses: Optional[Dict[str, float]] = None
        if val_loader is not None:
            val_losses = validate_one_epoch(
                epoch,
                unet,
                val_loader,
                loss_pt,
                scale_factor,
                noise_scheduler,
                args.noise_scheduler["num_train_timesteps"],
                device,
                logger,
                local_rank,
                writer=writer,
                amp=amp,
                compute_loss_weight=compute_loss_weight,
                loss_weight_key=loss_weight_key,
                normalize_by_weight_sum=normalize_by_weight_sum,
                lambda_x0=lambda_x0,
                lambda_x0_grad=lambda_x0_grad,
                lambda_x0_tv=lambda_x0_tv,
            )

        # Optional: run a (rank0) sampling pass every N epochs (RFlowScheduler only)
        # This is where we apply **per-step latent quantile clipping** ("option #2").
        if (
            is_rank0(local_rank)
            and isinstance(noise_scheduler, RFlowScheduler)
            and int(args.diffusion_unet_train.get("sample_every", 0)) > 0
            and ((epoch + 1) % int(args.diffusion_unet_train.get("sample_every", 0)) == 0)
        ):
            try:
                sample_steps = int(args.diffusion_unet_train.get("sample_num_inference_steps", 30))
                clip_q = float(args.diffusion_unet_train.get("sample_clip_q", 0.995))
                sample_bsz = int(args.diffusion_unet_train.get("sample_batch_size", 1))
                save_samples = bool(args.diffusion_unet_train.get("save_samples", True))

                # Use a real batch only to grab the correct shapes + conditioning tensors
                ref_loader = val_loader if val_loader is not None else train_loader
                ref_batch = next(iter(ref_loader))

                # latent target shape in the same scaling space used by training
                ref_latents = (ref_batch["image"].to(device) * scale_factor)
                B = min(sample_bsz, ref_latents.shape[0])
                ref_latents = ref_latents[:B]

                spacing_tensor = ref_batch["spacing"].to(device)[:B]

                top_region_index_tensor = None
                bottom_region_index_tensor = None
                if include_body_region:
                    top_region_index_tensor = ref_batch["top_region_index"].to(device)[:B]
                    bottom_region_index_tensor = ref_batch["bottom_region_index"].to(device)[:B]

                class_labels = None
                if unet.num_class_embeds is not None:
                    class_labels = torch.ones((B,), dtype=torch.long, device=device)

                sampled = sample_rflow_latents_with_quantile_clipping(
                    unet=unet,
                    scheduler=noise_scheduler,
                    latent_shape_like=ref_latents,
                    spacing_tensor=spacing_tensor,
                    top_region_index_tensor=top_region_index_tensor,
                    bottom_region_index_tensor=bottom_region_index_tensor,
                    class_labels=class_labels,
                    num_inference_steps=sample_steps,
                    clip_q=clip_q,
                    amp=amp,
                )

                # Logging (rank0 only)
                if writer is not None:
                    writer.add_scalar("sample/latent_mean", float(sampled.mean().item()), epoch)
                    writer.add_scalar("sample/latent_std", float(sampled.std().item()), epoch)
                    # center slice of first sample+channel for quick sanity checks
                    zc = sampled[0, 0]
                    midz = zc.shape[0] // 2
                    sl = zc[midz].detach().float()
                    sl = (sl - sl.min()) / (sl.max() - sl.min() + 1e-6)
                    writer.add_image("sample/latent_mid_slice", sl.unsqueeze(0), epoch, dataformats="CHW")
                    writer.flush()

                # Save to disk (scaled + unscaled)
                if save_samples:
                    samples_dir = Path(args.model_dir) / "samples"
                    samples_dir.mkdir(parents=True, exist_ok=True)
                    out_path = samples_dir / f"latent_sample_epoch_{epoch + 1:04d}.pt"
                    torch.save(
                        {
                            "epoch": epoch + 1,
                            "latent_scaled": sampled.detach().cpu(),
                            "latent_unscaled": (sampled / scale_factor).detach().cpu(),
                            "sample_num_inference_steps": sample_steps,
                            "sample_clip_q": clip_q,
                        },
                        out_path,
                    )
                    logger.info(f"[sample] saved latent sample -> {out_path} (steps={sample_steps}, clip_q={clip_q})")
            except Exception as e:
                logger.warning(f"[sample] sampling failed (epoch {epoch + 1}): {e}")

        # rank0: checkpointing and best-tracking
        if (torch.cuda.device_count() == 1 or local_rank == 0) and epoch % 10 == 0:
            train_epoch_loss = float(train_losses["total"])

            print("Saving checkpoint... ", args.model_dir)
            save_checkpoint(
                epoch,
                unet,
                train_epoch_loss,
                args.noise_scheduler["num_train_timesteps"],
                scale_factor,
                args.model_dir,
                args,
            )

            score = float(val_losses["total"]) if val_losses is not None else train_epoch_loss
            if score < best_score:
                best_score = score
                last_ckpt = latest_checkpoint_file(args.model_dir, suffix=".pt")
                if last_ckpt is None:
                    logger.warning("Best score improved, but could not find a .pt to copy for best checkpoint.")
                else:
                    best_dir = Path(args.model_dir) / "best"
                    best_dir.mkdir(parents=True, exist_ok=True)
                    best_path = best_dir / f"{model_name}_best_epoch_{epoch + 1}.pt"
                    shutil.copy2(last_ckpt, best_path)
                    logger.info(f"New best checkpoint copied to: {best_path} (score={best_score:.6f})")
    if writer is not None:
        writer.close()

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diffusion Model Training (aux x0 loss + anti-speckle)")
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
    parser.add_argument("--no_amp", dest="amp", action="store_false", help="Disable automatic mixed precision training")
    parser.add_argument("--device_key", type=str, default="cuda", help="Device key")
    args = parser.parse_args()
    diff_model_train(args.env_config, args.model_config, args.model_def, args.num_gpus, args.amp, args.device_key)
