#!/usr/bin/env python3
"""Sample a PET volume from the trained rectified-flow U-Net without ControlNet."""

from __future__ import annotations

import argparse
import json
from argparse import Namespace
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.inferers import SlidingWindowInferer
from monai.networks.schedulers import RFlowScheduler
from monai.networks.schedulers.ddpm import DDPMPredictionType

from scripts.diff_model_train_weighted_loss_x0aux_rflowclip import sample_rflow_latents_with_quantile_clipping
from scripts.utils import define_instance, dynamic_infer, inv_log01_torch


class _Decoder(torch.nn.Module):
    def __init__(self, autoencoder: torch.nn.Module, scale_factor: float):
        super().__init__()
        self.autoencoder = autoencoder
        self.scale_factor = scale_factor

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return self.autoencoder.decode_stage_2_outputs(latents / self.scale_factor)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", default=str(repo_root / "training/pet_custom/configs/config_maisi_diff_model_fold0.json"))
    parser.add_argument("--model-def", default=str(repo_root / "training/pet_custom/configs/config_maisi3d-rflow.json"))
    parser.add_argument("--environment", default=str(repo_root / "training/pet_custom/configs/environment_maisi_diff_model_fold0.json"))
    parser.add_argument("--vae-checkpoint", default=str(repo_root / "weights/vae_pet_logscale_epoch8.pt"))
    parser.add_argument("--diffusion-checkpoint", default=str(repo_root / "weights/diffusion_unet_pet_epoch141.pt"))
    parser.add_argument("--output", required=True, help="Output PET NIfTI filename")
    parser.add_argument("--shape", nargs=3, type=int, default=(256, 256, 512), metavar=("X", "Y", "Z"))
    parser.add_argument("--spacing", nargs=3, type=float, default=(2.0364, 2.0364, 3.0), metavar=("SX", "SY", "SZ"))
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--modality", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--clip-quantile", type=float, default=0.995)
    args = parser.parse_args()

    shape = tuple(args.shape)
    if any(size <= 0 or size % 4 for size in shape):
        parser.error("each output dimension must be a positive multiple of 4")
    if args.steps <= 0:
        parser.error("--steps must be positive")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    with open(args.model_config, "r") as stream:
        model_config = json.load(stream)
    with open(args.model_def, "r") as stream:
        model_def = json.load(stream)
    with open(args.environment, "r") as stream:
        env_config = json.load(stream)
    cfg = Namespace(**{**env_config, **model_config, **model_def})

    autoencoder = define_instance(cfg, "autoencoder_def").to(device).eval()
    autoencoder.load_state_dict(torch.load(args.vae_checkpoint, map_location=device, weights_only=True), strict=True)

    unet = define_instance(cfg, "diffusion_unet_def").to(device).eval()
    diffusion_checkpoint = torch.load(args.diffusion_checkpoint, map_location=device, weights_only=False)
    unet.load_state_dict(diffusion_checkpoint["unet_state_dict"], strict=True)
    scale_factor = float(diffusion_checkpoint["scale_factor"])

    scheduler = define_instance(cfg, "noise_scheduler")
    if not isinstance(scheduler, RFlowScheduler):
        raise TypeError("the selected configuration must define an RFlowScheduler")
    scheduler.prediction_type = DDPMPredictionType.V_PREDICTION

    latent_channels = int(model_def["latent_channels"])
    latent_shape = (1, latent_channels, shape[0] // 4, shape[1] // 4, shape[2] // 4)
    latent_noise = torch.randn(latent_shape, device=device)
    spacing_tensor = torch.tensor(args.spacing, dtype=torch.float32, device=device).unsqueeze(0) * 100.0
    class_labels = torch.tensor([args.modality], dtype=torch.long, device=device)

    latents = sample_rflow_latents_with_quantile_clipping(
        unet=unet,
        scheduler=scheduler,
        latent_shape_like=latent_noise,
        spacing_tensor=spacing_tensor,
        class_labels=class_labels,
        num_inference_steps=args.steps,
        clip_q=args.clip_quantile,
    )

    decoder = _Decoder(autoencoder, scale_factor).to(device).eval()
    inferer = SlidingWindowInferer(
        roi_size=(80, 80, 80),
        sw_batch_size=1,
        mode="gaussian",
        overlap=0.4,
        sw_device=device,
        device=torch.device("cpu"),
    )
    with torch.inference_mode():
        pet = dynamic_infer(inferer, decoder, latents)
        pet = inv_log01_torch(pet.float(), suv_max=25.0).squeeze().cpu().numpy().astype(np.float32)
    if pet.shape != shape:
        raise RuntimeError(f"decoded volume has shape {pet.shape}, expected {shape}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([args.spacing[0], args.spacing[1], args.spacing[2], 1.0]).astype(np.float64)
    nib.save(nib.Nifti1Image(pet, affine), str(output))
    print(f"Saved diffusion U-Net sample: {output} shape={pet.shape} spacing={tuple(args.spacing)}")


if __name__ == "__main__":
    main()
