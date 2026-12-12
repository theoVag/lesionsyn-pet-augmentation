"""data_helpers_weighted_loss.py

Whole-volume latent diffusion training helpers with PET-guided *weighted loss*.

Why this file exists:
  - Patch-based training (esp. SUV-balanced crops) can harm *global* whole-body realism
    because the model never sees the entire body context.
  - For whole-body generation, it is usually better to train on the whole latent volume
    and bias learning toward high-SUV regions via a voxel-wise loss weight map.

This file:
  1) Builds a training file list mapping
        embeddings/SUV/<ID>_emb.nii.gz  <->  preprocessed_data_miccai_v6/SUV/<ID>.nii.gz
  2) Loads both latent ("image") and PET ("pet"), resamples PET to latent grid
  3) Computes a weight map ("loss_weight") from PET SUV values

Default weighting (tunable via config passed into prepare_data):
  - outside-body: weight_outside (e.g. 0.05)
  - in-body baseline: weight_low (1.0)
  - SUV >= suv_high_threshold (e.g. 2.5): weight_high (e.g. 3.0)
  - SUV >= suv_very_high_threshold (e.g. 8.0): weight_very_high (e.g. 5.0)
  - optional normalization to make mean in-body weight = 1.0

The output DataLoader yields dicts with keys:
  - "image"       : latent embedding tensor (C,Z,Y,X)
  - "spacing"     : tensor (3,) scaled by 1e2 (keeps original behavior)
  - "loss_weight" : weight tensor (1,Z,Y,X)
  - (optional) "top_region_index" / "bottom_region_index" if present in sidecar JSON

"""

from __future__ import annotations

import json
import os
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import monai
import torch
from monai.data import DataLoader
from monai.transforms import Compose


# ---------------------------
# Path mapping: PET image <-> latent embedding
# ---------------------------


def _to_emb_path(p: str) -> str:
    """Map an image filename to its embedding filename."""
    if p.endswith(".nii.gz"):
        return p.replace(".nii.gz", "_emb.nii.gz")
    if p.endswith(".nii"):
        return p.replace(".nii", "_emb.nii.gz")
    raise ValueError(f"Unexpected extension: {p}")


def _to_pet_path_from_image_rel(data_base_dir: str, img_rel: str) -> str:
    """Map datalist relative path -> absolute PET path under data_base_dir."""
    return os.path.join(data_base_dir, img_rel)


# ---------------------------
# Fallback resize transform (if MONAI lacks ResampleToMatchd)
# ---------------------------


class ResizeToMatchd(monai.transforms.MapTransform):
    """Fallback (no affine): resize `keys` to match `key_dst` spatial size."""

    def __init__(self, keys: List[str], key_dst: str, mode: str = "trilinear") -> None:
        super().__init__(keys)
        self.key_dst = key_dst
        self.mode = mode

    def __call__(self, data: Dict):
        d = dict(data)
        dst = torch.as_tensor(d[self.key_dst])
        if dst.ndim != 4:
            raise ValueError(f"Expected channel-first tensor for '{self.key_dst}', got shape {tuple(dst.shape)}")
        spatial_size = tuple(int(x) for x in dst.shape[-3:])
        for k in self.keys:
            src = torch.as_tensor(d[k])
            if src.ndim != 4:
                raise ValueError(f"Expected channel-first tensor for '{k}', got shape {tuple(src.shape)}")
            d[k] = monai.transforms.Resize(spatial_size=spatial_size, mode=self.mode, align_corners=False)(src)
        return d


# ---------------------------
# Compute SUV-based loss weight map
# ---------------------------


class ComputeSUVLossWeightd(monai.transforms.MapTransform):
    """Create a per-voxel loss weight map from a PET SUV volume.

    Expected input PET tensor after EnsureChannelFirstd: (C,Z,Y,X) with C=1.
    Output weight map: (1,Z,Y,X) stored under `out_key`.
    """

    def __init__(
        self,
        pet_key: str = "pet",
        out_key: str = "loss_weight",
        body_threshold: float = 0.05,
        weight_outside: float = 0.05,
        suv_thresholds: Optional[Sequence[float]] = None,
        suv_threshold_weights: Optional[Sequence[float]] = None,
        suv_high_threshold: float = 2.5,
        weight_low: float = 1.0,
        weight_high: float = 3.0,
        suv_very_high_threshold: float = 8.0,
        weight_very_high: float = 5.0,
        normalize_in_body_mean_to_one: bool = True,
    ) -> None:
        super().__init__([pet_key])
        self.pet_key = pet_key
        self.out_key = out_key
        self.body_threshold = float(body_threshold)
        self.weight_outside = float(weight_outside)
        self.suv_thresholds = list(suv_thresholds) if suv_thresholds is not None else None
        self.suv_threshold_weights = list(suv_threshold_weights) if suv_threshold_weights is not None else None
        self.suv_high_threshold = float(suv_high_threshold)
        self.weight_low = float(weight_low)
        self.weight_high = float(weight_high)
        self.suv_very_high_threshold = float(suv_very_high_threshold)
        self.weight_very_high = float(weight_very_high)
        self.normalize_in_body_mean_to_one = bool(normalize_in_body_mean_to_one)

    def __call__(self, data: Dict):
        d = dict(data)
        pet = torch.as_tensor(d[self.pet_key]).float()
        if pet.ndim != 4:
            raise ValueError(f"Expected channel-first PET tensor for '{self.pet_key}', got {tuple(pet.shape)}")
        # (1,Z,Y,X) -> (Z,Y,X)
        pet_zyx = pet[0]

        # Determine weight tiers for SUV ranges.
        #
        # Two ways to configure:
        #  (A) Multi-tier (recommended):
        #      suv_thresholds: [t1, t2, ...]   (in SUV units)
        #      suv_threshold_weights: [w1, w2, ...]  (same length)
        #      Voxels with SUV >= ti get weight wi (later tiers override earlier).
        #  (B) Backward-compatible 2-tier:
        #      suv_high_threshold / weight_high, suv_very_high_threshold / weight_very_high
        #
        # We enforce monotone non-decreasing weights within body.
        weight_low = float(self.weight_low)

        if (self.suv_thresholds is not None) or (self.suv_threshold_weights is not None):
            thresholds = list(self.suv_thresholds or [])
            weights = list(self.suv_threshold_weights or [])
            if len(thresholds) != len(weights):
                raise ValueError(
                    f"suv_thresholds and suv_threshold_weights must have the same length, "
                    f"got {len(thresholds)} and {len(weights)}"
                )
        else:
            thresholds = [float(self.suv_high_threshold), float(self.suv_very_high_threshold)]
            weights = [float(self.weight_high), float(self.weight_very_high)]

        pairs = sorted([(float(t), float(w)) for t, w in zip(thresholds, weights)], key=lambda x: x[0])
        tier_thresholds: List[float] = []
        tier_weights: List[float] = []
        prev_w = weight_low
        for t, w in pairs:
            if t < 0:
                continue
            w = max(float(w), prev_w)
            tier_thresholds.append(float(t))
            tier_weights.append(float(w))
            prev_w = float(w)


        # Robust body mask: if threshold yields a tiny mask (often due to scaling),
        # progressively lower the threshold. This prevents "all outside body" weights.
        thr = float(self.body_threshold)
        body = pet_zyx > thr
        frac = float(body.float().mean())
        if frac < 0.005 and float(pet_zyx.max()) > 0.0:
            candidates = [thr, thr / 2, thr / 5, thr / 10, thr / 20, thr / 50, thr / 100, 1e-3, 1e-4, 1e-5, 1e-6]
            chosen = None
            for t in candidates:
                t = float(max(t, 0.0))
                b = pet_zyx > t
                f = float(b.float().mean())
                if f >= 0.01 and f <= 0.99:
                    chosen = t
                    body = b
                    frac = f
                    break
            if chosen is None:
                body = pet_zyx > 0
                frac = float(body.float().mean())
                warnings.warn(
                    f"[ComputeSUVLossWeightd] Body mask fraction stayed tiny after threshold search (frac={frac:.4f}). "
                    f"PET may be misaligned or near-zero after resampling. Proceeding with body=(pet>0)."
                )
            else:
                warnings.warn(
                    f"[ComputeSUVLossWeightd] Body mask fraction was tiny at body_threshold={thr}. "
                    f"Using relaxed threshold={chosen} (frac={frac:.3f})."
                )

        w = torch.full_like(pet_zyx, float(self.weight_outside), dtype=torch.float32)
        if bool(body.any()):
            w[body] = weight_low

            # Apply SUV tiers (later tiers override earlier).
            for t, wt in zip(tier_thresholds, tier_weights):
                mask = body & (pet_zyx >= float(t))
                if bool(mask.any()):
                    w[mask] = float(wt)

            if self.normalize_in_body_mean_to_one:
                mean_in_body = w[body].mean()
                w = w / (mean_in_body + 1e-6)

        d[self.out_key] = w.unsqueeze(0)  # (1,Z,Y,X)
        return d


# ---------------------------
# Build file list from datalist
# ---------------------------


def build_train_files_from_datalist(
    json_data_list: str,
    data_base_dir: str,
    embedding_base_dir: str,
    default_spacing: Tuple[float, float, float] = (2.0364, 2.0364, 4.0),
    image_key: str = "image",
) -> List[Dict]:
    """Read a MONAI-style datalist JSON and produce training items.

    Each item contains:
      - image: embedding path under embedding_base_dir
      - pet:   PET SUV path under data_base_dir
      - spacing: either sidecar json path (<emb>.json) or a constant spacing vector
      - optional top_region_index / bottom_region_index: point to sidecar json if present
    """

    with open(json_data_list, "r") as f:
        j = json.load(f)
    rows = j.get("training", [])

    out: List[Dict] = []
    for r in rows:
        img_rel = r.get(image_key)
        if not img_rel:
            continue

        pet_path = _to_pet_path_from_image_rel(data_base_dir, img_rel)
        emb_path = os.path.join(embedding_base_dir, _to_emb_path(img_rel))

        if not os.path.isfile(pet_path):
            continue
        if not os.path.isfile(emb_path):
            continue

        sidecar = emb_path + ".json"
        if os.path.isfile(sidecar):
            spacing_field = sidecar
            top_field = sidecar
            bottom_field = sidecar
        else:
            spacing_field = list(default_spacing)
            top_field = None
            bottom_field = None

        item: Dict = {"image": emb_path, "pet": pet_path, "spacing": spacing_field}
        if top_field is not None and bottom_field is not None:
            item["top_region_index"] = top_field
            item["bottom_region_index"] = bottom_field
        out.append(item)

    return out


# ---------------------------
# Data preparation
# ---------------------------


def prepare_data(
    train_files: list,
    device: torch.device,
    cache_rate: float,
    num_workers: int = 8,
    batch_size: int = 1,
    include_body_region: bool = False,
    # --- weighted loss options ---
    pet_key: str = "pet",
    loss_weight_key: str = "loss_weight",
    compute_loss_weight: bool = True,
    keep_pet: bool = False,
    align_pet: str = "shape",
    body_threshold: float = 0.05,
    weight_outside: float = 0.05,
    suv_thresholds: Optional[Sequence[float]] = None,
    suv_threshold_weights: Optional[Sequence[float]] = None,
    suv_high_threshold: float = 2.5,
    weight_low: float = 1.0,
    weight_high: float = 3.0,
    suv_very_high_threshold: float = 8.0,
    weight_very_high: float = 5.0,
    normalize_in_body_mean_to_one: bool = True,
    # shape constraints
    divisible_pad_k: Optional[int] = 16,
) -> DataLoader:
    """Prepare training data for whole-volume latent diffusion.

    Keeps original behavior for spacing loading/scaling.
    """

    def _load_data_from_file(file_path, key):
        with open(file_path) as f:
            return torch.FloatTensor(json.load(f)[key])

    def _ensure_tensor_or_load(x, key):
        if isinstance(x, str):
            return _load_data_from_file(x, key)
        return torch.as_tensor(x, dtype=torch.float32)

    load_keys = ["image", pet_key]

    tfms: List = [
        monai.transforms.LoadImaged(keys=load_keys),
        monai.transforms.EnsureChannelFirstd(keys=load_keys),
    ]

    # Align PET onto latent grid (so weights align with latent voxels).
    # IMPORTANT: Embedding/latent NIfTI files often have dummy/identity affines.
    # Using affine-based resampling (ResampleToMatchd) can map the PET out of FOV -> mostly zeros.
    # Default is shape-based alignment (resize by spatial size only).
    align_pet = (align_pet or "shape").lower()
    if align_pet in ("shape", "size", "resize", "spatial"):
        tfms.append(ResizeToMatchd(keys=[pet_key], key_dst="image", mode="trilinear"))
    elif align_pet in ("affine", "resample", "match"):
        if hasattr(monai.transforms, "ResampleToMatchd"):
            tfms.append(monai.transforms.ResampleToMatchd(keys=[pet_key], key_dst="image", mode="bilinear"))
        else:
            tfms.append(ResizeToMatchd(keys=[pet_key], key_dst="image", mode="trilinear"))
    else:
        raise ValueError(f"Unknown align_pet='{align_pet}'. Use 'shape' (recommended) or 'affine'.")


    # Optional: pad to make sizes divisible (helps UNets with strided downsampling)
    if divisible_pad_k is not None and hasattr(monai.transforms, "DivisiblePadd"):
        tfms.append(monai.transforms.DivisiblePadd(keys=load_keys, k=int(divisible_pad_k), mode="constant"))

    # spacing as tensor, scaled (keeps your original behavior)
    tfms += [
        monai.transforms.Lambdad(keys="spacing", func=lambda x: _ensure_tensor_or_load(x, "spacing")),
        monai.transforms.Lambdad(keys="spacing", func=lambda x: x * 1e2),
    ]

    if include_body_region:
        tfms += [

            monai.transforms.Lambdad(keys="top_region_index", func=lambda x: _ensure_tensor_or_load(x, "top_region_index")),
            monai.transforms.Lambdad(
                keys="bottom_region_index", func=lambda x: _ensure_tensor_or_load(x, "bottom_region_index")
            ),
        ]

    if compute_loss_weight:
        tfms.append(
            ComputeSUVLossWeightd(
                pet_key=pet_key,
                out_key=loss_weight_key,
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
            )
        )

    if not keep_pet:
        tfms.append(monai.transforms.DeleteItemsd(keys=[pet_key]))

    train_transforms = Compose(tfms)

    train_ds = monai.data.CacheDataset(
        data=train_files, transform=train_transforms, cache_rate=cache_rate, num_workers=num_workers
    )

    return DataLoader(train_ds, num_workers=num_workers, batch_size=batch_size, shuffle=True)
