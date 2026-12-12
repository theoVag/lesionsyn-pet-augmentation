#!/usr/bin/env python3
"""
augment_masks.py

High-variability tumor mask augmentation (NIfTI) with strict body constraint.

Major change vs earlier versions:
- Component-wise augmentation: each tumor region can be dropped, scaled, rotated,
  elastically deformed, mirrored, and relocated independently.
- More additions: paste lesions from other masks (donors) and/or duplicate lesions from the same mask.
- Always keep tumors inside a "safe body region" derived from CT or PET.

JSON behavior:
- --splits training,validation restricts BOTH:
    (1) which splits are augmented
    (2) which splits contribute donor labels for mixing
  Other splits remain unchanged in output JSON.

Dependencies:
  pip install nibabel scipy
"""

import os
import json
import argparse
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import nibabel as nib
from scipy import ndimage
from tqdm import tqdm

# ----------------------------- Utilities -----------------------------

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def load_nifti(path: str) -> Tuple[np.ndarray, np.ndarray, nib.Nifti1Header]:
    img = nib.load(path)
    data = img.get_fdata(dtype=np.float32)
    return data, img.affine, img.header

def save_mask_nifti(mask_u8: np.ndarray, affine: np.ndarray, header: nib.Nifti1Header, out_path: str) -> None:
    new_hdr = header.copy()
    new_hdr.set_data_dtype(np.uint8)
    img = nib.Nifti1Image(mask_u8.astype(np.uint8), affine, header=new_hdr)
    nib.save(img, out_path)

def spherical_structure(radius: int) -> np.ndarray:
    r = int(max(1, radius))
    grid = np.ogrid[-r:r+1, -r:r+1, -r:r+1]
    dist2 = grid[0]**2 + grid[1]**2 + grid[2]**2
    return dist2 <= (r*r)

def largest_cc(binary: np.ndarray) -> np.ndarray:
    lab, n = ndimage.label(binary)
    if n == 0:
        return binary.astype(bool)
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    k = int(np.argmax(counts))
    return (lab == k)

def compute_body_mask_from_ct(ct: np.ndarray) -> np.ndarray:
    """
    Heuristic body mask from CT (HU).
    """
    ct = np.nan_to_num(ct, nan=-1024.0)
    body = ct > -450.0  # CT body threshold in Hounsfield units.

    body = ndimage.binary_closing(body, structure=spherical_structure(2), iterations=1)

    filled = np.zeros_like(body, dtype=bool)
    for z in range(body.shape[2]):
        filled[:, :, z] = ndimage.binary_fill_holes(body[:, :, z])
    body = filled

    body = largest_cc(body)
    return body.astype(bool)

def compute_body_mask_from_pet(pet: np.ndarray) -> np.ndarray:
    """
    Fallback body mask from PET.
    """
    pet = np.nan_to_num(pet, nan=0.0)
    body = pet > 0.02  # PET body threshold in SUV.
    body = ndimage.binary_closing(body, structure=spherical_structure(2), iterations=2)
    body = largest_cc(body)
    return body.astype(bool)

def safe_body_region(body: np.ndarray, margin_vox: int) -> np.ndarray:
    """
    Stricter body region excluding voxels near boundary.
    """
    if margin_vox <= 0:
        return body
    dt = ndimage.distance_transform_edt(body)
    return body & (dt >= float(margin_vox))



# ----------------------------- Fast patch helpers -----------------------------

def bbox_slices(mask: np.ndarray, pad: int = 0) -> Optional[Tuple[slice, slice, slice]]:
    """
    Return tight bounding-box slices around nonzero mask, optionally padded.
    Returns None if mask is empty.
    """
    if mask is None:
        return None
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    if pad > 0:
        mins = np.maximum(0, mins - pad)
        maxs = np.minimum(np.array(mask.shape), maxs + pad)
    return (slice(int(mins[0]), int(maxs[0])),
            slice(int(mins[1]), int(maxs[1])),
            slice(int(mins[2]), int(maxs[2])))

def tight_crop(mask: np.ndarray, pad: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Crop mask to its bounding box (with optional padding). Returns (cropped, offset_xyz).
    If mask is empty, returns (mask.copy(), [0,0,0]).
    """
    sl = bbox_slices(mask, pad=pad)
    if sl is None:
        return mask.copy(), np.array([0, 0, 0], dtype=np.int64)
    cropped = mask[sl].copy()
    offset = np.array([sl[0].start, sl[1].start, sl[2].start], dtype=np.int64)
    return cropped, offset

def centroid_and_radius(patch: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Centroid and approx radius (max distance from centroid) in voxel units for a patch mask.
    """
    if patch is None or patch.sum() == 0:
        return np.array([0.0, 0.0, 0.0], dtype=np.float64), 0.0
    c = np.array(ndimage.center_of_mass(patch.astype(np.float32)), dtype=np.float64)
    coords = np.argwhere(patch)
    if coords.shape[0] == 0:
        return c, 0.0
    r = np.sqrt(((coords - c) ** 2).sum(axis=1)).max()
    return c, float(r) + 1.0

def sample_center_with_dt(dt: np.ndarray,
                          radius: float,
                          rng: np.random.Generator,
                          max_tries: int = 4000) -> Optional[np.ndarray]:
    """
    Sample a random voxel where dt > radius without constructing the full candidate list.
    """
    shp = dt.shape
    r = float(radius)
    for _ in range(max_tries):
        x = int(rng.integers(0, shp[0]))
        y = int(rng.integers(0, shp[1]))
        z = int(rng.integers(0, shp[2]))
        if float(dt[x, y, z]) > r:
            return np.array([x, y, z], dtype=np.float64)
    return None

def try_paste_patch(out: np.ndarray,
                    patch: np.ndarray,
                    centroid_patch: np.ndarray,
                    target_center: np.ndarray,
                    body_safe: np.ndarray) -> bool:
    """
    Paste a (small) patch mask into full-volume out such that centroid_patch aligns to target_center.
    Returns True if pasted fully inside body_safe.
    """
    if patch is None or patch.sum() == 0:
        return False

    # origin is where patch[0,0,0] lands in output
    origin = np.rint(target_center - centroid_patch).astype(np.int64)
    shp = out.shape
    pshp = patch.shape

    out_slices = []
    patch_slices = []
    for d in range(3):
        start = int(origin[d])
        end = start + int(pshp[d])
        out_start = max(0, start)
        out_end = min(int(shp[d]), end)
        if out_end <= out_start:
            return False
        patch_start = out_start - start
        patch_end = patch_start + (out_end - out_start)
        out_slices.append(slice(out_start, out_end))
        patch_slices.append(slice(patch_start, patch_end))

    patch_sub = patch[tuple(patch_slices)]
    if patch_sub.sum() == 0:
        return False

    body_sub = body_safe[tuple(out_slices)]
    if np.any(patch_sub & (~body_sub)):
        return False

    out[tuple(out_slices)] |= patch_sub
    return True

def extract_component_patches(mask: np.ndarray) -> List[Dict[str, Any]]:
    """
    Extract 26-connected components as small patches with metadata.
    Returns list of dicts: {patch, size, centroid_patch, radius}
    """
    struct = np.ones((3, 3, 3), dtype=bool)
    lab, n = ndimage.label(mask.astype(bool), structure=struct)
    if n == 0:
        return []
    objs = ndimage.find_objects(lab)
    out = []
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        patch = (lab[sl] == i)
        size = int(patch.sum())
        if size <= 0:
            continue
        c, r = centroid_and_radius(patch)
        out.append({
            "patch": patch,
            "size": size,
            "centroid_patch": c,
            "radius": r,
        })
    return out

def choose_component_weighted_by_size(comps: List[Dict[str, Any]], rng: np.random.Generator) -> Optional[Dict[str, Any]]:
    if not comps:
        return None
    sizes = np.array([max(1, int(c.get("size", 1))) for c in comps], dtype=np.float64)
    s = float(sizes.sum())
    if not np.isfinite(s) or s <= 0:
        p = None
    else:
        p = sizes / s
    idx = int(rng.choice(len(comps), p=p))
    return comps[idx]

# ----------------------------- Transforms -----------------------------

def rotation_matrix_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    Rx = np.array([[1, 0, 0],
                   [0, cx, -sx],
                   [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy],
                   [0, 1, 0],
                   [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0],
                   [sz, cz, 0],
                   [0, 0, 1]], dtype=np.float64)
    return (Rz @ Ry @ Rx)

def apply_affine_mask(mask: np.ndarray,
                      angles_deg: Tuple[float, float, float],
                      scales: Tuple[float, float, float],
                      translation: Tuple[float, float, float],
                      center: Optional[Tuple[float, float, float]] = None) -> np.ndarray:
    """
    Apply affine in voxel space using nearest-neighbor resampling.
    mask is full-volume boolean array.
    """
    mask_f = mask.astype(np.float32)
    shape = mask.shape

    if center is None:
        if mask_f.sum() > 0:
            c = ndimage.center_of_mass(mask_f)
            center = (float(c[0]), float(c[1]), float(c[2]))
        else:
            center = ((shape[0]-1)/2.0, (shape[1]-1)/2.0, (shape[2]-1)/2.0)

    rx, ry, rz = np.deg2rad(angles_deg[0]), np.deg2rad(angles_deg[1]), np.deg2rad(angles_deg[2])
    R = rotation_matrix_xyz(rx, ry, rz)
    S = np.diag(scales).astype(np.float64)
    A = (R @ S)

    M = np.linalg.inv(A)

    c = np.array(center, dtype=np.float64)
    t = np.array(translation, dtype=np.float64)

    offset = (c - M @ (c + t))

    out = ndimage.affine_transform(
        mask_f,
        matrix=M,
        offset=offset,
        output_shape=shape,
        order=0,
        mode="constant",
        cval=0.0,
        prefilter=False
    )
    return (out > 0.5)

def elastic_deform_mask(mask: np.ndarray,
                        alpha: float,
                        sigma: float,
                        rng: np.random.Generator) -> np.ndarray:
    """
    Elastic deformation (3D) with nearest-neighbor sampling.

    IMPORTANT PERFORMANCE FIX:
    - Works on the provided array directly (so pass cropped patches whenever possible).
    - For very large arrays, builds the displacement on a lower-resolution grid and upsamples.
    - Avoids allocating full x/y/z meshgrids; uses np.indices instead.
    """
    mask_f = mask.astype(np.float32, copy=False)
    shape = mask_f.shape

    if mask_f.sum() == 0:
        return (mask_f > 0.5)

    # Guard against pathological volumes (prevents "freezing" due to huge 3D filtering / grids)
    nvox = int(np.prod(shape))
    max_dim = int(max(shape))
    if nvox > 30_000_000:
        # Too big to elastically warp safely in memory/time; skip.
        return (mask_f > 0.5)

    alpha = float(alpha)
    sigma = float(sigma)

    # Build displacement on a coarse grid if the patch is large.
    # This keeps gaussian filtering cheap while retaining smooth warps.
    max_grid = 160  # target max dimension for displacement grid
    factor = max(1, int(np.ceil(max_dim / max_grid)))

    if factor > 1:
        small_shape = tuple(int(np.ceil(s / factor)) for s in shape)
        sig_small = max(0.5, sigma / factor)

        dx = rng.uniform(-1, 1, size=small_shape).astype(np.float32)
        dy = rng.uniform(-1, 1, size=small_shape).astype(np.float32)
        dz = rng.uniform(-1, 1, size=small_shape).astype(np.float32)

        # truncate=3 speeds up vs default 4 with negligible visual change for masks
        ndimage.gaussian_filter(dx, sigma=sig_small, mode="reflect", output=dx, truncate=3.0)
        ndimage.gaussian_filter(dy, sigma=sig_small, mode="reflect", output=dy, truncate=3.0)
        ndimage.gaussian_filter(dz, sigma=sig_small, mode="reflect", output=dz, truncate=3.0)

        dx *= alpha
        dy *= alpha
        dz *= alpha

        zoom = tuple(float(s) / float(ss) for s, ss in zip(shape, small_shape))
        dx = ndimage.zoom(dx, zoom=zoom, order=1, mode="reflect")
        dy = ndimage.zoom(dy, zoom=zoom, order=1, mode="reflect")
        dz = ndimage.zoom(dz, zoom=zoom, order=1, mode="reflect")

        # Clip in case zoom overshot by 1 due to ceil
        dx = dx[:shape[0], :shape[1], :shape[2]]
        dy = dy[:shape[0], :shape[1], :shape[2]]
        dz = dz[:shape[0], :shape[1], :shape[2]]
    else:
        dx = rng.uniform(-1, 1, size=shape).astype(np.float32)
        dy = rng.uniform(-1, 1, size=shape).astype(np.float32)
        dz = rng.uniform(-1, 1, size=shape).astype(np.float32)

        ndimage.gaussian_filter(dx, sigma=sigma, mode="reflect", output=dx, truncate=3.0)
        ndimage.gaussian_filter(dy, sigma=sigma, mode="reflect", output=dy, truncate=3.0)
        ndimage.gaussian_filter(dz, sigma=sigma, mode="reflect", output=dz, truncate=3.0)

        dx *= alpha
        dy *= alpha
        dz *= alpha

    coords = np.indices(shape, dtype=np.float32)
    coords[0] += dx
    coords[1] += dy
    coords[2] += dz

    warped = ndimage.map_coordinates(mask_f, coords, order=0, mode="constant", cval=0.0)
    return (warped > 0.5)

def random_morphology(mask: np.ndarray, rng: np.random.Generator, max_iter: int = 2) -> np.ndarray:
    """
    Random small morphology, applied on a tight crop for speed.
    """
    if mask.sum() == 0:
        return mask.astype(bool)

    it = int(rng.integers(1, max_iter + 1))
    op = rng.choice(["dilate", "erode", "close", "open"])
    st = spherical_structure(1)

    # work on a tight bbox to avoid scanning the whole 3D volume
    crop, off = tight_crop(mask.astype(bool), pad=2)

    if op == "dilate":
        crop2 = ndimage.binary_dilation(crop, structure=st, iterations=it)
    elif op == "erode":
        crop2 = ndimage.binary_erosion(crop, structure=st, iterations=it)
    elif op == "close":
        crop2 = ndimage.binary_closing(crop, structure=st, iterations=it)
    else:
        crop2 = ndimage.binary_opening(crop, structure=st, iterations=it)

    out = mask.astype(bool).copy()
    # clear bbox region then paste
    sl = (slice(int(off[0]), int(off[0] + crop.shape[0])),
          slice(int(off[1]), int(off[1] + crop.shape[1])),
          slice(int(off[2]), int(off[2] + crop.shape[2])))
    out[sl] = crop2
    return out

def get_components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    struct = np.ones((3, 3, 3), dtype=bool)  # 26-connectivity
    lab, n = ndimage.label(mask.astype(bool), structure=struct)
    return lab, n

def component_mask(lab: np.ndarray, idx: int) -> np.ndarray:
    return (lab == idx)

def component_centroid_and_radius(comp: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Returns centroid and approximate radius (max distance from centroid) in voxels.
    """
    coords = np.argwhere(comp)
    if coords.shape[0] == 0:
        return np.array([0.0, 0.0, 0.0], dtype=np.float64), 0.0
    c = np.array(ndimage.center_of_mass(comp.astype(np.float32)), dtype=np.float64)
    radius = np.sqrt(((coords - c) ** 2).sum(axis=1)).max()
    return c, float(radius) + 1.0

def paste_component_into_body(comp: np.ndarray,
                             body_safe: np.ndarray,
                             rng: np.random.Generator,
                             dt: Optional[np.ndarray] = None,
                             max_attempts: int = 60) -> Optional[np.ndarray]:
    """
    Place a full-volume component comp into a random safe location inside body_safe by shifting it.
    Uses distance transform dt (precomputed) for speed if provided.
    """
    if comp.sum() == 0:
        return None

    c, radius = component_centroid_and_radius(comp)
    if radius <= 0.0:
        return None

    if dt is None:
        dt = ndimage.distance_transform_edt(body_safe)

    candidates = np.argwhere(dt > radius)
    if candidates.shape[0] == 0:
        return None

    for _ in range(max_attempts):
        tgt = candidates[int(rng.integers(0, candidates.shape[0]))].astype(np.float64)
        shift = tgt - c
        shifted = ndimage.shift(comp.astype(np.float32), shift=shift, order=0, mode="constant", cval=0.0, prefilter=False) > 0.5
        if shifted.sum() == 0:
            continue
        if np.any(shifted & (~body_safe)):
            continue
        return shifted

    return None

def sample_donor_components(donor_mask: np.ndarray,
                            rng: np.random.Generator,
                            k_min: int = 1,
                            k_max: int = 2) -> List[np.ndarray]:
    lab, n = get_components(donor_mask)
    if n == 0:
        return []

    comp_ids = np.arange(1, n + 1, dtype=int)
    sizes = np.array([(lab == i).sum() for i in comp_ids], dtype=np.float64)

    k = int(rng.integers(k_min, min(k_max, n) + 1))

    s = sizes.sum()
    if np.isfinite(s) and s > 0:
        probs = sizes / s
    else:
        probs = np.ones_like(sizes) / sizes.size

    probs = probs / probs.sum()
    chosen = rng.choice(comp_ids, size=k, replace=False, p=probs)
    return [component_mask(lab, int(i)) for i in chosen]


# ----------------------------- Augmentation config -----------------------------

@dataclass
class AugConfig:
    # Body constraint
    body_margin_vox: int = 2
    max_attempts: int = 40

    # Per-component transform ranges
    rot_deg: float = 25.0
    shift_vox: float = 30.0
    scale_min: float = 0.65
    scale_max: float = 1.60
    anisotropic_scale_prob: float = 0.70

    # Per-component placement
    relocate_prob: float = 0.85

    # Mirroring (flip across chosen axis) per component
    mirror_prob: float = 0.30

    # Elastic deformation
    elastic_prob: float = 0.45
    elastic_alpha: float = 3.0
    elastic_sigma: float = 7.0

    # Morphology (post)
    morph_prob: float = 0.40
    morph_max_iter: int = 3

    # Drop components (occlusion)
    drop_prob: float = 0.45
    drop_k_min: int = 1
    drop_k_max: int = 3
    drop_prefer_small: float = 0.85  # 0 uniform, 1 very small-biased

    # Add components from donors
    add_donor_prob: float = 0.70
    add_donor_k_min: int = 1
    add_donor_k_max: int = 4

    # Duplicate components from same mask (self additions)
    dup_prob: float = 0.40
    dup_k_min: int = 1
    dup_k_max: int = 2

    # Volume sanity (very loose, since we now allow big changes)
    vol_min_ratio: float = 0.20
    vol_max_ratio: float = 4.00


def _rand_scale(rng: np.random.Generator, cfg: AugConfig) -> Tuple[float, float, float]:
    """
    Sample scale factors in [scale_min, scale_max].
    If anisotropic_scale_prob triggers, sample xyz independently, else isotropic.
    """
    smin, smax = float(cfg.scale_min), float(cfg.scale_max)
    if rng.random() < cfg.anisotropic_scale_prob:
        sx, sy, sz = rng.uniform(smin, smax, size=3).tolist()
        return float(sx), float(sy), float(sz)
    else:
        s = float(rng.uniform(smin, smax))
        return s, s, s

def _rand_angles(rng: np.random.Generator, cfg: AugConfig) -> Tuple[float, float, float]:
    a = rng.uniform(-cfg.rot_deg, cfg.rot_deg, size=3).tolist()
    return float(a[0]), float(a[1]), float(a[2])

def _rand_shift(rng: np.random.Generator, cfg: AugConfig) -> Tuple[float, float, float]:
    t = rng.uniform(-cfg.shift_vox, cfg.shift_vox, size=3).tolist()
    return float(t[0]), float(t[1]), float(t[2])

def _drop_some_components(mask: np.ndarray, rng: np.random.Generator, cfg: AugConfig) -> np.ndarray:
    lab, n = get_components(mask)
    if n <= 1:
        return mask.astype(bool)

    comp_ids = np.arange(1, n + 1, dtype=int)
    sizes = np.array([(lab == i).sum() for i in comp_ids], dtype=np.float64)

    kmax = min(int(cfg.drop_k_max), n - 1)
    if kmax <= 0:
        return mask.astype(bool)
    kmin = max(1, min(int(cfg.drop_k_min), kmax))
    k = int(rng.integers(kmin, kmax + 1))

    prefer_small = float(np.clip(cfg.drop_prefer_small, 0.0, 1.0))
    if prefer_small <= 0.0:
        probs = np.ones_like(sizes, dtype=np.float64)
    else:
        p = 1.5 * prefer_small
        w = 1.0 / (np.power(sizes, p) + 1e-12)
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        w[w < 0] = 0.0
        probs = w

    s = probs.sum()
    if (not np.isfinite(s)) or s <= 0.0:
        probs = np.ones_like(probs, dtype=np.float64)
        s = probs.sum()

    probs = probs / s
    probs = probs / probs.sum()

    drop_ids = rng.choice(comp_ids, size=k, replace=False, p=probs)

    out = mask.astype(bool).copy()
    for did in drop_ids:
        out &= ~(lab == did)

    if out.sum() == 0:
        keep_id = int(comp_ids[np.argmax(sizes)])
        out = (lab == keep_id)

    return out.astype(bool)


# ----------------------------- Core generation (component-wise) -----------------------------

def generate_one_mask_componentwise(base_mask: np.ndarray,
                                    body_mask: np.ndarray,
                                    rng: np.random.Generator,
                                    cfg: AugConfig,
                                    donors: List[str],
                                    data_root: str,
                                    flip_axis: int) -> np.ndarray:
    """
    High-variability generation (FAST PATCH-BASED VERSION):
    - Operates on small component patches instead of full-volume arrays.
    - Avoids full-volume gaussian filters / affine transforms per component.
    - Avoids building huge candidate arrays for placement (dt > radius).

    This prevents apparent "freezing" at scipy.ndimage.gaussian_filter for large 3D volumes.
    """
    base_mask = (base_mask > 0)
    body_mask = body_mask.astype(bool)
    body_safe = safe_body_region(body_mask, cfg.body_margin_vox)
    dt = ndimage.distance_transform_edt(body_safe)

    if base_mask.sum() == 0:
        return (base_mask & body_safe)

    base_vol = float(base_mask.sum())
    vol_shape = base_mask.shape

    # Pre-extract base components as patches with global centroids
    struct = np.ones((3, 3, 3), dtype=bool)  # 26-connectivity
    lab, n = ndimage.label(base_mask.astype(bool), structure=struct)
    if n == 0:
        return (base_mask & body_safe)

    objs = ndimage.find_objects(lab)
    base_comps: List[Dict[str, Any]] = []
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        patch = (lab[sl] == i)
        size = int(patch.sum())
        if size <= 0:
            continue
        c_patch, r = centroid_and_radius(patch)
        offset = np.array([sl[0].start, sl[1].start, sl[2].start], dtype=np.float64)
        c_full = c_patch + offset
        base_comps.append({
            "patch": patch,
            "size": size,
            "centroid_patch": c_patch,
            "radius": r,
            "centroid_full": c_full,
        })

    if not base_comps:
        return (base_mask & body_safe)

    def _drop_components_list(comps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if len(comps) <= 1:
            return comps

        sizes = np.array([float(max(1, int(c["size"]))) for c in comps], dtype=np.float64)

        kmax = min(int(cfg.drop_k_max), len(comps) - 1)
        if kmax <= 0:
            return comps
        kmin = max(1, min(int(cfg.drop_k_min), kmax))
        k = int(rng.integers(kmin, kmax + 1))

        prefer_small = float(np.clip(cfg.drop_prefer_small, 0.0, 1.0))
        if prefer_small <= 0.0:
            probs = np.ones_like(sizes, dtype=np.float64)
        else:
            p = 1.5 * prefer_small
            w = 1.0 / (np.power(sizes, p) + 1e-12)
            w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
            w[w < 0] = 0.0
            probs = w

        s = float(probs.sum())
        if (not np.isfinite(s)) or s <= 0.0:
            probs = np.ones_like(probs, dtype=np.float64)

        probs = probs / probs.sum()
        drop_idx = set(rng.choice(len(comps), size=k, replace=False, p=probs).tolist())
        kept = [c for j, c in enumerate(comps) if j not in drop_idx]

        if not kept:
            kept = [comps[int(np.argmax(sizes))]]
        return kept

    # Try multiple attempts to get a valid mask
    for _ in range(int(cfg.max_attempts)):
        out = np.zeros_like(base_mask, dtype=bool)

        # 1) start from base comps + optional dropout
        work_comps = base_comps
        if rng.random() < cfg.drop_prob and len(work_comps) >= 2:
            work_comps = _drop_components_list(work_comps)

        placed_base = 0

        # 2) transform & place each component independently
        for comp in work_comps:
            patch = comp["patch"]
            centroid_patch = np.array(comp["centroid_patch"], dtype=np.float64)
            radius = float(comp["radius"])
            centroid_full = np.array(comp["centroid_full"], dtype=np.float64)

            if patch.sum() == 0:
                continue

            # mirror
            if rng.random() < cfg.mirror_prob:
                patch = np.flip(patch, axis=flip_axis)
                centroid_full[flip_axis] = float(vol_shape[flip_axis] - 1) - float(centroid_full[flip_axis])
                centroid_patch, radius = centroid_and_radius(patch)

            # affine around component COM in patch space
            angles = _rand_angles(rng, cfg)
            scales = _rand_scale(rng, cfg)
            shift = _rand_shift(rng, cfg)
            max_scale = float(max(scales))

            pad = int(np.ceil(radius * max_scale + float(np.max(np.abs(shift))) + 3.0))
            if pad > 0:
                patch = np.pad(patch, ((pad, pad), (pad, pad), (pad, pad)), mode="constant", constant_values=False)
                centroid_patch = centroid_patch + pad

            patch = apply_affine_mask(patch, angles, scales, shift, center=tuple(centroid_patch))
            centroid_full = centroid_full + np.array(shift, dtype=np.float64)

            patch, _ = tight_crop(patch, pad=1)
            centroid_patch, radius = centroid_and_radius(patch)

            # elastic
            if rng.random() < cfg.elastic_prob and patch.sum() > 0:
                patch2 = elastic_deform_mask(patch, alpha=cfg.elastic_alpha, sigma=cfg.elastic_sigma, rng=rng)
                if patch2.sum() > 0:
                    patch = patch2
                    patch, _ = tight_crop(patch, pad=1)
                    centroid_patch, radius = centroid_and_radius(patch)

            if patch.sum() == 0:
                continue

            # relocate
            if rng.random() < cfg.relocate_prob:
                ok = False
                for _a in range(80):
                    tgt = sample_center_with_dt(dt, radius, rng)
                    if tgt is None:
                        break
                    if try_paste_patch(out, patch, centroid_patch, tgt, body_safe):
                        ok = True
                        break
                if not ok:
                    # Retain the component centroid unless a valid shift is selected.
                    ok = try_paste_patch(out, patch, centroid_patch, centroid_full, body_safe)
                if not ok:
                    continue
            else:
                ok = try_paste_patch(out, patch, centroid_patch, centroid_full, body_safe)
                if not ok:
                    for _a in range(80):
                        tgt = sample_center_with_dt(dt, radius, rng)
                        if tgt is None:
                            break
                        if try_paste_patch(out, patch, centroid_patch, tgt, body_safe):
                            ok = True
                            break
                if not ok:
                    continue

            placed_base += 1

        if placed_base == 0:
            continue

        # 3) Add donor lesions (always randomly placed)
        if donors and rng.random() < cfg.add_donor_prob:
            k = int(rng.integers(cfg.add_donor_k_min, cfg.add_donor_k_max + 1))
            for _add in range(k):
                donor_rel = str(rng.choice(donors))
                donor_path = os.path.join(data_root, donor_rel)
                try:
                    dmask, _, _ = load_nifti(donor_path)
                    dmask = (dmask > 0)
                except Exception:
                    continue

                donor_comps = extract_component_patches(dmask)
                dc = choose_component_weighted_by_size(donor_comps, rng)
                if dc is None:
                    continue

                patch = dc["patch"]
                centroid_patch = np.array(dc["centroid_patch"], dtype=np.float64)
                radius = float(dc["radius"])

                if rng.random() < cfg.mirror_prob:
                    patch = np.flip(patch, axis=flip_axis)
                    centroid_patch, radius = centroid_and_radius(patch)

                angles = _rand_angles(rng, cfg)
                scales = _rand_scale(rng, cfg)
                shift = _rand_shift(rng, cfg)
                max_scale = float(max(scales))

                pad = int(np.ceil(radius * max_scale + float(np.max(np.abs(shift))) + 3.0))
                if pad > 0:
                    patch = np.pad(patch, ((pad, pad), (pad, pad), (pad, pad)), mode="constant", constant_values=False)
                    centroid_patch = centroid_patch + pad

                patch = apply_affine_mask(patch, angles, scales, shift, center=tuple(centroid_patch))
                patch, _ = tight_crop(patch, pad=1)
                centroid_patch, radius = centroid_and_radius(patch)

                if rng.random() < cfg.elastic_prob and patch.sum() > 0:
                    patch2 = elastic_deform_mask(patch, alpha=cfg.elastic_alpha, sigma=cfg.elastic_sigma, rng=rng)
                    if patch2.sum() > 0:
                        patch = patch2
                        patch, _ = tight_crop(patch, pad=1)
                        centroid_patch, radius = centroid_and_radius(patch)

                if patch.sum() == 0:
                    continue

                for _a in range(90):
                    tgt = sample_center_with_dt(dt, radius, rng)
                    if tgt is None:
                        break
                    if try_paste_patch(out, patch, centroid_patch, tgt, body_safe):
                        break

        # 4) Duplicate lesions from the same mask (self-additions)
        if rng.random() < cfg.dup_prob:
            comps_out = extract_component_patches(out)
            if comps_out:
                kdup = int(rng.integers(cfg.dup_k_min, cfg.dup_k_max + 1))
                for _d in range(kdup):
                    pick = choose_component_weighted_by_size(comps_out, rng)
                    if pick is None:
                        continue

                    patch = pick["patch"]
                    centroid_patch = np.array(pick["centroid_patch"], dtype=np.float64)
                    radius = float(pick["radius"])

                    if patch.sum() == 0:
                        continue

                    if rng.random() < cfg.mirror_prob:
                        patch = np.flip(patch, axis=flip_axis)
                        centroid_patch, radius = centroid_and_radius(patch)

                    angles = _rand_angles(rng, cfg)
                    scales = _rand_scale(rng, cfg)
                    shift = _rand_shift(rng, cfg)
                    max_scale = float(max(scales))

                    pad = int(np.ceil(radius * max_scale + float(np.max(np.abs(shift))) + 3.0))
                    if pad > 0:
                        patch = np.pad(patch, ((pad, pad), (pad, pad), (pad, pad)), mode="constant", constant_values=False)
                        centroid_patch = centroid_patch + pad

                    patch = apply_affine_mask(patch, angles, scales, shift, center=tuple(centroid_patch))
                    patch, _ = tight_crop(patch, pad=1)
                    centroid_patch, radius = centroid_and_radius(patch)

                    if rng.random() < cfg.elastic_prob and patch.sum() > 0:
                        patch2 = elastic_deform_mask(patch, alpha=cfg.elastic_alpha, sigma=cfg.elastic_sigma, rng=rng)
                        if patch2.sum() > 0:
                            patch = patch2
                            patch, _ = tight_crop(patch, pad=1)
                            centroid_patch, radius = centroid_and_radius(patch)

                    if patch.sum() == 0:
                        continue

                    for _a in range(90):
                        tgt = sample_center_with_dt(dt, radius, rng)
                        if tgt is None:
                            break
                        if try_paste_patch(out, patch, centroid_patch, tgt, body_safe):
                            break

        # 5) Morphology (then clip to safe body)
        if rng.random() < cfg.morph_prob:
            out2 = random_morphology(out, rng, max_iter=cfg.morph_max_iter)
            if out2.sum() > 0:
                out = out2

        out = out & body_safe

        vol = float(out.sum())
        if vol <= 0:
            continue

        if not (cfg.vol_min_ratio * base_vol <= vol <= cfg.vol_max_ratio * base_vol):
            continue

        return out.astype(bool)

    # fallback
    return (base_mask & body_safe)

def iter_records(dataset: Dict[str, Any]) -> List[Tuple[str, int, Dict[str, Any]]]:
    out = []
    for split, items in dataset.items():
        if not isinstance(items, list):
            continue
        for i, rec in enumerate(items):
            if isinstance(rec, dict):
                out.append((split, i, rec))
    return out

def make_out_name(label_rel: str, aug_idx: int) -> str:
    base = os.path.basename(label_rel)
    if base.endswith(".nii.gz"):
        stem = base[:-7]
        ext = ".nii.gz"
    elif base.endswith(".nii"):
        stem = base[:-4]
        ext = ".nii"
    else:
        stem, ext = os.path.splitext(base)
    return f"{stem}_aug{aug_idx:04d}{ext}"


# ----------------------------- Profiles -----------------------------

def apply_profile(cfg: AugConfig, profile: str) -> AugConfig:
    """
    Presets for variability.
    """
    p = profile.lower().strip()
    if p == "mild":
        cfg.rot_deg = 15.0
        cfg.shift_vox = 18.0
        cfg.scale_min = 0.80
        cfg.scale_max = 1.30
        cfg.relocate_prob = 0.60
        cfg.mirror_prob = 0.18
        cfg.elastic_prob = 0.25
        cfg.elastic_alpha = 2.0
        cfg.elastic_sigma = 6.0
        cfg.drop_prob = 0.30
        cfg.drop_k_max = 2
        cfg.add_donor_prob = 0.45
        cfg.add_donor_k_max = 2
        cfg.dup_prob = 0.25
        cfg.dup_k_max = 1
        cfg.vol_min_ratio = 0.35
        cfg.vol_max_ratio = 2.8
        cfg.morph_prob = 0.30
        cfg.morph_max_iter = 2
        return cfg

    # strong (default)
    cfg.rot_deg = 28.0
    cfg.shift_vox = 32.0
    cfg.scale_min = 0.60
    cfg.scale_max = 1.80
    cfg.relocate_prob = 0.85
    cfg.mirror_prob = 0.32
    cfg.elastic_prob = 0.45
    cfg.elastic_alpha = 3.2
    cfg.elastic_sigma = 7.0
    cfg.drop_prob = 0.50
    cfg.drop_k_max = 3
    cfg.add_donor_prob = 0.75
    cfg.add_donor_k_max = 4
    cfg.dup_prob = 0.40
    cfg.dup_k_max = 2
    cfg.vol_min_ratio = 0.20
    cfg.vol_max_ratio = 4.0
    cfg.morph_prob = 0.40
    cfg.morph_max_iter = 3
    return cfg


# ----------------------------- Main -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json_in", required=True, help="Input dataset json")
    ap.add_argument("--data_root", required=True, help="Root folder containing SUV/, CTres/, SEG/ etc.")
    ap.add_argument("--out_mask_dir", required=True, help="Output folder (relative to data_root) for augmented masks")
    ap.add_argument("--json_out", required=True, help="Output json path")

    ap.add_argument("--mode", choices=["safe", "advanced"], default="advanced")
    ap.add_argument("--profile", choices=["mild", "strong"], default="strong")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--flip_axis", type=int, default=1,
                    help="Axis to mirror (flip) in NIfTI array space. Test to match your 'vertical body axis'.")
    ap.add_argument("--body_margin_vox", type=int, default=2,
                    help="Safety margin from body boundary (voxels).")
    ap.add_argument("--num_aug_per_record", type=int, default=1,
                    help="How many augmented masks per record (default 1)")

    # Choose splits
    ap.add_argument("--splits", type=str, default="training,validation",
                    help="Comma-separated splits to augment and to use as donor pool.")

    # High-level variability knobs (override profile if provided)
    ap.add_argument("--drop_prob", type=float, default=None, help="Override: probability of dropping some tumors (0..1)")
    ap.add_argument("--add_donor_prob", type=float, default=None, help="Override: probability to add donor tumors (0..1)")
    ap.add_argument("--add_donor_k_max", type=int, default=None, help="Override: max number of donor tumors to add")
    ap.add_argument("--dup_prob", type=float, default=None, help="Override: probability to duplicate tumors from same mask (0..1)")
    ap.add_argument("--dup_k_max", type=int, default=None, help="Override: max number of duplicates to add")
    ap.add_argument("--scale_min", type=float, default=None, help="Override: minimum scale factor")
    ap.add_argument("--scale_max", type=float, default=None, help="Override: maximum scale factor")
    ap.add_argument("--shift_vox", type=float, default=None, help="Override: max random shift (vox)")
    ap.add_argument("--rot_deg", type=float, default=None, help="Override: max rotation (deg)")
    ap.add_argument("--mirror_prob", type=float, default=None, help="Override: probability to mirror each component (0..1)")

    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    selected_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    selected_splits_set = set(selected_splits)

    cfg = AugConfig(body_margin_vox=args.body_margin_vox)
    cfg = apply_profile(cfg, args.profile)

    # Apply overrides
    if args.drop_prob is not None:
        cfg.drop_prob = float(args.drop_prob)
    if args.add_donor_prob is not None:
        cfg.add_donor_prob = float(args.add_donor_prob)
    if args.add_donor_k_max is not None:
        cfg.add_donor_k_max = int(args.add_donor_k_max)
    if args.dup_prob is not None:
        cfg.dup_prob = float(args.dup_prob)
    if args.dup_k_max is not None:
        cfg.dup_k_max = int(args.dup_k_max)
    if args.scale_min is not None:
        cfg.scale_min = float(args.scale_min)
    if args.scale_max is not None:
        cfg.scale_max = float(args.scale_max)
    if args.shift_vox is not None:
        cfg.shift_vox = float(args.shift_vox)
    if args.rot_deg is not None:
        cfg.rot_deg = float(args.rot_deg)
    if args.mirror_prob is not None:
        cfg.mirror_prob = float(args.mirror_prob)

    # Clamp probs
    cfg.drop_prob = float(np.clip(cfg.drop_prob, 0.0, 1.0))
    cfg.add_donor_prob = float(np.clip(cfg.add_donor_prob, 0.0, 1.0))
    cfg.dup_prob = float(np.clip(cfg.dup_prob, 0.0, 1.0))
    cfg.mirror_prob = float(np.clip(cfg.mirror_prob, 0.0, 1.0))
    cfg.scale_min = max(0.05, float(cfg.scale_min))
    cfg.scale_max = max(cfg.scale_min, float(cfg.scale_max))

    with open(args.json_in, "r") as f:
        dataset = json.load(f)

    out_root = os.path.join(args.data_root, args.out_mask_dir)
    ensure_dir(out_root)

    all_recs = iter_records(dataset)

    # Donor pool only from selected splits
    donor_pool: List[str] = []
    for split, _, rec in all_recs:
        if split in selected_splits_set and "label" in rec:
            donor_pool.append(rec["label"])

    # Output JSON copy
    out_dataset: Dict[str, Any] = {}
    for k, v in dataset.items():
        out_dataset[k] = list(v) if isinstance(v, list) else v

    # If replicating, rebuild ONLY selected split lists
    if args.num_aug_per_record > 1:
        for split in list(out_dataset.keys()):
            if isinstance(out_dataset[split], list) and split in selected_splits_set:
                out_dataset[split] = []

    counter=0
    counter_del = 0
    for split, idx, rec in tqdm(all_recs):
        if split not in selected_splits_set:
            counter_del+=1
            print("Deleted patients ",counter_del)
            continue
        counter+=1
        """if counter == 5:
            break"""


        label_rel = rec.get("label", None)
        if label_rel is None:
            continue

        label_path = os.path.join(args.data_root, label_rel)
        ct_rel = rec.get("image2", None)
        pet_rel = rec.get("image", None)

        try:
            base_mask, mask_aff, mask_hdr = load_nifti(label_path)
        except Exception as e:
            print(f"[WARN] Failed to read label {label_path}: {e}")
            continue
        base_mask_bin = (base_mask > 0)

        # Body mask: CT preferred, else PET, else full
        body = None
        if ct_rel is not None:
            ct_path = os.path.join(args.data_root, ct_rel)
            try:
                ct, _, _ = load_nifti(ct_path)
                body = compute_body_mask_from_ct(ct)
            except Exception as e:
                print(f"[WARN] Failed to read CT {ct_path} for body mask: {e}")

        if body is None and pet_rel is not None:
            pet_path = os.path.join(args.data_root, pet_rel)
            try:
                pet, _, _ = load_nifti(pet_path)
                body = compute_body_mask_from_pet(pet)
            except Exception as e:
                print(f"[WARN] Failed to read PET {pet_path} for body mask: {e}")

        if body is None:
            body = np.ones_like(base_mask_bin, dtype=bool)

        for a in range(args.num_aug_per_record):
            # Component-wise generator (works for both modes; profile controls magnitude)
            aug_mask = generate_one_mask_componentwise(
                base_mask=base_mask_bin,
                body_mask=body,
                rng=rng,
                cfg=cfg,
                donors=donor_pool,
                data_root=args.data_root,
                flip_axis=args.flip_axis
            )

            out_name = make_out_name(label_rel, aug_idx=a)
            out_path = os.path.join(out_root, out_name)
            save_mask_nifti(aug_mask.astype(np.uint8), mask_aff, mask_hdr, out_path)

            new_rec = dict(rec)
            new_rec["label"] = os.path.join(args.out_mask_dir, out_name).replace("\\", "/")

            if args.num_aug_per_record > 1:
                out_dataset[split].append(new_rec)
            else:
                if isinstance(out_dataset.get(split, None), list) and idx < len(out_dataset[split]):
                    out_dataset[split][idx] = new_rec
                else:
                    out_dataset.setdefault(split, [])
                    out_dataset[split].append(new_rec)

    with open(args.json_out, "w") as f:
        json.dump(out_dataset, f, indent=4)

    print(f"[OK] Selected splits: {selected_splits}")
    print(f"[OK] Donor pool size: {len(donor_pool)}")
    print(f"[OK] Profile: {args.profile}")
    print(f"[OK] drop_prob={cfg.drop_prob}, add_donor_prob={cfg.add_donor_prob}, dup_prob={cfg.dup_prob}, mirror_prob={cfg.mirror_prob}")
    print(f"[OK] rot_deg={cfg.rot_deg}, shift_vox={cfg.shift_vox}, scale=[{cfg.scale_min},{cfg.scale_max}]")
    print(f"[OK] Wrote augmented masks to: {out_root}")
    print(f"[OK] Wrote output JSON to: {args.json_out}")


if __name__ == "__main__":
    main()
