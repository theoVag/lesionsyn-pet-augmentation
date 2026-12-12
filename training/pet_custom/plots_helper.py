from matplotlib import pyplot as plt
import torch
from scripts.utils_plot import find_label_center_loc, get_xyz_plot
import os

def save_val_recon_grid(
    images: torch.Tensor,
    recons: torch.Tensor,
    epoch: int,
    out_dir: str,
    max_samples: int = 6,
    per_sample_png: bool = False,
    case_ids: list | None = None,
):
    """
    Saves a grid: for each sample -> [Original | Reconstructed].
    Also (optionally) saves a PNG per sample.
    Expects images/recons shaped [B, 1, Z, Y, X] (as in your code).
    """
    images = images.detach().cpu()
    recons = recons.detach().cpu()
    b = images.shape[0]
    n = min(b, max_samples)

    # Build the grid
    rows, cols = n, 2
    fig = plt.figure(figsize=(8 * cols, 4 * rows))
    plt.subplots_adjust(wspace=0.02, hspace=0.2)

    for i in range(n):
        # pick the same center for both
        center = find_label_center_loc(images[i, 0, ...])
        vis_img   = get_xyz_plot(images[i, ...],  center, mask_bool=False)        # H x W x 3 (RGB montage)
        vis_recon = get_xyz_plot(recons[i, ...],  center, mask_bool=False)

        # Row i: col 1 = original
        ax1 = plt.subplot(rows, cols, i * cols + 1)
        ax1.imshow(vis_img)
        if case_ids is not None and i < len(case_ids):
            ax1.set_title(f"{case_ids[i]} — Original", fontsize=11)
        else:
            ax1.set_title("Original", fontsize=11)
        ax1.axis("off")

        # Row i: col 2 = reconstruction
        ax2 = plt.subplot(rows, cols, i * cols + 2)
        ax2.imshow(vis_recon)
        ax2.set_title("Reconstruction", fontsize=11)
        ax2.axis("off")

        # Optional: also save per-sample PNGs
        if per_sample_png:
            sample_path = os.path.join(out_dir, f"val_epoch{epoch:04d}_sample{i:02d}.png")
            fig_s = plt.figure(figsize=(12, 5))
            ax_s1 = plt.subplot(1, 2, 1); ax_s1.imshow(vis_img);   ax_s1.set_title("Original");      ax_s1.axis("off")
            ax_s2 = plt.subplot(1, 2, 2); ax_s2.imshow(vis_recon); ax_s2.set_title("Reconstruction"); ax_s2.axis("off")
            fig_s.tight_layout()
            fig_s.savefig(sample_path, dpi=150, bbox_inches="tight")
            plt.close(fig_s)

    fig.suptitle(f"Validation — Epoch {epoch}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out_path = os.path.join(out_dir, f"val_epoch{epoch:04d}_grid.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[val] Saved reconstruction grid to: {out_path}")
