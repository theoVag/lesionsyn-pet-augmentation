#!/usr/bin/env python

import monai
import argparse
import glob
import json
import os
import tempfile
from pathlib import Path

import torch
from monai.networks.nets import PatchDiscriminator
from monai.apps import download_and_extract
from monai.config import print_config
from monai.data import CacheDataset, DataLoader, ThreadDataLoader
from monai.inferers.inferer import SimpleInferer, SlidingWindowInferer
from monai.losses.adversarial_loss import PatchAdversarialLoss
from monai.losses.perceptual import PerceptualLoss
from monai.utils import set_determinism
from torch.amp import GradScaler, autocast
from torch.nn import L1Loss, MSELoss
from torch.optim import lr_scheduler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from scripts.transforms import VAE_Transform
from scripts.utils import KL_loss, define_instance, dynamic_infer
from plots_helper import save_val_recon_grid

import warnings

warnings.filterwarnings("ignore")

print_config()

parser = argparse.ArgumentParser(description="Choose imaging modality and device.")
parser.add_argument(
    "--modality", choices=["pet", "ct"],
    required=True,
    help="Imaging modality to use: 'pet' or 'ct'"
)
parser.add_argument(
    "--device", dest="device_key", required=True,
    help="Key/name for the torch device (e.g., 'cuda:0', 'cpu')"
)
parser.add_argument(
    "--pretrained_path", type=str, default="./models/autoencoder_ct_hug.pt",
    help="Path to a pretrained VAE model checkpoint for finetuning."
)
parser.add_argument(
    "--finetune", action="store_true",
    help="Enable finetuning: load weights from pretrained_path."
)


cmd_args = parser.parse_args()
SELECTED_MODALITY = cmd_args.modality
DEVICE_KEY = cmd_args.device_key
print(f"Using imaging modality: {SELECTED_MODALITY}")
print(f"Using device: {DEVICE_KEY}")

args = argparse.Namespace(**vars(cmd_args))


config_file = os.environ.get("MAISI_VAE_MODEL_DEF", "./configs/config_maisi.json")
environment_file = os.environ.get("MAISI_VAE_ENV_CONFIG", "./configs/environment_maisi_vae_train.json")
config_train_file = os.environ.get("MAISI_VAE_TRAIN_CONFIG", "./configs/config_maisi_vae_train_pet_template.json")

## --- Load Environment Settings ---
env_dict = json.load(open(environment_file, "r"))
for k, v in env_dict.items():
    setattr(args, k, v)
    print(f"Env {k}: {v}")

# model path
Path(args.model_dir).mkdir(parents=True, exist_ok=True)
trained_g_path = os.path.join(args.model_dir, "autoencoder_"+SELECTED_MODALITY+"30_miccai_new_finetune.pt")
trained_d_path = os.path.join(args.model_dir, "discriminator_"+SELECTED_MODALITY+"30_miccai_new_finetune.pt")
print(f"Trained model will be saved as {trained_g_path} and {trained_d_path}.")

# initialize tensorboard writer
Path(args.tfevent_path).mkdir(parents=True, exist_ok=True)
tensorboard_path = os.path.join(args.tfevent_path, "autoencoder_"+SELECTED_MODALITY+"30_miccai_new_finetune")
Path(tensorboard_path).mkdir(parents=True, exist_ok=True)
tensorboard_writer = SummaryWriter(tensorboard_path)
print(f"Tensorboard event will be saved as {tensorboard_path}.")

args.fig_dir = getattr(args, "fig_dir", os.path.join(args.model_dir, "figures_2"))
Path(args.fig_dir).mkdir(parents=True, exist_ok=True)

## --- Load Network Config ---
config_dict = json.load(open(config_file, "r"))
for k, v in config_dict.items():
    setattr(args, k, v)

## --- Load Training Config ---
config_train_dict = json.load(open(config_train_file, "r"))
for k, v in config_train_dict["data_option"].items():
    setattr(args, k, v)
    print(f"Data Opt {k}: {v}")
for k, v in config_train_dict["autoencoder_train"].items():
    setattr(args, k, v)
    print(f"AE Train {k}: {v}")

print("Network definition and training hyperparameters have been loaded.")

# Set deterministic training for reproducibility
set_determinism(seed=0)

args.splits_path = os.environ.get("PET_SPLITS_JSON", "./data/splits.json")
args.data_dir = os.environ.get("PET_DATA_ROOT", "./data")

def _abs(path: str, root: str) -> str:
    return path if os.path.isabs(path) else os.path.join(root, path)

def _cid_from_path(pth: str) -> str:
    return os.path.splitext(os.path.basename(pth))[0]

def _build_items_from_splits(splits_path: str, data_dir: str, modality: str, splits_key: str = "training") -> list[dict]:
    """
    Returns a flat list of dicts: {"image": <abs_path>, "case_id": <id>, "class": <modality>}
    """
    with open(splits_path, "r") as f:
        splits = json.load(f)

    all_raw = list(splits.get(splits_key, []))
    items = []

    for e in all_raw:
        if modality == "pet":
            bl_rel = e.get("image", None)
        elif modality == "ct":
            bl_rel = e.get("image2", None)
        else:
            bl_rel = None

        paths = []
        if bl_rel:
            p_bl = _abs(bl_rel, data_dir)
            if os.path.isfile(p_bl): paths.append(p_bl)

        if not paths:
            continue

        cid = e.get("case_id") or e.get("id") or _cid_from_path(paths[0])
        for p in paths:
            items.append({"image": p, "case_id": cid, "class": modality})

    print(f"[splits] modality={modality}: {len(items)} scans")
    return items


# --- Build PET & CT item lists ---
pet_items_train = _build_items_from_splits(args.splits_path, args.data_dir, modality="pet", splits_key="training")
pet_items_val   = _build_items_from_splits(args.splits_path, args.data_dir, modality="pet", splits_key="validation")

ct_items_train  = _build_items_from_splits(args.splits_path, args.data_dir, modality="ct", splits_key="training")
ct_items_val    = _build_items_from_splits(args.splits_path, args.data_dir, modality="ct", splits_key="validation")


train_files_pet, val_files_pet = pet_items_train, pet_items_val
train_files_ct,  val_files_ct  = ct_items_train,  ct_items_val

print(f"Dataset PET: train={len(train_files_pet)}, val={len(val_files_pet)}")
print(f"Dataset CT : train={len(train_files_ct)},  val={len(val_files_ct)}")

train_files = {"ct": train_files_ct, "pet": train_files_pet}
val_files   = {"ct": val_files_ct,  "pet": val_files_pet}

for modality in train_files.keys():
    print(f"Total number of training data for {modality} is {len(train_files[modality])}.")
    print(f"Total number of val data for {modality} is {len(val_files[modality])}.")


train_files_combined = train_files[SELECTED_MODALITY]
val_files_combined   = val_files[SELECTED_MODALITY]
train_files_combined = [dict(t) for t in {tuple(sorted(d.items())) for d in train_files_combined}]
val_files_combined = [dict(t) for t in {tuple(sorted(d.items())) for d in val_files_combined}]
print(train_files_combined)
print(val_files_combined[0])

val_files_combined = val_files_combined[:30]

for modality in train_files.keys():
    print(f"Total number of training data for {modality} is {len(train_files[modality])}.")
    print(f"Total number of val data for {modality} is {len(val_files[modality])}.")

train_files_combined = train_files[SELECTED_MODALITY]
val_files_combined   = val_files[SELECTED_MODALITY]

# Ensure uniqueness (using tuple sorting on dict items)
train_files_combined = [dict(t) for t in {tuple(sorted(d.items())) for d in train_files_combined}]
val_files_combined = [dict(t) for t in {tuple(sorted(d.items())) for d in val_files_combined}]

val_files_combined = val_files_combined[:30]


train_transform = VAE_Transform(
    is_train=True,
    random_aug=args.random_aug,
    k=4,
    patch_size=args.patch_size,
    val_patch_size=args.val_patch_size,
    output_dtype=torch.float16,
    spacing_type=args.spacing_type,
    spacing=args.spacing,
    image_keys=["image"],
    label_keys=[],
    additional_keys=[],
    select_channel=0,
)
val_transform = VAE_Transform(
    is_train=False,
    random_aug=False,
    k=4,
    val_patch_size=args.val_patch_size,
    output_dtype=torch.float16,
    image_keys=["image"],
    label_keys=[],
    additional_keys=[],
    select_channel=0,
)

print(f"Total number of training data is {len(train_files_combined)}.")
dataset_train = CacheDataset(data=train_files_combined, transform=train_transform, cache_rate=args.cache, num_workers=8)
dataloader_train = DataLoader(dataset_train, batch_size=args.batch_size, num_workers=8, shuffle=True,
                                    drop_last=True, persistent_workers=True, pin_memory=True)


print(f"Total number of validation data is {len(val_files_combined)}.")
dataset_val = CacheDataset(data=val_files_combined, transform=val_transform, cache_rate=args.cache, num_workers=8)
dataloader_val = DataLoader(dataset_val, batch_size=args.val_batch_size, num_workers=8, shuffle=False)


# --- Initialize networks ---
device = torch.device(DEVICE_KEY)

args.autoencoder_def["num_splits"] = 1
autoencoder = define_instance(args, "autoencoder_def").to(device)

discriminator_norm = "INSTANCE"
discriminator = PatchDiscriminator(
    spatial_dims=args.spatial_dims,
    num_layers_d=3,
    channels=32,
    in_channels=1,
    out_channels=1,
    norm=discriminator_norm,
).to(device)

if args.pretrained_path and args.finetune:
    if os.path.isfile(args.pretrained_path):
        print(f"Load pretrained weights from {args.pretrained_path}.")
        checkpoint_autoencoder = torch.load(args.pretrained_path, map_location=device)
        if "unet_state_dict" in checkpoint_autoencoder.keys():
            checkpoint_autoencoder = checkpoint_autoencoder["unet_state_dict"]
        autoencoder.load_state_dict(checkpoint_autoencoder)
    else:
        warnings.warn(f"Cannot find the pretrained weights {args.pretrained_path}. Training from scratch.")
elif not args.finetune:
    print("Training from scratch as finetune is False.")
else:
    print("Training from scratch as pretrained_path is not set.")


# --- Training Config ---

if args.recon_loss == "l2":
    intensity_loss = MSELoss()
    print("Use l2 loss")
else:
    intensity_loss = L1Loss(reduction="mean")
    print("Use l1 loss")

adv_loss = PatchAdversarialLoss(criterion="least_squares")

loss_perceptual = (
    PerceptualLoss(spatial_dims=3, network_type="squeeze", is_fake_3d=True, fake_3d_ratio=0.2).eval().to(device)
)

optimizer_g = torch.optim.Adam(params=autoencoder.parameters(), lr=args.lr, eps=1e-06 if args.amp else 1e-08)
optimizer_d = torch.optim.Adam(params=discriminator.parameters(), lr=args.lr, eps=1e-06 if args.amp else 1e-08)

def warmup_rule(epoch):
    if epoch < 10:
        return 0.01
    elif epoch < 20:
        return 0.1
    else:
        return 1.0

scheduler_g = lr_scheduler.LambdaLR(optimizer_g, lr_lambda=warmup_rule)
scheduler_d = lr_scheduler.LambdaLR(optimizer_d, lr_lambda=warmup_rule)

# set AMP scaler
if args.amp:
    scaler_g = GradScaler("cuda", init_scale=2.0**8, growth_factor=1.5)
    scaler_d = GradScaler("cuda", init_scale=2.0**8, growth_factor=1.5)


val_interval = args.val_interval
best_val_recon_epoch_loss = 10000000.0
total_step = 0
start_epoch = 0
max_epochs = args.n_epochs

val_inferer = (
    SlidingWindowInferer(
        roi_size=args.val_sliding_window_patch_size,
        sw_batch_size=8,
        progress=False,
        overlap=0.4,
        mode="gaussian",
        device=device,
        sw_device=device,
    )
    if args.val_sliding_window_patch_size
    else SimpleInferer()
)

def loss_weighted_sum(losses):
    return losses["recons_loss"] + args.kl_weight * losses["kl_loss"] + args.perceptual_weight * losses["p_loss"]

# --- Training and validation loops ---
# Initialize z_mu and z_sigma for scope outside the training loop (used for scale_factor monitoring)
z_mu = torch.tensor(0.0)
z_sigma = torch.tensor(0.0)

for epoch in tqdm(range(start_epoch, max_epochs)):
    autoencoder.train()
    discriminator.train()
    train_epoch_losses = {"recons_loss": 0, "kl_loss": 0, "p_loss": 0}
    print(f"Epoch {epoch} training...")

    for batch in tqdm(dataloader_train):
        images = batch["image"].to(device).contiguous()
        optimizer_g.zero_grad(set_to_none=True)
        optimizer_d.zero_grad(set_to_none=True)

        # Define z_mu and z_sigma within the training step
        with autocast("cuda", enabled=args.amp):
            # Train Generator
            reconstruction, z_mu, z_sigma = autoencoder(images)
            losses = {
                "recons_loss": intensity_loss(reconstruction, images),
                "kl_loss": KL_loss(z_mu, z_sigma),
                "p_loss": loss_perceptual(reconstruction.float(), images.float()),
            }
            logits_fake = discriminator(reconstruction.contiguous().float())[-1]
            generator_loss = adv_loss(logits_fake, target_is_real=True, for_discriminator=False)
            loss_g = loss_weighted_sum(losses) + args.adv_weight * generator_loss

            if args.amp:
                scaler_g.scale(loss_g).backward()
                scaler_g.unscale_(optimizer_g)
                scaler_g.step(optimizer_g)
                scaler_g.update()
            else:
                loss_g.backward()
                optimizer_g.step()

            # Train Discriminator
            logits_fake = discriminator(reconstruction.contiguous().detach())[-1]
            loss_d_fake = adv_loss(logits_fake, target_is_real=False, for_discriminator=True)
            logits_real = discriminator(images.contiguous().detach())[-1]
            loss_d_real = adv_loss(logits_real, target_is_real=True, for_discriminator=True)
            loss_d = (loss_d_fake + loss_d_real) * 0.5

            if args.amp:
                scaler_d.scale(loss_d).backward()
                scaler_d.step(optimizer_d)
                scaler_d.update()
            else:
                loss_d.backward()
                optimizer_d.step()

        # Log training loss: Ensure all logged values are Python scalars (.item())
        total_step += 1
        for loss_name, loss_value in losses.items():
            tensorboard_writer.add_scalar(f"train_{loss_name}_iter", loss_value.item(), total_step)
            train_epoch_losses[loss_name] += loss_value.item()

        tensorboard_writer.add_scalar("train_adv_loss_iter", generator_loss.item(), total_step)
        tensorboard_writer.add_scalar("train_fake_loss_iter", loss_d_fake.item(), total_step)
        tensorboard_writer.add_scalar("train_real_loss_iter", loss_d_real.item(), total_step)

    scheduler_g.step()
    scheduler_d.step()
    for key in train_epoch_losses:
        train_epoch_losses[key] /= len(dataloader_train)
    print(f"Epoch {epoch} train_vae_loss {loss_weighted_sum(train_epoch_losses):.6f}: {train_epoch_losses}.")
    for loss_name, loss_value in train_epoch_losses.items():
        tensorboard_writer.add_scalar(f"train_{loss_name}_epoch", loss_value, epoch)
    torch.save(autoencoder.state_dict(), trained_g_path)
    torch.save(discriminator.state_dict(), trained_d_path)
    print("Save trained autoencoder to", trained_g_path)
    print("Save trained discriminator to", trained_d_path)

    # Validation
    ii=0
    # z_mu and z_sigma from the last validation batch will be used for scale_factor monitoring
    if epoch % val_interval == 0:
        autoencoder.eval()
        val_epoch_losses = {"recons_loss": 0, "kl_loss": 0, "p_loss": 0}

        for batch in tqdm(dataloader_val):
            with torch.no_grad():
                with autocast("cuda", enabled=args.amp):
                    images = batch["image"] # Loaded onto CPU/RAM

                    # dynamic_infer handles moving images to sw_device and returns z_mu/z_sigma
                    reconstruction, z_mu, z_sigma = dynamic_infer(val_inferer, autoencoder, images)
                    reconstruction = reconstruction.to(device)

                    images_on_device = images.to(device)

                    val_epoch_losses["recons_loss"] += intensity_loss(reconstruction, images_on_device).item()
                    val_epoch_losses["kl_loss"] += KL_loss(z_mu, z_sigma).item()
                    val_epoch_losses["p_loss"] += loss_perceptual(reconstruction.float(), images_on_device.float()).item()

                    # ---- SAVE PLOTS FOR A FEW SAMPLES FROM THIS BATCH ----
                    case_ids = None
                    if "case_id" in batch:
                        case_ids = batch["case_id"]
                    if ii==0: #save only for the first batch
                        ii=1
                        save_val_recon_grid(
                            images=images.to(device),
                            recons=reconstruction,
                            epoch=epoch,
                            out_dir=args.fig_dir,
                            max_samples=6,
                            per_sample_png=False,
                            case_ids=case_ids,
                        )
                    # ------------------------------------------------------

        for key in val_epoch_losses:
            val_epoch_losses[key] /= len(dataloader_val)

        val_loss_g = loss_weighted_sum(val_epoch_losses)
        print(f"Epoch {epoch} val_vae_loss {val_loss_g:.6f}: {val_epoch_losses}.")

        if val_loss_g < best_val_recon_epoch_loss:
            best_val_recon_epoch_loss = val_loss_g
            trained_g_path_epoch = f"{trained_g_path[:-3]}_epoch{epoch}.pt"
            torch.save(autoencoder.state_dict(), trained_g_path_epoch)
            print("Got best val vae loss.")
            print("Save trained autoencoder to", trained_g_path_epoch)

        for loss_name, loss_value in val_epoch_losses.items():
            tensorboard_writer.add_scalar(loss_name, loss_value, epoch)

        # Monitor scale_factor
        # Use the z_mu from the LAST batch of the validation loop.
        if z_mu.numel() > 1:
            scale_factor_sample = 1.0 / z_mu.flatten().std()
            tensorboard_writer.add_scalar("val_one_sample_scale_factor", scale_factor_sample.item(), epoch)

for loader in (dataloader_train, dataloader_val):
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        iterator._shutdown_workers()
        loader._iterator = None
tensorboard_writer.close()
