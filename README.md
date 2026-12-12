# LesionSyn-PET

Code accompanying **“LesionSyn-PET: Lesion-Conditioned Latent Rectified Flow for Whole-Body FDG-PET Synthesis.”** 

## Contents

The repository includes mask augmentation, PET VAE training, rectified-flow U-Net training and sampling, and ControlNet training and inference for saving synthetic PET samples. Project-specific MAISI-derived model definitions are included in `training/pet_custom/networks`.

## Install

The reference environment is in [`environment/environment.yml`](environment/environment.yml). Checkpoints are stored with Git LFS.

```bash
conda env create -f environment/environment.yml
conda activate lesionsyn-pet
git lfs install
git lfs pull
sha256sum -c weights/SHA256SUMS
```

Use preprocessed PET NIfTI volumes and aligned lesion masks. The split JSON must contain `training` and `validation` lists, and may contain `testing`; records use `image`, `label`, and preferably a unique `case_id`. Paths are relative to the data root or absolute. Images and labels must share voxel dimensions and affine. Data, split manifests, and organ masks are not distributed.

Before running the examples, set these variables to paths for your data and outputs:

```bash
export PET_DATA_ROOT="$DATA_ROOT"
export PET_SPLITS_JSON="$SPLITS_JSON"
export PET_WORK_DIR="./work"
export AUGMENTED_SPLITS_JSON="$PET_WORK_DIR/splits_augmented.json"
export MASK_DIR="$PET_DATA_ROOT/SEG_AUG"
export GENERATED_PET_DIR="$PET_WORK_DIR/generated"
export CONTROLNET_ENV_JSON="configs/environment_maisi_controlnet_train.json"
```

Run the following PET-specific commands from `training/pet_custom/`:

```bash
cd training/pet_custom
```

Set `DATA_ROOT` and `SPLITS_JSON` to local paths before exporting. Set paths and training values in `configs/environment_maisi_vae_train.json`, `configs/environment_maisi_diff_model_fold0.json`, `configs/environment_maisi_controlnet_train.json`, and their corresponding model/training configs. After training, point `VAE_CHECKPOINT`, `DIFFUSION_CHECKPOINT`, and the ControlNet environment JSON to the selected saved weights. The examples below use the included PET checkpoints for inference; use your trained checkpoint paths where indicated.

## 1. Augment lesion masks

This creates additional training masks and an updated manifest. Keep the original manifest for VAE training.

```bash
python augment_masks_strong_fixed.py \
  --json_in "$PET_SPLITS_JSON" --data_root "$PET_DATA_ROOT" \
  --out_mask_dir SEG_AUG --json_out "$AUGMENTED_SPLITS_JSON" \
  --profile strong --mode advanced --seed 0 --splits training
```

## 2. Train the PET VAE

```bash
python maisi_train_vae_tutorial_pet_miccai_new.py --modality pet --device cuda
```

Set `VAE_CHECKPOINT` to the selected saved VAE state dict before training the diffusion U-Net.

## 3. Train the rectified-flow diffusion U-Net

This command creates latent embeddings and trains the base U-Net from the PET split manifest.

```bash
export PET_VAE_CHECKPOINT="$VAE_CHECKPOINT"
export PET_WORK_DIR="./work"
python maisi_train_diff_unet_tutorial_ct_miccai_p2.py \
  --image_key image --label_key label --device cuda \
  --model_path diffusion_unet_pet.pt --fold 0
```

The checkpoint is saved under `$PET_WORK_DIR/models_p2/fold0/`. Its actual filename is the value of `--model_path`.

## 4. Infer with the diffusion U-Net alone

This samples a volume conditioned on voxel spacing and modality, without lesion-mask conditioning. Use it to inspect the base PET prior; lesion-conditioned synthesis is in step 6.

```bash
python -m scripts.infer_diffusion_unet_rflow \
  --vae-checkpoint "$VAE_CHECKPOINT" \
  --diffusion-checkpoint "$DIFFUSION_CHECKPOINT" \
  --output "$PET_WORK_DIR/diffusion_sample.nii.gz" \
  --shape 256 256 512 --spacing 2.0364 2.0364 3.0 \
  --steps 30 --modality 1 --seed 0 --device cuda
```

For a quick functional check, use a small shape divisible by 4, such as `64 64 64`. Sampling a full-size volume requires substantial GPU memory.

## 5. Train ControlNet

Build the ControlNet manifest from the *paired real* split and embeddings produced during diffusion training, then train ControlNet. The environment JSON must point to the manifest, embeddings, VAE, and diffusion checkpoints.

```bash
python create_controlnet_datalist_from_split.py \
  --split-json "$PET_SPLITS_JSON" --data-root "$PET_DATA_ROOT" \
  --embedding-root "$PET_WORK_DIR/embeddings" \
  --output-json data/controlnet_datalist.json
python -m scripts.train_controlnet_augmentation_contrastive_rflowclip_bestofthebest \
  --environment-file configs/environment_maisi_controlnet_train.json \
  --config-file configs/config_maisi.json \
  --training-config configs/config_maisi_controlnet_train.json
```

## 6. Infer with ControlNet from masks

Set `trained_controlnet_path`, `trained_diffusion_path`, and `trained_autoencoder_path` in the ControlNet environment JSON. Supply lesion masks as NIfTI files.

```bash
python -m scripts.generate_synthetic_from_masks_controlnet_rflowclip_fixed \
  --environment-file "$CONTROLNET_ENV_JSON" \
  --config-file configs/config_maisi.json \
  --training-config configs/config_maisi_controlnet_historical_p2.json \
  --label-dir "$MASK_DIR" --out-dir "$GENERATED_PET_DIR" --save-labels
```

The generator saves PET volumes under `synthetic/`, labelmaps under `labelmap/`, and optional individual masks under `masks/`. Generated files remain in the requested output directory for downstream use.

## Citation

Cite the LesionSyn-PET manuscript and the MONAI/MAISI sources identified in [`LICENSES/NOTICE`](LICENSES/NOTICE).
