# PET generation model card

## Intended use

Research generation of synthetic 3D FDG-PET volumes conditioned on binary lesion masks, for controlled methodological studies and segmentation augmentation experiments.

## Components

- Contrastive PET ControlNet: best historical checkpoint, associated with the archived generation pipeline.
- PET KL VAE: frozen, log-scale PET autoencoder checkpoint.
- Base diffusion U-Net: frozen PET rectified-flow prior.

All three are needed for the provided inference configuration. VAE and base U-Net are frozen during generation. The MAISI-derived network definitions needed by the pipeline are included in `training/pet_custom/networks`; MONAI remains a dependency for common network blocks and other components.

## Limitations

These are research weights, not a medical device and not validated for diagnosis, treatment planning, or clinical decision support. Conditioning and generated uptake can be imperfect, especially for small or multiple lesions. Apply quality control and independent clinical/scientific review. The historical downstream result does not establish external validity.