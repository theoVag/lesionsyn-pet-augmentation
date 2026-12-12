# Training code

The selected PET training entry points and helper modules are in `pet_custom/`. Install the environment and run the VAE, rectified-flow U-Net, and ControlNet commands from the working directory shown in [`../README.md`](../README.md).

Study-specific configs are under `pet_custom/configs/`. Supply authorized PET volumes, lesion masks, patient-level split manifests, and any required organ masks locally. Review the selected JSON configs and checkpoint model card before training or inference, and retain the exact configs and split manifest used for each experiment.
