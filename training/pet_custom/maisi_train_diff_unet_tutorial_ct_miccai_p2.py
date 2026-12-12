#!/usr/bin/env python
# coding: utf-8

# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# &nbsp;&nbsp;&nbsp;&nbsp;http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.



import copy
import os
import json
import numpy as np
import nibabel as nib
import argparse
from monai.data import create_test_image_3d
from monai.config import print_config

from scripts.diff_model_setting import setup_logging
from run_functions import run_module_direct
print_config()

logger = setup_logging("notebook")

# Command-line options

parser = argparse.ArgumentParser(description="Choose imaging modality and dataset keys.")
parser.add_argument(
    "--image_key", dest="image_key", required=True,
    help="Key/name used to access the image in your dataset/dict"
)

parser.add_argument(
    "--label_key", dest="label_key", required=True,
    help="Key/name used to access the label/target in your dataset/dict"
)

parser.add_argument(
    "--device", dest="device", required=True,
    help="Key/name used to access the label/target in your dataset/dict"
)
parser.add_argument(
    "--model_path", dest="model_path", required=True,
    help="Key/name used to access the label/target in your dataset/dict"
)
parser.add_argument(
    "--fold", default=0,
    help="Imaging modality to use: 'pet' or 'ct'"
)
args = parser.parse_args()
IMAGE_KEY = args.image_key
LABEL_KEY = args.label_key
DEVICE_KEY = args.device
MODEL_PATH = args.model_path
FOLD = str(args.fold)
print(f"image_key={IMAGE_KEY}, label_key={LABEL_KEY}, device={DEVICE_KEY}, model_path={MODEL_PATH},fold={FOLD}")
print(f"image_key={IMAGE_KEY}, label_key={LABEL_KEY}, device={DEVICE_KEY}, model_path={MODEL_PATH}")

SIMULATE = False
maisi_version = "maisi3d-rflow"
model_def_path = os.environ.get("MAISI_MODEL_DEF", "./configs/config_maisi3d-rflow.json")
env_config_path = os.environ.get("MAISI_DIFF_ENV_CONFIG", "./configs/environment_maisi_diff_model_fold0.json")
model_config_path = os.environ.get("MAISI_DIFF_MODEL_CONFIG", "./configs/config_maisi_diff_model_fold0.json")

with open(model_def_path, "r") as f:
    model_def = json.load(f)
include_body_region = model_def["include_body_region"]
logger.info(f"MAISI version is {maisi_version}, whether to use body_region is {include_body_region}")

work_dir = os.environ.get("PET_WORK_DIR", "./temp_work_dir_miccai")
if not os.path.isdir(work_dir):
    os.makedirs(work_dir)

datalist_file = os.environ.get("PET_SPLITS_JSON", "./data/splits.json")
dataroot_dir = os.environ.get("PET_DATA_ROOT", "./data")

if SIMULATE:
    sim_datalist = {"training": [{"image": "tr_image_001.nii.gz"}, {"image": "tr_image_002.nii.gz"}]}
    dataroot_dir = os.path.join(work_dir, "temp_dataroot")
    sim_dim = (224, 224, 96)
    work_dir = "./temp_work_dir"
    if not os.path.isdir(work_dir):
        os.makedirs(work_dir)

    dataroot_dir = os.path.join(work_dir, "sim_dataroot")
    if not os.path.isdir(dataroot_dir):
        os.makedirs(dataroot_dir)

    datalist_file = os.path.join(work_dir, "sim_datalist.json")
    with open(datalist_file, "w") as f:
        json.dump(sim_datalist, f)

    for d in sim_datalist["training"]:
        im, _ = create_test_image_3d(
            sim_dim[0], sim_dim[1], sim_dim[2], rad_max=10, num_seg_classes=1, random_state=np.random.RandomState(42)
        )
        image_fpath = os.path.join(dataroot_dir, d["image"])
        nib.save(nib.Nifti1Image(im, affine=np.eye(4)), image_fpath)

    logger.info("Generated simulated images.")


# Load the environment, model, and architecture configurations.
with open(env_config_path, "r") as f:
    env_config = json.load(f)

with open(model_config_path, "r") as f:
    model_config = json.load(f)

env_config_out = copy.deepcopy(env_config)
model_config_out = copy.deepcopy(model_config)
model_def_out = copy.deepcopy(model_def)

env_config_out["data_base_dir"] = dataroot_dir
env_config_out["embedding_base_dir"] = os.path.join(work_dir, env_config_out["embedding_base_dir"])
env_config_out["json_data_list"] = datalist_file
existing_ckpt_filepath = env_config_out.get("existing_ckpt_filepath")
if not existing_ckpt_filepath or not os.path.exists(existing_ckpt_filepath):
    env_config_out["existing_ckpt_filepath"] = None


env_config_out["model_dir"] = os.path.join(os.path.join(work_dir, env_config_out["model_dir"]),"fold"+FOLD)
env_config_out["output_dir"] = os.path.join(os.path.join(work_dir, env_config_out["output_dir"]),"fold"+FOLD)

if IMAGE_KEY in ['image','image3']:
    trained_autoencoder_path = os.environ.get("PET_VAE_CHECKPOINT", "../../weights/vae_pet_logscale_epoch8.pt")

elif IMAGE_KEY in ['image2','image4']:
    trained_autoencoder_path = os.path.join(work_dir, "models/autoencoder_ct30_miccai_epoch8ds.pt")
elif IMAGE_KEY in ['label']:
    trained_autoencoder_path = os.path.join(work_dir, "models/autoencoder_pet30_miccai_epoch4_best_sofar.pt")

print(trained_autoencoder_path)


env_config_out["trained_autoencoder_path"] = trained_autoencoder_path
env_config_out["model_filename"] = MODEL_PATH

# Create necessary directories
os.makedirs(env_config_out["embedding_base_dir"], exist_ok=True)
os.makedirs(env_config_out["model_dir"], exist_ok=True)
os.makedirs(env_config_out["output_dir"], exist_ok=True)
env_config_filepath = os.path.join(work_dir, f"environment_maisi_diff_model_fold{FOLD}.json")
with open(env_config_filepath, "w") as f:
    json.dump(env_config_out, f, sort_keys=True, indent=4)



model_config_out["diffusion_unet_train"]["n_epochs"] = int(
    os.environ.get("PET_DIFFUSION_EPOCHS", model_config_out["diffusion_unet_train"]["n_epochs"])
)
model_config_out["image_key"] = IMAGE_KEY


model_config_filepath = os.path.join(work_dir, f"config_maisi_diff_model_fold{FOLD}.json")
with open(model_config_filepath, "w") as f:
    json.dump(model_config_out, f, sort_keys=True, indent=4)

# Save the model definition used by the run.
model_def_out["autoencoder_def"]["num_splits"] = 2
model_def_filepath = os.path.join(work_dir, "config_maisi.json")
with open(model_def_filepath, "w") as f:
    json.dump(model_def_out, f, sort_keys=True, indent=4)

# Print files and folders under work_dir
logger.info(f"files and folders under work_dir: {os.listdir(work_dir)}.")

num_gpus = 1
logger.info(f"number of GPUs: {num_gpus}.")
# ## Step 1: Encode training data into latent embeddings.
logger.info("Creating training data...")
module = "scripts.diff_model_create_training_data_new"
module_args = [
    "--env_config",
    env_config_filepath,
    "--model_config",
    model_config_filepath,
    "--model_def",
    model_def_filepath,
    "--num_gpus",
    str(num_gpus),
    "--json_image_keys",
    IMAGE_KEY, #"image,image2,image3,image4",
    "--json_label_keys",
    LABEL_KEY, #"label,label2",
    "--device_key",
    DEVICE_KEY
]
run_module_direct(module,module_args)
print("DATA CREATION DONE.")

logger.info("JSON creation.")
# ### Create .json files for embedding files
def list_gz_files(folder_path):
    gz_files = []
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.endswith(".gz"):
                gz_files.append(os.path.join(root, file))
    return gz_files


def create_json_files(gz_files):
    for gz_file in gz_files:
        img = nib.load(gz_file)
        dimensions = img.shape
        dimensions = dimensions[:3]
        spacing = img.header.get_zooms()[:3]
        spacing = spacing[:3]
        spacing = [float(_item) for _item in spacing]
        data = {"dim": dimensions, "spacing": spacing}
        if include_body_region:
            # Body-region indices encode coarse anatomical regions from head to lower body.


            data["top_region_index"] = [0, 1, 0, 0]  # chest region
            data["bottom_region_index"] = [0, 0, 1, 0]  # abdomen region
        logger.info(f"data: {data}.")
        json_filename = gz_file + ".json"
        with open(json_filename, "w") as json_file:
            json.dump(data, json_file, indent=4)
        logger.info(f"Save json file to {json_filename}")

folder_path = env_config_out["embedding_base_dir"]
gz_files = list_gz_files(folder_path)
create_json_files(gz_files)

logger.info("Completed creating .json files for all embedding files.")

# ## Step 2: Train and sample the rectified-flow model.
logger.info("Model training...")
n_epochs = model_config_out["diffusion_unet_train"]["n_epochs"]
if n_epochs > 0:
    logger.info("Training the model...")

    # Define the arguments for torchrun
    module = "scripts.diff_model_train_weighted_loss_x0aux_rflowclip"
    module_args = [
        "--env_config",
        env_config_filepath,
        "--model_config",
        model_config_filepath,
        "--model_def",
        model_def_filepath,
        "--num_gpus",
        str(num_gpus),
        "--device_key",
        DEVICE_KEY
    ]
    run_module_direct(module,module_args)


logger.info("Rectified-flow training completed.")
