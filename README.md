# A Few-Step Generative Model on Cumulative Flow Maps

Official code for **A Few-Step Generative Model on Cumulative Flow Maps** (ACM Transactions on Graphics, 2026)
by Zhiqi Li\*, Duowen Chen\*, Yuchen Sun\* and Bo Zhu (\* equal contribution).

[Paper](https://arxiv.org/abs/2605.03623) · [DOI](https://doi.org/10.1145/3811380)

A cumulative flow map (CFM) network `D(x_t, t, r)` predicts the endpoint of the transport from
time `t` to time `r`. It is trained with one loss (Eq. 7 of the paper) whose coefficients are
instantiated for a given base model (DDIM, EDM, x1-prediction and u-prediction flow matching), and
it samples in one or a few steps. This repository contains the training and evaluation code of the
image experiment (`image/`), the geometry-distribution experiment (`geodist/`), the
image-to-sketch experiment (`sketch/`), the SDF experiment (`sdf/`) and the joint-prediction experiment (`joints/`).

## Install

Tested with Python 3.10, PyTorch 2.11.0 and CUDA 12.8.

```bash
git clone https://github.com/ZhiqiLi-CG/Cumulative_Flow_Map.git && cd Cumulative_Flow_Map
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

`sketch/` uses its own environment with [pydiffvg](https://github.com/BachiLi/diffvg) (built with `nvcc`
from CUDA 12.8) and OpenAI [CLIP](https://github.com/openai/CLIP):

```bash
python -m venv venv_sketch && source venv_sketch/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r sketch/requirements.txt
pip install --no-deps git+https://github.com/openai/CLIP.git
cd sketch && bash install_diffvg.sh && cd ..
```

## Data

Commands are run from the repository root.

**CelebA-HQ 256** (`image/`): 30,000 images in one class folder, then their VAE latents.

```bash
hf download korexyz/celeba-hq-256x256 --repo-type dataset --local-dir data/celebahq_parquet
python image/prepare_celebahq.py --parquet data/celebahq_parquet --out data/celebahq256
python image/prepare_latents.py --images data/celebahq256/all --out data/celebahq256_latents.pt
```

**Shapes** (`geodist/`): the `warrior` mesh of Geometry Distribution.

```bash
hf download Zbalpha/shapes warrior.obj --repo-type dataset --local-dir data/shapes
```

**ControlSketch** (`sketch/`): the `cat`, `fish` and `rabbit` classes of the
[ControlSketch dataset](https://drive.google.com/drive/folders/1L5kubR416QoTD_UAqH2FtSgNL4leUcys) and the
refinement network of [SwiftSketch](https://github.com/swiftsketch/SwiftSketch). `prepare_data.py` adds the
CLIP image features to the samples and writes the data caches.

```bash
gdown 1hpecrM7Uv7_BpwkS_RE1RLyXpNdGwcd7 -O data/controlsketch_train.tar.gz
gdown 1_07P6QcSqBSq1sYuaGaHT1kE4gLL8H0w -O data/controlsketch_validation.tar.gz
gdown 1OrLzwaJXZ4SlDw3hqn71Yg1L01ytLv2x -O data/refinement-network.zip
mkdir -p sketch/controlsketch_data sketch/save
tar xzf data/controlsketch_train.tar.gz -C sketch/controlsketch_data train/cat train/fish train/rabbit
tar xzf data/controlsketch_validation.tar.gz -C sketch/controlsketch_data validation/cat validation/fish validation/rabbit
unzip data/refinement-network.zip -d sketch/save
cd sketch && python prepare_data.py --root controlsketch_data --classes cat fish rabbit && cd ..
```

**ShapeNet SDF** (`sdf/`): the ShapeNet-CoreV2 meshes (the dataset `ShapeNet/ShapeNetCore` on Hugging Face asks to
accept its terms of use first), turned into SDF samples with the preprocessing of
[sdf_gen](https://github.com/1zb/sdf_gen), whose split lists are used.

```bash
hf download ShapeNet/ShapeNetCore --repo-type dataset --include "*.zip" --local-dir data/ShapeNetCore
for z in data/ShapeNetCore/*.zip; do unzip -q -n $z '*/models/model_normalized.obj' -d data/ShapeNetCore; done
git clone https://github.com/1zb/sdf_gen.git
git -C sdf_gen checkout 6890bcc
python sdf/prepare_data.py --meshes data/ShapeNetCore --sdf_gen sdf_gen --out data/shapenet_sdf/sdf
cp -r sdf_gen/shapenet_split data/shapenet_sdf/split
```

**RigNet** (`joints/`): the pre-processed dataset of [RigNet](https://github.com/zhan-xu/RigNet), turned into surface
points and joints of the training and test shapes.

```bash
mkdir -p data
gdown 1-B6hJ4423rw1LrTForHp7oaG5qRAbJx3 -O data/rignet.zip
unzip -q data/rignet.zip "obj_remesh/*" "rig_info_remesh/*" "*_final.txt" -d data/rignet_raw
python joints/prepare_rignet.py --rignet data/rignet_raw --out data/rignet
```

## Experiments

| Experiment | Paper | Config | Checkpoint |
|---|---|---|---|
| CFM-DDIM, latent DiT-B/2, CelebA-HQ 256 | Table 1a "CFM-DDIM (Ours)" | `image/configs/celebahq_latent_dit_ddim.yaml`, `image/configs/celebahq_latent_dit_cfm_ddim_fd.yaml` | `epoch_400000.pt` |
| Self-distillation | Table 1b "Self-distillation" | same as above | `epoch_100000.pt` |
| CFM-DDIM from scratch | Table 1b "Scratch" | `image/configs/celebahq_latent_dit_cfm_ddim.yaml` | `epoch_100000.pt` |
| CFM-EDM | Table 2 "EDM (Ours)", Fig. 3, Fig. 10 | `geodist/configs/geodist_cfm_edm.yaml` | `checkpoint-700.pth` |
| CFM with x1-prediction flow matching | Table 2 "x1-pred FM" | `geodist/configs/geodist_cfm_x1fm.yaml` | `checkpoint-100.pth` |
| CFM with u-prediction flow matching | Table 2 "u-pred FM" | `geodist/configs/geodist_cfm_ufm.yaml` | `checkpoint-100.pth` |
| CFM-DDIM image-to-sketch, ControlSketch cat / fish / rabbit | Table 3c "CFM 4-step", "CFM 1-step" | `sketch/configs/controlsketch_{cat,fish,rabbit}_cfm.txt` | `ckpt10000.pt` |
| CFM with x1-prediction flow matching, SDF from 64 surface points, ShapeNet | Table 3b "Ours (4-step)", "Ours (10-step)"; Fig. 7 | `sdf/configs/shapenet_sdf_cfm_x1fm.yaml` | `epoch_350000.pt` |
| CFM-DDIM joint prediction from surface points, RigNet | Table 3a "Ours (CFM-DDIM 50-step)", "(10-step)", "(5-step)" | `joints/configs/rignet_ddim.yaml`, `joints/configs/rignet_cfm_ddim.yaml` | `epoch_200.pt` |

Training resumes from the latest checkpoint in the run folder.

### CFM-DDIM on CelebA-HQ

Two stages: a multi-step DDIM model is trained for 50K steps, then CFM-DDIM starts from its checkpoint
and follows the learning-rate schedule of the config (`train.lr_schedule`).

```bash
python image/train.py --config image/configs/celebahq_latent_dit_ddim.yaml --data data/celebahq256_latents.pt --out runs/ddim
python image/train.py --config image/configs/celebahq_latent_dit_cfm_ddim_fd.yaml --data data/celebahq256_latents.pt --out runs/cfm_ddim_2stage --init-from runs/ddim/epoch_50000.pt
python image/generate.py --config image/configs/celebahq_latent_dit_cfm_ddim_fd.yaml --ckpt runs/cfm_ddim_2stage/epoch_400000.pt --time-points 999,0 --num 50000 --out runs/cfm_ddim_2stage/gen_1
python image/fid.py --real data/celebahq256/all --fake runs/cfm_ddim_2stage/gen_1
```

The other columns use `--time-points 999,750,500,250,0` (4 steps) and
`--time-points $(python -c "print(','.join(str(999 * (128 - i) // 128) for i in range(129)))")` (128 steps).
`epoch_100000.pt` of the same run is the "Self-distillation" entry of Table 1b.

### CFM-DDIM from scratch

```bash
python image/train.py --config image/configs/celebahq_latent_dit_cfm_ddim.yaml --data data/celebahq256_latents.pt --out runs/cfm_ddim
python image/generate.py --config image/configs/celebahq_latent_dit_cfm_ddim.yaml --ckpt runs/cfm_ddim/epoch_100000.pt --steps 1 --num 50000 --out runs/cfm_ddim/gen_1
python image/fid.py --real data/celebahq256/all --fake runs/cfm_ddim/gen_1
```

`--steps 4` and `--steps 128` give the other columns (FID-50k of the EMA weights). `--set key=value`
overrides a config entry, e.g. `--set train.max_steps=1000`.

### CFM on geometry distributions

A command-line flag overrides the config entry of the same name.

```bash
python geodist/train.py --config geodist/configs/geodist_cfm_edm.yaml --data_path data/shapes/warrior.obj --output_dir runs/geo_cfm_edm --log_dir runs/geo_cfm_edm
python geodist/sample_cfm.py --variant cfm_edm --pth runs/geo_cfm_edm/checkpoint-700.pth --num-steps 6 --N 1000000 --output runs/geo_cfm_edm/samples_6
python geodist/eval.py --ply runs/geo_cfm_edm/samples_6/sample.ply --reference data/shapes/warrior.obj --vertices
```

For the other rows, replace the config, `--variant` (`cfm_x1fm`, `cfm_ufm`) and the checkpoint. `sample_cfm.py`
samples the EMA weights of the checkpoint. `--num-steps 60`, `6` and `3` give the columns of Table 2: the
Chamfer distance between 1M generated points and the vertices of the `warrior` mesh.

### Image-to-sketch on ControlSketch

One model per class, on the SwiftSketch network. `metric.py` samples a sketch for every image of a split,
applies the SwiftSketch refinement network and prints the mean MS-SSIM and DreamSim.

```bash
cd sketch
python train.py @configs/controlsketch_cat_cfm.txt --save_dir ../runs/sketch_cat
python metric.py @configs/controlsketch_cat_cfm.txt --checkpoint ../runs/sketch_cat/seed20_lr5e-05_bs32_T50/ckpt10000.pt --input_dir controlsketch_data/validation --data_folder cat --cache_name cat_data.pt --output_dir ../runs/sketch_cat/eval_validation_4 --steps 4
```

`--steps 1` gives the 1-step row, and `--input_dir controlsketch_data/train` the training images ("Seen";
`controlsketch_data/validation` is "Unseen"). For the other classes, replace `cat` by `fish` or `rabbit`.

### SDF generation on ShapeNet

The Functional Diffusion network generates the SDF of a shape from a noise function, conditioned on 64 points of
its surface and its category. Training runs four processes with 8 shapes each. `eval.py` generates the SDF of every
shape of the test split with the EMA weights and prints the Chamfer distance, F-score and boundary loss.

```bash
accelerate launch --multi_gpu --num_processes 4 sdf/train.py --config sdf/configs/shapenet_sdf_cfm_x1fm.yaml --data data/shapenet_sdf --out runs/sdf_cfm_x1fm
python sdf/eval.py --config sdf/configs/shapenet_sdf_cfm_x1fm.yaml --data data/shapenet_sdf --ckpt runs/sdf_cfm_x1fm/epoch_350000.pt --steps 4
```

`--steps 10` gives the 10-step row.

### Joint prediction on RigNet

The network transforms 2,048 points on the surface of a shape into its skeleton joints. Training has two stages: a
multi-step DDIM model is trained for 2,100 epochs, then CFM-DDIM starts from its checkpoint and is trained for 200
epochs. `eval.py` predicts the joints of every shape of the test split and prints CD-J2J, IoU, precision and recall.

```bash
python joints/train.py --config joints/configs/rignet_ddim.yaml --data data/rignet --out runs/joints_ddim
python joints/train.py --config joints/configs/rignet_cfm_ddim.yaml --data data/rignet --out runs/joints_cfm_ddim --init-from runs/joints_ddim/epoch_2100.pt
python joints/eval.py --config joints/configs/rignet_cfm_ddim.yaml --data data/rignet --ckpt runs/joints_cfm_ddim/epoch_200.pt --steps 10
```

`--steps 50` and `--steps 5` give the other rows. `--out <folder>` writes the predicted joints of each shape as a `.ply` file.

## Citation

```bibtex
@article{li2026cfm,
  title   = {A Few-Step Generative Model on Cumulative Flow Maps},
  author  = {Li, Zhiqi and Chen, Duowen and Sun, Yuchen and Zhu, Bo},
  journal = {ACM Transactions on Graphics},
  volume  = {45},
  number  = {4},
  year    = {2026},
  doi     = {10.1145/3811380}
}
```

## Acknowledgements

The code builds on the following projects; their licences apply to the adapted files.

- `image/`: [DiT](https://github.com/facebookresearch/DiT); EMA from [flow_matching](https://github.com/facebookresearch/flow_matching).
- `sketch/`: [SwiftSketch](https://github.com/swiftsketch/SwiftSketch) (network, refinement network, data and losses), [guided-diffusion](https://github.com/openai/guided-diffusion), [diffvg](https://github.com/BachiLi/diffvg), [CLIP](https://github.com/openai/CLIP), [DreamSim](https://github.com/ssundaram21/dreamsim), [RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4).
- `geodist/`: [Geometry Distribution](https://github.com/1zb/GeomDist), [EDM](https://github.com/NVlabs/edm), training utilities from [MAE](https://github.com/facebookresearch/mae); EMA from [flow_matching](https://github.com/facebookresearch/flow_matching).
- `sdf/`: [Functional Diffusion](https://github.com/1zb/functional-diffusion) and [3DShape2VecSet](https://github.com/1zb/3DShape2VecSet) (network and data pipeline), [sdf_gen](https://github.com/1zb/sdf_gen) (preprocessing); EMA from [flow_matching](https://github.com/facebookresearch/flow_matching).
- `joints/`: [PDT](https://github.com/shanemankiw/PDT) (network and data pipeline), whose network combines [PVCNN](https://github.com/mit-han-lab/pvcnn) and [DiT-3D](https://github.com/DiT-3D/DiT-3D); [RigNet](https://github.com/zhan-xu/RigNet) (dataset and metrics).
