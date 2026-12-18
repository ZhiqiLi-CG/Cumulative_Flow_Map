# A Few-Step Generative Model on Cumulative Flow Maps

Zhiqi Li\*, Duowen Chen\*, Yuchen Sun\*, Bo Zhu (\* equal contribution)

ACM Transactions on Graphics 45(4), July 2026 &nbsp;|&nbsp; [arXiv:2605.03623](https://arxiv.org/abs/2605.03623) &nbsp;|&nbsp; doi:10.1145/3811380

A cumulative flow map (CFM) network `D(x_t, t, r)` predicts the endpoint of the transport from
time `t` to time `r`. It is trained with one loss (Eq. 7 of the paper) whose coefficients are
instantiated for a given base model (DDIM, EDM, x1-prediction and u-prediction flow matching), and
it samples in one or a few steps. This repository contains the training and evaluation code of the
paper's experiments, one folder per task: `image/`, `geodist/`, `pdt/`, `sdf/`, `sketch/`.

## Install

Tested with Python 3.10, PyTorch 2.11.0 and CUDA 12.8.

```bash
git clone https://github.com/ZhiqiLi-CG/Cumulative_Flow_Map.git && cd Cumulative_Flow_Map
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Two tasks need extra packages:

- `pdt/`: `pip install torch_geometric==2.8.1 omegaconf==2.4.0 networkx==3.4.2 open3d==0.20.0 ninja`
  and a CUDA compiler (`nvcc`) on the `PATH`; the PVCNN operators in `pdt/modules/functional` are
  compiled on first import.
- `sketch/`: [`pydiffvg`](https://github.com/BachiLi/diffvg), OpenAI [`clip`](https://github.com/openai/CLIP),
  and `pip install svgpathtools lpips dreamsim opencv-python`.

## Data

All commands below are run from the repository root and use these locations.

**CelebA-HQ 256** (`image/`): 30,000 images in one class folder, then VAE latents for the latent models.

```bash
hf download korexyz/celeba-hq-256x256 --repo-type dataset --local-dir data/celebahq_parquet
python image/prepare_celebahq.py --parquet data/celebahq_parquet --out data/celebahq256
python image/prepare_latents.py --images data/celebahq256/all --out data/celebahq256_latents.pt
```

**Shapes** (`geodist/`): the meshes of Geometry Distribution, normalised once.

```bash
hf download Zbalpha/shapes lamp.obj --repo-type dataset --local-dir data/shapes
python geodist/normalize.py --path data/shapes/lamp.obj --output data/shapes/lamp_normalized.obj --scale data/shapes/lamp_scale.npy
```

**RigNet** (`pdt/`): the processed RigNet files of [PDT](https://github.com/shanemankiw/PDT) (download
link in its README), placed as `data/RigNet/train_final_rot90.pkl` and `data/RigNet/test_final_rot90.pkl`.

**ShapeNet SDF** (`sdf/`): the ShapeNet-v2 SDF samples and split lists of
[3DShape2VecSet](https://github.com/1zb/3DShape2VecSet), placed as
`data/shapenet/lists/ShapeNetV2_point/<category>/{train,val,test}.lst` and
`data/shapenet/npz/<category>/<shape id>.npz` (arrays `vol_points`, `vol_sdf`, `near_points`,
`near_sdf`, `surface_points`).

**ControlSketch** (`sketch/`): the dataset and the refinement network of
[SwiftSketch](https://github.com/swiftsketch/SwiftSketch), placed as
`sketch/controlsketch_data/{train,validation}/<class>` and
`sketch/save/refinement-network/model000430000.pt` (with its `args.json`).

## Experiments

Each experiment is one config. `--set key=value` (image, sdf) or the command-line flag of the same
name (geodist, pdt, sketch) overrides a config entry; training resumes from the latest checkpoint
in the run folder.

| Experiment | Paper | Config | Commands |
|---|---|---|---|
| CFM-DDIM, latent DiT-B/2, CelebA-HQ 256 | Table 1a, Fig. 8; Table 1b "Scratch" (100K checkpoint) | `image/configs/celebahq_latent_dit_cfm_ddim.yaml` | [A](#a-cfm-ddim-on-celeba-hq) |
| Self-distillation | Table 1b | `image/configs/celebahq_latent_dit_ddim.yaml`, `image/configs/celebahq_latent_dit_cfm_ddim_selfdistill.yaml` | [B](#b-self-distillation) |
| Without mixing `r = t` samples | Table 1b | `image/configs/celebahq_latent_dit_cfm_ddim_no_mixing.yaml` | [C](#c-without-mixing) |
| Learning-rate study, DDIM and u-FM | Fig. 12 | `image/configs/celebahq_latent_dit_cfm_ddim_bs32.yaml`, `image/configs/celebahq_latent_dit_ufm_bs32.yaml` | [D](#d-learning-rate-study) |
| Pixel-space x1-FM, JiT-B/16 (JVP and discrete loss) | Supplement B.1 | `image/configs/celebahq_pixel_jit_x1fm_stage1.yaml`, `..._stage2.yaml`, `..._discrete.yaml` | [E](#e-pixel-space-x1-fm) |
| Geometry Distribution baseline (EDM) | Table 2, Fig. 3, Fig. 10 | `geodist/configs/geodist_edm.yaml` | [F](#f-geometry-distribution-baseline) |
| CFM-EDM on geometry distributions | Table 2, Fig. 3, Fig. 10 | `geodist/configs/geodist_cfm_edm.yaml` | [G](#g-cfm-edm-on-geometry-distributions) |
| Joint prediction on RigNet, CFM-DDIM | Table 3a, Fig. 9, Fig. 11 | `pdt/configs/rignet_cfm_ddim.yaml` | [H](#h-joint-prediction) |
| SDF from 64 surface points, x1-FM | Table 3b, Fig. 7 | `sdf/configs/shapenet_sdf_x1fm.yaml` | [I](#i-sdf-generation) |
| Image-to-sketch, CFM-DDIM | Table 3c, Fig. 4 | `sketch/configs/controlsketch_{cat,fish,rabbit}_cfm.txt` | [J](#j-sketch-generation) |

#### A. CFM-DDIM on CelebA-HQ

```bash
python image/train.py --config image/configs/celebahq_latent_dit_cfm_ddim.yaml --data data/celebahq256_latents.pt --out runs/cfm_ddim
python image/generate.py --config image/configs/celebahq_latent_dit_cfm_ddim.yaml --ckpt runs/cfm_ddim/epoch_400000.pt --steps 1 --num 50000 --out runs/cfm_ddim/gen_1
python image/fid.py --real data/celebahq256/all --fake runs/cfm_ddim/gen_1
```

`--steps 4` and `--steps 128` give the other columns; `epoch_100000.pt` is the "Scratch" entry of Table 1b.

#### B. Self-distillation

```bash
python image/train.py --config image/configs/celebahq_latent_dit_ddim.yaml --data data/celebahq256_latents.pt --out runs/ddim --set train.max_steps=50000
python image/train.py --config image/configs/celebahq_latent_dit_cfm_ddim_selfdistill.yaml --data data/celebahq256_latents.pt --out runs/selfdistill --init-from runs/ddim/epoch_50000.pt
python image/generate.py --config image/configs/celebahq_latent_dit_cfm_ddim_selfdistill.yaml --ckpt runs/selfdistill/epoch_100000.pt --steps 1 --num 50000 --out runs/selfdistill/gen_1
python image/fid.py --real data/celebahq256/all --fake runs/selfdistill/gen_1
```

#### C. Without mixing

```bash
python image/train.py --config image/configs/celebahq_latent_dit_cfm_ddim_no_mixing.yaml --data data/celebahq256_latents.pt --out runs/no_mixing
python image/generate.py --config image/configs/celebahq_latent_dit_cfm_ddim_no_mixing.yaml --ckpt runs/no_mixing/epoch_100000.pt --steps 1 --num 50000 --out runs/no_mixing/gen_1
python image/fid.py --real data/celebahq256/all --fake runs/no_mixing/gen_1
```

#### D. Learning-rate study

```bash
python image/train.py --config image/configs/celebahq_latent_dit_cfm_ddim_bs32.yaml --data data/celebahq256_latents.pt --out runs/lr_ddim_1e-5 --set train.learning_rate=1e-5
python image/train.py --config image/configs/celebahq_latent_dit_ufm_bs32.yaml --data data/celebahq256_latents.pt --out runs/lr_ufm_1e-4 --set train.learning_rate=1e-4
```

The training loss is written to `<run>/training_log.txt`; the rates of the figure are 1e-4, 3e-5 and 1e-5.

#### E. Pixel-space x1-FM

```bash
python image/train.py --config image/configs/celebahq_pixel_jit_x1fm_stage1.yaml --data data/celebahq256 --out runs/jit_stage1
python image/train.py --config image/configs/celebahq_pixel_jit_x1fm_stage2.yaml --data data/celebahq256 --out runs/jit_stage2 --init-from runs/jit_stage1/epoch_105000.pt
python image/generate.py --config image/configs/celebahq_pixel_jit_x1fm_stage2.yaml --ckpt runs/jit_stage2/epoch_400000.pt --steps 1 --num 64 --out runs/jit_stage2/gen_1
```

For the discrete (JVP-free) form of the loss, replace `..._stage2.yaml` by `image/configs/celebahq_pixel_jit_x1fm_discrete.yaml`.

#### F. Geometry Distribution baseline

```bash
python geodist/train.py --config geodist/configs/geodist_edm.yaml --data_path data/shapes/lamp_normalized.obj --output_dir runs/geo_edm --log_dir runs/geo_edm
python geodist/sample.py --pth runs/geo_edm/checkpoint-999.pth --num-steps 60 --N 1000000 --output runs/geo_edm/samples_60
python geodist/eval.py --ply runs/geo_edm/samples_60/sample.ply --reference data/shapes/lamp_normalized.obj --scale data/shapes/lamp_scale.npy
```

#### G. CFM-EDM on geometry distributions

```bash
python geodist/train.py --config geodist/configs/geodist_cfm_edm.yaml --data_path data/shapes/lamp_normalized.obj --output_dir runs/geo_cfm_edm --log_dir runs/geo_cfm_edm
python geodist/sample_cfm.py --pth runs/geo_cfm_edm/checkpoint-999.pth --num-steps 6 --N 1000000 --output runs/geo_cfm_edm/samples_6
python geodist/eval.py --ply runs/geo_cfm_edm/samples_6/sample.ply --reference data/shapes/lamp_normalized.obj --scale data/shapes/lamp_scale.npy
```

`--num-steps 60`, `6` and `3` give the columns of Table 2 (Chamfer distance).

#### H. Joint prediction

```bash
cd pdt
python train.py --config configs/rignet_cfm_ddim.yaml --dataroot ../data --model_dir ../runs/pdt
python infer.py --config configs/rignet_cfm_ddim.yaml --dataroot ../data --model_dir ../runs/pdt --experiment_name rignet_cfm_ddim_step5 --model ../runs/pdt/rignet_cfm_ddim/epoch_3749.pth --bs 1 --num_steps 5
python cal_metric.py --samples ../runs/pdt/rignet_cfm_ddim_step5/syn_firstx
```

`--num_steps 10` and `50` give the other rows of Table 3a.

#### I. SDF generation

```bash
python sdf/train.py --config sdf/configs/shapenet_sdf_x1fm.yaml --split-root data/shapenet/lists --sdf-root data/shapenet/npz --out runs/sdf
python sdf/eval.py boundary --config sdf/configs/shapenet_sdf_x1fm.yaml --ckpt runs/sdf/latest.pt --split-root data/shapenet/lists --sdf-root data/shapenet/npz --steps 4
python sdf/sample.py --config sdf/configs/shapenet_sdf_x1fm.yaml --ckpt runs/sdf/latest.pt --split-root data/shapenet/lists --sdf-root data/shapenet/npz --steps 4 --out runs/sdf/samples_4
python sdf/eval.py chamfer --samples runs/sdf/samples_4
```

`eval.py boundary` prints the boundary loss, `eval.py chamfer` the Chamfer distance and F-score of Table 3b; `--steps 10` gives the other row.

#### J. Sketch generation

```bash
cd sketch
python train.py @configs/controlsketch_cat_cfm.txt --save_dir ../runs/sketch_cat
python metric.py @configs/controlsketch_cat_cfm.txt --save_dir ../runs/sketch_cat --input_dir controlsketch_data/validation --data_folder cat --cache_name cat_data.pt --output_dir ../runs/sketch_cat/eval --checkpoint ../runs/sketch_cat/seed20_lr5e-05_bs32_T50/ckpt50000.pt --steps 1
```

`metric.py` prints MS-SSIM and DreamSim; `--steps 4` gives the 4-step row. It reads the validation
cache `controlsketch_data/validation/cat_data.pt`, which the data loader of `train.py` writes for
`--train_data_dir controlsketch_data/validation/cat --cache_path_dir controlsketch_data/validation --data_name cat_data`.
`configs/controlsketch_fish_cfm.txt` and `..._rabbit_cfm.txt` are the other classes, and
`--method swiftsketch` trains the multi-step baseline with the same network.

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

This code builds on the following projects; their licences apply to the adapted files.

- `image/`: [DiT](https://github.com/facebookresearch/DiT), [JiT](https://github.com/LTH14/JiT), [SiT](https://github.com/willisma/SiT), [LightningDiT](https://github.com/hustvl/LightningDiT); EMA from [flow_matching](https://github.com/facebookresearch/flow_matching).
- `geodist/`: [Geometry Distribution](https://github.com/1zb/GeomDist), [EDM](https://github.com/NVlabs/edm), training utilities from [MAE](https://github.com/facebookresearch/mae).
- `pdt/`: [PDT](https://github.com/shanemankiw/PDT) (MIT, `pdt/LICENSE`), [PVCNN](https://github.com/mit-han-lab/pvcnn), [DiT-3D](https://github.com/DiT-3D/DiT-3D).
- `sdf/`: [Functional Diffusion](https://github.com/1zb/functional-diffusion), [3DShape2VecSet](https://github.com/1zb/3DShape2VecSet).
- `sketch/`: [SwiftSketch](https://github.com/swiftsketch/SwiftSketch), [guided-diffusion](https://github.com/openai/guided-diffusion).
