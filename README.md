# A Few-Step Generative Model on Cumulative Flow Maps

Official code for **A Few-Step Generative Model on Cumulative Flow Maps** (ACM Transactions on Graphics, 2026)
by Zhiqi Li\*, Duowen Chen\*, Yuchen Sun\* and Bo Zhu (\* equal contribution).

[Paper](https://arxiv.org/abs/2605.03623) · [DOI](https://doi.org/10.1145/3811380)

A cumulative flow map (CFM) network `D(x_t, t, r)` predicts the endpoint of the transport from
time `t` to time `r`. It is trained with one loss (Eq. 7 of the paper) whose coefficients are
instantiated for a given base model (DDIM, EDM, x1-prediction and u-prediction flow matching), and
it samples in one or a few steps. This repository contains the training and evaluation code of the
image experiment (`image/`) and the geometry-distribution experiment (`geodist/`).

## Install

Tested with Python 3.10, PyTorch 2.11.0 and CUDA 12.8.

```bash
git clone https://github.com/ZhiqiLi-CG/Cumulative_Flow_Map.git && cd Cumulative_Flow_Map
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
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

## Experiments

| Experiment | Paper | Config | Checkpoint |
|---|---|---|---|
| CFM-DDIM from scratch, latent DiT-B/2, CelebA-HQ 256 | Table 1b "Scratch" | `image/configs/celebahq_latent_dit_cfm_ddim.yaml` | `epoch_100000.pt` |
| CFM-EDM | Table 2 "EDM (Ours)", Fig. 3, Fig. 10 | `geodist/configs/geodist_cfm_edm.yaml` | `checkpoint-700.pth` |
| CFM with x1-prediction flow matching | Table 2 "x1-pred FM" | `geodist/configs/geodist_cfm_x1fm.yaml` | `checkpoint-100.pth` |
| CFM with u-prediction flow matching | Table 2 "u-pred FM" | `geodist/configs/geodist_cfm_ufm.yaml` | `checkpoint-100.pth` |

Training resumes from the latest checkpoint in the run folder.

### CFM-DDIM on CelebA-HQ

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
- `geodist/`: [Geometry Distribution](https://github.com/1zb/GeomDist), [EDM](https://github.com/NVlabs/edm), training utilities from [MAE](https://github.com/facebookresearch/mae); EMA from [flow_matching](https://github.com/facebookresearch/flow_matching).
