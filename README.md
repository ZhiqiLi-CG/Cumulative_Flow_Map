# A Few-Step Generative Model on Cumulative Flow Maps

Zhiqi Li\*, Duowen Chen\*, Yuchen Sun\*, Bo Zhu (\* equal contribution)

ACM Transactions on Graphics 45(4), July 2026 &nbsp;|&nbsp; [arXiv:2605.03623](https://arxiv.org/abs/2605.03623) &nbsp;|&nbsp; doi:10.1145/3811380

A cumulative flow map (CFM) network `D(x_t, t, r)` predicts the endpoint of the transport from
time `t` to time `r`. It is trained with one loss (Eq. 7 of the paper) whose coefficients are
instantiated for a given base model: DDIM, EDM, x1-prediction flow matching and u-prediction flow
matching. The same network then samples in one or a few steps.

This repository contains the training and evaluation code of the experiments in the paper, one
folder per task:

| folder | task | paper |
|---|---|---|
| `image/` | CelebA-HQ 256, latent DiT-B/2 (CFM-DDIM, u-FM) and pixel JiT-B/16 (x1-FM) | Table 1a, Table 1b, Fig. 8, Fig. 12, Supplement B.1 |
| `geodist/` | Geometry Distribution, EDM | Table 2, Fig. 3, Fig. 10 |
| `pdt/` | joint prediction on RigNet (PDT architecture), CFM-DDIM | Table 3a, Fig. 9, Fig. 11 |
| `sdf/` | SDF generation from 64 surface points on ShapeNet, x1-FM | Table 3b, Fig. 7 |
| `sketch/` | image-to-sketch on ControlSketch (SwiftSketch architecture), CFM-DDIM | Table 3c, Fig. 4 |
| `tests/` | equivalence checks against the original research code | |

Where the loss lives:

| instantiation | file |
|---|---|
| DDIM (images) | `image/cfm_image/models/dit_ddim.py::forward_ddim_mean` |
| u-prediction FM (images) | `image/cfm_image/models/dit_u.py` |
| x1-prediction FM (pixel images) | `image/cfm_image/models/jit_x1.py::forward_fm_mean` |
| EDM (point distributions) | `geodist/models_cfm_edm.py::EDMLoss` |
| DDIM (joints) | `pdt/diffusions/points_diffusion_mean.py::p_losses` |
| x1-prediction FM (functions) | `sdf/cfm_sdf/model.py::NetworkCondition.forward` |
| DDIM (sketches) | `sketch/model.py::OneStepSketch.forward` |

## Install

```bash
python -m venv venv && source venv/bin/activate
pip install torch torchvision          # the build matching your CUDA version
pip install -r requirements.txt
```

The code was run with Python 3.10 and PyTorch 2.11 (CUDA 12.8). `pdt/` and `sketch/` need extra
packages, listed in their sections.

## Images (`image/`)

**Data.** CelebA-HQ at 256x256 as a folder of 30,000 images inside one class folder
(`<celeba>/all/*.png`). The latent models train on VAE latents, encoded once:

```bash
cd image
python prepare_latents.py --images <celeba>/all --out <latents.pt> --vae stabilityai/sd-vae-ft-mse
```

**Train / evaluate.** Every experiment is one config; `--set key=value` overrides single entries.
Runs resume from `<run>/latest.pt`.

```bash
# Table 1a, Fig. 8: CFM-DDIM (its 100K checkpoint is the 'Scratch' entry of Table 1b)
python train.py --config configs/celebahq_latent_dit_cfm_ddim.yaml --data <latents.pt> --out <run>
python generate.py --config configs/celebahq_latent_dit_cfm_ddim.yaml --ckpt <run>/epoch_400000.pt --steps 1 --num 50000 --out <gen>
python fid.py --real <celeba>/all --fake <gen>          # --steps 4 and --steps 128 for the other columns
```

| config | experiment |
|---|---|
| `celebahq_latent_dit_cfm_ddim` | Table 1a CFM-DDIM (400K iterations, batch 64); Table 1b 'Scratch' at 100K |
| `celebahq_latent_dit_ddim` | plain DDIM training with the same network (`mean: false`), 50K iterations: the starting point of the self-distillation ablation |
| `celebahq_latent_dit_cfm_ddim_selfdistill` | Table 1b 'Self-distill': CFM-DDIM initialised with `--init-from <ddim run>/epoch_50000.pt` |
| `celebahq_latent_dit_cfm_ddim_no_mixing` | Table 1b 'w/o mixing': no `r = t` samples (`flow_ratio: 0`) |
| `celebahq_latent_dit_cfm_ddim_bs32`, `celebahq_latent_dit_ufm_bs32` | Fig. 12 learning-rate study (batch 32); set the rate with `--set train.learning_rate=...` |
| `celebahq_pixel_jit_x1fm_stage1`, `..._stage2` | Supplement B.1, pixel-space x1-FM on JiT-B/16: stage 1 trains with `r = t`, stage 2 continues with the CFM loss (`--init-from`); `--data <celeba>` |

Sampling schedules are documented at the top of `generate.py`.

## Geometry Distribution (`geodist/`)

**Data.** A mesh (`.obj`); the paper's shapes are those of Geometry Distribution
(e.g. the `Zbalpha/shapes` dataset on Hugging Face). Normalise it once:

```bash
cd geodist
python normalize.py --path <shape>.obj --output <shape>_normalized.obj --scale <shape>_scale.npy
```

**Train / evaluate.**

```bash
# Table 2 row 'GeoDist' (baseline EDM)
python train.py --config configs/geodist_edm.yaml --data_path <shape>_normalized.obj --output_dir <run> --log_dir <run>
python sample.py --pth <run>/checkpoint-999.pth --num-steps 60 --output <samples> --N 1000000
python eval.py --ply <samples>/sample.ply --reference <shape>_normalized.obj --scale <shape>_scale.npy

# Table 2 row 'EDM (Ours)' (CFM-EDM)
python train.py --config configs/geodist_cfm_edm.yaml --data_path <shape>_normalized.obj --output_dir <run> --log_dir <run>
python sample_cfm.py --pth <run>/checkpoint-999.pth --num-steps 6 --output <samples> --N 1000000
python eval.py --ply <samples>/sample.ply --reference <shape>_normalized.obj --scale <shape>_scale.npy
```

`sample_cfm.py` is new in this repository: the research code has the CFM-EDM training loss but no
sampler for its network. See "Reproduction status" for what this means for Table 2.

## Joint prediction (`pdt/`)

Built on [PDT](https://github.com/shanemankiw/PDT) (MIT licence, `pdt/LICENSE`). Extra
packages: `torch_geometric`, `torch_cluster`, `omegaconf`, `networkx`, `open3d`; the PVCNN CUDA
operators in `pdt/modules/functional` are compiled on first import and need a CUDA compiler (`nvcc`).

**Data.** The processed RigNet data of PDT (link in the PDT repository), placed as
`<dataroot>/RigNet/{train,test}_final_rot90.pkl`.

```bash
cd pdt
python train.py --config configs/rignet_cfm_ddim.yaml --dataroot <dataroot> --model_dir <ckpt_dir>
python infer.py --config configs/rignet_cfm_ddim.yaml --dataroot <dataroot> --model_dir <ckpt_dir> \
    --experiment_name rignet_cfm_ddim_step5 --model <ckpt_dir>/rignet_cfm_ddim/epoch_<N>.pth --bs 1 --num_steps 5
python cal_metric.py --samples <ckpt_dir>/rignet_cfm_ddim_step5/syn_firstx     # Table 3a; --num_steps 10 / 50 for the other rows
```

## SDF generation (`sdf/`)

Architecture of [Functional Diffusion](https://github.com/1zb/functional-diffusion).

**Data.** ShapeNet SDF samples in the layout described at the top of `sdf/cfm_sdf/dataset.py`
(one `.npz` per shape with volume / near-surface SDF samples and surface points, and the split
lists of 3DShape2VecSet). The preprocessing that produces these files is not part of this code.

```bash
cd sdf
python train.py --config configs/shapenet_sdf_x1fm.yaml --split-root <lists> --sdf-root <npz> --out <run>
python eval.py boundary --config configs/shapenet_sdf_x1fm.yaml --ckpt <run>/latest.pt --split-root <lists> --sdf-root <npz> --steps 4
python sample.py --config configs/shapenet_sdf_x1fm.yaml --ckpt <run>/latest.pt --split-root <lists> --sdf-root <npz> --steps 4 --out <samples>
python eval.py chamfer --samples <samples>            # Chamfer distance and F-score of Table 3b
```

## Sketch generation (`sketch/`)

Built on [SwiftSketch](https://github.com/swiftsketch/SwiftSketch). Extra packages:
[`pydiffvg`](https://github.com/BachiLi/diffvg), OpenAI [`clip`](https://github.com/openai/CLIP),
`svgpathtools`, `lpips`, `transformers`, `dreamsim`, `opencv-python`.

**Data.** The ControlSketch dataset of SwiftSketch (`controlsketch_data/{train,validation}/<class>`),
and the SwiftSketch refinement network for evaluation.

```bash
cd sketch
python train.py @configs/controlsketch_cat_cfm.txt --save_dir <run>          # also: fish, rabbit; 50K iterations
python metric.py --input_dir <eval_dir> --data_folder val_cat --cache_name val_cat_data.pt \
    --output_dir <out> --checkpoint <run>/.../ckpt50000.pt --steps 1 --refine_model_path <refine.pt>   # Table 3c; --steps 4
```

`--method swiftsketch` trains the multi-step baseline with the same network; the 4-step sampler
`sample_cfm` in `metric.py` is new in this repository (the research code has the 1-step one).

## Equivalence with the research code

The scripts in `tests/` run the original research code and this repository side by side (same
seed, same initial weights, same batches) and compare the training loss over three optimiser
steps and the sampler outputs for fixed weights and noise. They take the path of a checkout of
the original code:

```bash
python tests/equivalence_image.py   --orig-dit <DiT branch> --orig-jit <JiT_new branch>
python tests/equivalence_geodist.py --orig <geodist branch>
python tests/equivalence_sdf.py     --orig <3D_real branch>/3D
python tests/equivalence_pdt.py     --orig <pdt branch>
python tests/equivalence_sketch.py  --orig <sketch branch>/one_step_sketch
```

Measured on one GPU (three optimiser steps; samplers with fixed weights and noise):

| part | training loss, max abs. difference | sampler output, max abs. difference |
|---|---|---|
| image, CFM-DDIM (DiT-B/2) | 3.8e-6 (loss values 92.2, 49.0, 29.9) | 8.3e-7 (1 / 2 / 4-step, 1000-step, one-step) |
| image, u-FM (DiT-B/2) | 0 | 7.2e-7 |
| image, x1-FM (JiT-B/16) | 0 | 0 |
| geodist, EDM baseline | 0 | 0 (Heun, 6 steps) |
| geodist, CFM-EDM | 0 | (no sampler in the research code) |
| sdf, x1-FM | 0 | 0 (1-step and 4-step; boundary / Eikonal sums identical) |
| pdt, CFM-DDIM | 1.4e-6 (two runs of the research code differ by 2.9e-6) | 2.9e-5 (two runs of the research code: 4.0e-5) |
| sketch, CFM-DDIM | 0 | 0 (DDIM and one-step) |

For `pdt` the PVCNN CUDA operators are not bit-reproducible, so the difference is reported next
to that of two runs of the research code. For `sketch` the rasteriser and LPIPS network of the
auxiliary perceptual term are replaced by the same stand-ins on both sides.

## Reproduction status

Runs made with this repository (CelebA-HQ 256; the public `lamp` shape for Table 2). "smoke" means
the pipeline was executed end to end for a few hundred iterations only; it is not a reproduction.

| experiment | paper | this repository | status |
|---|---|---|---|
| Table 1a, CFM-DDIM FID-50k (128 / 4 / 1 steps) | 19.2 / 17.5 / 24.9 | pending | training in progress |
| Table 1b at 100K (128 / 4 / 1 steps): scratch | 27.0 / 36.6 / 46.9 | pending | training in progress |
| Table 1b: self-distillation | 17.4 / 35.1 / 42.7 | pending | training in progress (50K DDIM stage first) |
| Table 1b: w/o mixing | 572.3 / 572.3 / 572.3 | pending | training in progress |
| Fig. 12, learning-rate study | - | - | smoke only (u-FM, 600 iterations) |
| Supplement B.1, pixel x1-FM (JiT-B/16) | - | - | smoke only (stage 1, 300 iterations) |
| Table 2, Chamfer at 60 / 6 / 3 steps: GeoDist | 0.017 / 0.119 / 50.153 | pending | training in progress |
| Table 2: CFM-EDM | 0.017 / 0.018 / 0.018 | pending | training in progress |
| Table 3a, PDT | see paper | - | not run: dataset not obtained; one training step executed in the equivalence test |
| Table 3b, SDF | see paper | - | smoke on synthetic shapes only: dataset not obtained |
| Table 3c, sketch | see paper | - | not run: dataset and rasteriser not set up |

Differences from the paper text that are visible in the code:

- **Mixing ratio.** The image configs train a fraction 0.75 of each batch with `r = t`
  (`flow_ratio`), the value in the research code; the paper states 0.5 as the default.
- **Image learning rate / schedule.** The research code changed the learning rate by hand during
  training; the configs use a constant 1e-5 for CFM-DDIM (the best DDIM rate in Fig. 12).
- **Table 2.** The research code contains the GeoDist baseline and a CFM-EDM loss in a discrete
  (finite-difference) form, without a sampler for the CFM-EDM network and without the
  x1-FM / u-FM variants of that table. In the committed CFM-EDM loss the finite-difference
  factor `max(sigma_r - sigma_s, 0)` is zero for every sampled pair (`r <= t < s`), so the
  regression target reduces to the clean sample; `tests/equivalence_geodist.py` prints the
  fraction of pairs for which the term is active (0). The loss is kept as committed.
- **128-step FID** of Table 1a: the research code has 1 / 2 / 4-step schedules and the 1000-step
  sampler; `generate.py --steps 128` uses 128 uniformly spaced DDIM steps.
- **Fig. 6 (2D toy example):** no code for it exists in the research repositories, and none is
  included here.
- **Sketch:** the committed training loop was toggled to the SwiftSketch baseline; `--method cfm`
  restores the CFM lines that were commented out.
- **SDF / PDT:** learning rates were lowered by hand between restarts of the released runs; the
  configs hold the starting values.
- **Memory.** With PyTorch 2.11 the SDF config (batch 8) did not fit an 80 GB GPU, and the PDT
  config (batch 16) did not fit a 95 GB GPU in our runs. Smaller batches can be set from the
  command line (PDT: `--bs 4 --grad_accum 4`); the SDF smoke run used batch 4.

Cost measured on one H100 (image) or one RTX PRO 6000 (geometry): CFM-DDIM 2.1 it/s at batch 64,
about 52 h for 400K iterations; GeoDist / CFM-EDM about 0.6 s per iteration, 512 iterations per
epoch, 1000 epochs.

## Third-party code

- `image/cfm_image/models`: DiT (Meta Platforms), JiT / SiT / Lightning-DiT model code; EMA from Meta's flow-matching code.
- `geodist/`: [Geometry Distribution](https://github.com/1zb/GeomDist) and the EDM network / sampler (NVIDIA); training utilities from MAE.
- `pdt/`: [PDT](https://github.com/shanemankiw/PDT) (MIT, `pdt/LICENSE`), PVCNN operators, DiT-3D.
- `sdf/`: [Functional Diffusion](https://github.com/1zb/functional-diffusion).
- `sketch/`: [SwiftSketch](https://github.com/swiftsketch/SwiftSketch), guided-diffusion (OpenAI).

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
