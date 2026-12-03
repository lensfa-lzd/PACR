# PACR

**Physics-Aware Constraint Regularization for Bridging the Planning-to-Execution Gap in End-to-End Autonomous Driving**

PACR penalizes predicted trajectories whose physical demands exceed the capabilities of the vehicle and road. This repository provides the differentiable PyTorch loss and a DiffAD Flow Matching (FM) model with two complete Bench2Drive Stage 2 training recipes.

[Paper (arXiv:2612.03194)](https://arxiv.org/abs/2612.03194) · [Project page](https://lensfa-lzd.github.io/PACR/) · [Bench2Drive-PACR closed-loop benchmark](https://github.com/lensfa-lzd/Bench2Drive-PACR)

## Use PACR with a planner

Install from the repository root in an environment with Python 3.8+ and PyTorch 2.4.1+. The loss runs on CPU or GPU.

```bash
python -m pip install .
```

Pass future ego-frame positions in meters, with shape `[..., P, 2]` and at least four equally spaced points. Omit the current pose. The result contains one loss per trajectory, preserving all leading dimensions. The defaults use the passenger vehicle on a dry road, with the first point at 0.5 s and 0.5 s between points.

```python
import torch
from pacr import pacr_loss

t = torch.arange(1, 7, dtype=torch.float32) * 0.5
xy = torch.stack((5 * t, torch.sin(torch.pi * t)), dim=-1).requires_grad_()
regularizer = pacr_loss(xy, vehicle="passenger", road="dry", first_t=0.5, dt=0.5)
regularizer.mean().backward()
```

## What PACR adds to DiffAD

The loss samples a differentiable trajectory spline, measures friction, jerk, steering angle and steering rate against the effective envelope, and averages the squared excess over time. DiffAD applies the loss to the six future waypoints from its planning head and averages over trajectories with a valid mask at every waypoint. The regularization weight is 1.0. The original FM and trajectory MSE terms stay active in both recipes. See the [loss implementation](src/pacr/loss.py), [trajectory selection](models/diffad/planning_loss.py), [planning head](models/diffad/model/dit_modules/postprocess_net.py) and [training objective](models/diffad/model/fm_diffad.py).

## Repository layout

```text
src/pacr/                        Installable loss, trajectory spline, physical demand and supply
models/diffad/
  model/                         FM planner, perception modules and planning head
  diffusion/                     Flow Matching training and sampling
  ops/bevformer/                 Multi-scale deformable attention CUDA extension
  util/                          Configuration, distributed training and tensor utilities
  train.py                       Stage 2 torchrun entry point
  trainer.py                     Image-based training, optimization and checkpointing
  checkpoint.py                  Perception initialization and strict inference loading
  planning_loss.py               DiffAD waypoint slicing and valid-trajectory reduction
  requirements.txt               Python dependencies for DiffAD
configs/diffad/
  stage2_fm.yaml                 Baseline training
  stage2_fm_pacr.yaml            Training with PACR
  carla_fm.yaml                  Shared four-step FM inference configuration
tests/                           Loss, checkpoint and Stage 2 acceptance tests
pyproject.toml                   Core package and test dependencies
LICENSE                          Apache License 2.0 for original PACR code
THIRD_PARTY_NOTICES.md           Third-party sources, changes and licenses
```

## Set up DiffAD

Run the commands from the PACR repository root. The reference platform is Ubuntu 22.04 x86_64, Python 3.8.20, PyTorch 2.4.1+cu118, torchvision 0.19.1+cu118, CUDA Toolkit 11.8 (nvcc 11.8.89) and GCC/G++ 11.4. A CUDA-capable GPU and a matching NVIDIA driver are required to build and run the attention extension.

```bash
conda create -n pacr-diffad python=3.8.20 -y
conda activate pacr-diffad
python -m pip install pip==24.3.1 setuptools==75.3.0 wheel==0.45.1
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r models/diffad/requirements.txt
python -m pip install '.[test]'
python -m pip check
nvcc --version
python -m pip install --no-build-isolation ./models/diffad/ops/bevformer
```

Set `CUDA_HOME` to the CUDA 11.8 toolkit prefix if it is installed outside the system default. Build on the target GPU or set `TORCH_CUDA_ARCH_LIST` to its compute capability (e.g. `8.6` for RTX 3090).

The model and trainer live in this repository. Training reads the separately distributed DiffAD dataset pipeline and mmdet utilities at a pinned revision. Obtain those directories once and set the import path in each new shell:

```bash
git clone --filter=blob:none --no-checkout https://github.com/kudan-filip/DiffAD.git dependencies/diffad-data
git -C dependencies/diffad-data sparse-checkout set dataset mmdet data/splits
git -C dependencies/diffad-data checkout --detach 816c4f13e37659802d16602a24edeecb84096130
export PYTHONPATH="$PWD/dependencies/diffad-data${PYTHONPATH:+:$PYTHONPATH}"
```

### Training inputs

Arrange the six-camera route data, annotations and map files in the following layout. The YAML files contain the paths relative to the repository root.

```text
data/bench2drive/v1/<route>/      Bench2Drive routes, including camera frames and annotations
data/bench2drive/maps/            Town*_HD_map.npz files
data/infos/                       b2d_infos_train.pkl, b2d_infos_val.pkl, b2d_map_infos.pkl
ckpts/sd-vae-ft-mse/              VAE config.json and diffusion weights
```

Follow the upstream dataset instructions for the B2D data and download the VAE snapshot to the configured directory. [Bench2Drive dataset](https://github.com/Thinklab-SJTU/Bench2Drive#dataset) · [Bench2Drive maps](https://huggingface.co/datasets/rethinklab/Bench2Drive-Map) · [VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse)

To generate the infos for the standard split, make the data available to the pinned preprocessing script. With raw data already under `data/bench2drive/`, run once:

```bash
mkdir -p data/infos
ln -s "$PWD/data/bench2drive" dependencies/diffad-data/data/bench2drive
ln -s "$PWD/data/infos" dependencies/diffad-data/data/infos
(cd dependencies/diffad-data/mmdet/datasets && python prepare_B2D.py)
```

Set `PERCEPTION_CKPT` to a local DiffAD checkpoint containing the Backbone, Neck and ViewTransformation state dictionaries under `model`. A complete FM checkpoint also works. The loader copies and freezes these perception modules. Temporal, ActionProp, PostProcessNet and LDM start a fresh optimization run. The loader checks the requested perception keys and shapes. [Compatible DiffAD input checkpoint](https://huggingface.co/want95/DiffAD/blob/main/b2d_fm_50k.pt)

### Train

Set the local path and choose one recipe. Replace `1` with the number of GPUs on the host for distributed training.

```bash
export PERCEPTION_CKPT=/path/to/diffad-perception-or-fm.pt

# DiffAD
torchrun --standalone --nproc_per_node=1 models/diffad/train.py \
  --config configs/diffad/stage2_fm.yaml --diffusion_type fm --ckpt "$PERCEPTION_CKPT"

# DiffAD + PACR
torchrun --standalone --nproc_per_node=1 models/diffad/train.py \
  --config configs/diffad/stage2_fm_pacr.yaml --diffusion_type fm --ckpt "$PERCEPTION_CKPT"
```

Training writes the effective configuration, logs, TensorBoard events and `step_*.pt` checkpoints under `work_dirs/stage2_fm/` or `work_dirs/stage2_fm_pacr/`. Each log records FM loss, trajectory MSE and total loss. The PACR recipe also logs the weighted `pacr_loss`.

## Model weights

| Checkpoint | Inference configuration | Download | SHA-256 |
|---|---|---|---|
| DiffAD | [carla_fm.yaml](configs/diffad/carla_fm.yaml) | [diffad-fm.pt](https://huggingface.co/lensfa/PACR/resolve/f93e114e40f3a6581cfb979064fb8a7ed0c3fc1d/DiffAD/diffad-fm.pt) | `c81a62b373a490e996b84aa80532c0828bc6c9c421a3f15ae9ba718d54f6fc3d` |
| DiffAD + PACR | [carla_fm.yaml](configs/diffad/carla_fm.yaml) | [diffad-fm-pacr.pt](https://huggingface.co/lensfa/PACR/resolve/f93e114e40f3a6581cfb979064fb8a7ed0c3fc1d/DiffAD/diffad-fm-pacr.pt) | `e8c6253ffdb3b3079f13599dc90778211662fb03deddb49d76cc4a7adfb655af` |

Both checkpoints are released under the [Apache License 2.0](https://huggingface.co/lensfa/PACR/blob/f93e114e40f3a6581cfb979064fb8a7ed0c3fc1d/DiffAD/LICENSE) and contain a `model` state dictionary for four-step FM sampling. For closed-loop evaluation, use the matching configuration with [Bench2Drive-PACR](https://github.com/lensfa-lzd/Bench2Drive-PACR).

## Verification

Install the test extra and run `python -m pytest -q tests/test_pacr_loss.py` for the independent CPU checks. In the DiffAD environment, `python -m pytest -q` also checks trajectory masking and checkpoint loading.

For a real GPU optimization step, set `PACR_STAGE2_CONFIGS` to the directory with both data-ready Stage 2 recipe files and `PACR_PERCEPTION_CKPT` to the initialization checkpoint. Run:

```bash
python -m pytest -q -s tests/test_diffad_stage2.py -k real_stage2_step
```

## Citation

```bibtex
@misc{liang2026pacr,
  title         = {{PACR}: Physics-Aware Constraint Regularization for Bridging
                   the Planning-to-Execution Gap in End-to-End Autonomous Driving},
  author        = {Liang, Zhuding and Yan, Tianyi and Gui, Xingtai and Wang, Jikai
                   and Gong, Jiahao and Tan, Feiyang and Xu, Cheng-zhong and Shen, Jianbing},
  year          = {2026},
  eprint        = {2612.03194},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.03194}
}
```

## License

Original PACR code, including the standalone Python package in `src/pacr/`, is licensed under the [Apache License 2.0](LICENSE). The integrated DiffAD code and its third-party components carry their respective upstream terms. See the [third-party notices](THIRD_PARTY_NOTICES.md).
