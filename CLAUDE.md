# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What it is

SteeredMarigold (Gregorek and Nalpantidis, ICRA 2025): depth completion without training. The Marigold
monocular depth estimator (a latent diffusion model) is steered, after every denoising step, towards the
sparse metric depth points that are known. The code here evaluates it on the NYUv2 labelled test set.

## Run

- `validate_marigold`: Marigold without steering, scale and shift fitted to the depth points.
- `validate_steeredmarigold_incomplete`: points erased in the central 408x248 area (Table II).
- `validate_steeredmarigold_uniform`: points over the whole image, steering factors 0.1 to 0.4 (Table I).

They need `DATASETS_DIR` (with `nyu-v2/nyu_depth_v2_labeled.mat`) and `MODELS_DIR` (results). They load the VAE,
text encoder and scheduler from `stabilityai/stable-diffusion-2`, which is no longer on Hugging Face; the
same files are in `prs-eth/marigold-depth-v1-0`, so pass that as `--pretrained-model-name-or-path`.

## Architecture (`steeredmarigold/`)

- `validate_marigold.py`, `validate_steeredmarigold.py`: main loops. `SteeredDDPMScheduler.step` holds the
  method: decode the estimate of the clean sample, build the steering image, encode it, shift the sample (Eq. 11).
- `steering.py`: the steering image. Linear interpolation over the depth points and random points further away
  than `--neighborhood`, once with the known depth and once with the estimate; the difference is added.
- `preprocessing.py`: crop to 608x448, sample 5 % of the pixels, erase the central area.
- `evaluate.py`, `utils.py`: least-squares scale and shift, then REL, RMSE, MAE, delta.
- Preprocessing, dataset class and evaluation function are chosen by name on the command line.

## Docker

- `Dockerfile`: Python 3.10, PyTorch 2.1.2 (CUDA 12.1). `docker/fetch_data.sh <data>` downloads data and weights (7.5 GB).
- `docker/run_demo.py`: takes the commands from the shell scripts, runs them on a fixed subset, compares with the paper.
- `docker/replication_hooks.py`: dataset class with a seed per image, evaluation of all areas from one prediction.
- An NVIDIA GPU is required (`steering.to("cuda")`); about 6.5 GiB per process, about 20 s per image with two processes.
