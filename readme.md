<div align="center">

# BRAID: Bidirectional Robust Adaptive Initialization of Low-Rank Directions

**Official PyTorch Implementation (WACV Accepted)**

[![Paper](https://img.shields.io/badge/Paper-WACV-b31b1b.svg)](camera_ready/WACV_2027____3794%20%281%29.pdf)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg?logo=docker&logoColor=white)](https://docs.docker.com/compose/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

[**[Paper]**](camera_ready/WACV_2027____3794%20%281%29.pdf) | [**[Supplementary]**](manuscripts/supplementary.pdf) | [**[BibTeX]**](#-citation)

</div>

---

## 📌 Overview

Low-Rank Adaptation (LoRA) has emerged as a widely studied parameter-efficient approach for class-incremental learning (CIL), enabling continual adaptation of pretrained models through compact low-rank updates. While existing LoRA-based continual learning methods primarily characterize task-relevant adaptation directions using forward activation information, the complementary role of backward loss-sensitivity signals in guiding subspace selection remains largely underexplored.

We propose **BRAID** (**B**idirectional **R**obust **A**daptive **I**nitialization of Low-Rank **D**irections), a stability–plasticity-aware continual learning framework that jointly leverages both forward activation geometry and backward output-gradient geometry for task-dependent LoRA subspace initialization:

- **Bidirectional Task Geometry:** Jointly models forward activation covariance ($\Sigma_t = \mathbb{E}[xx^\top]$) and backward output-gradient covariance ($S_t = \mathbb{E}[gg^\top]$) to construct a compact bidirectional task signature $E_t = S_t^{1/2}\Sigma_t^{1/2} \in \mathbb{R}^{d \times d}$.
- **Robust Stability–Plasticity Subspace Initialization:** Formulates LoRA $A$-factor initialization as a constrained minimax optimization problem that minimizes spectral interference with historical task geometry while enforcing a plasticity coverage constraint ($\|A_t^\top E_t\|_F^2 \ge \tau$) on the incoming task.
- **Adaptive Historical Aggregation:** Employs an alternating spectral and multiplicative-weights (Hedge-calibrated) optimization procedure that dynamically reweights historical forward and backward statistics according to their interaction with the evolving adaptation subspace.

<div align="center">
  <p>
    <a href="assets/method.pdf">
      <img src="assets/method.png" alt="Overview of the BRAID Framework" width="100%">
    </a>
  </p>
  <p><em><b>Figure 1: Overview of BRAID.</b> For each incoming task, BRAID extracts forward activation and backward output-gradient statistics to construct a compact bidirectional task signature. Historical task statistics are adaptively reweighted according to their interaction with the evolving candidate subspace, and the resulting constrained minimax problem is solved via an efficient spectral update to initialize the LoRA A-factor (<a href="assets/method.pdf">view high-resolution PDF</a>).</em></p>
</div>

---

## 🏆 Main Results

Comparison with representative continual learning baselines across **ImageNet-R** (5, 10, and 20 tasks), **CIFAR-100** (10 tasks), and **DomainNet** (5 tasks) using a pretrained ViT-B/16 backbone (`vit_base_patch16_224.augreg_in1k`). We report **Final Average Accuracy (FAA $\uparrow$)** and **Cumulative Average Accuracy (CAA $\uparrow$)** averaged over 3 random seeds:

| Benchmark | Setting | FAA (%) $\uparrow$ | CAA (%) $\uparrow$ |
| :--- | :---: | :---: | :---: |
| **ImageNet-R** | 5-task (40 classes/task) | **83.19 ± 0.27** | **87.68 ± 0.65** |
| **ImageNet-R** | 10-task (20 classes/task) | **82.25 ± 0.47** | **87.46 ± 0.69** |
| **ImageNet-R** | 20-task (10 classes/task) | **79.73 ± 0.31** | **85.91 ± 0.81** |
| **CIFAR-100** | 10-task (10 classes/task) | **89.18 ± 0.73** | **93.21 ± 1.42** |
| **DomainNet** | 5-task (69 classes/task) | **79.87 ± 0.05** | **85.53 ± 0.39** |

---

## 📂 Repository Structure

```text
BRAID/
├── assets/
│   ├── method.pdf                # High-resolution architecture & pipeline figure (PDF)
│   └── method.png                # Architecture & pipeline figure for README display (PNG)
├── lora/
│   ├── __init__.py
│   └── utils.py                  # Core BRAID implementation (LoRALayer, Algorithm 1, hooks)
├── results/
│   └── results.json              # Reference experimental metrics across benchmarks
├── tools/
│   ├── cifar100_classnames.txt
│   ├── imagenet_r_classnames.txt
│   ├── split_cifar100.py         # Dataset preparation script for CIFAR-100
│   ├── split_imagenet_r.py       # Dataset preparation script for ImageNet-R
│   └── split_sdomainnet.py       # Dataset preparation script for DomainNet
├── utils/
│   ├── continual_manager.py      # Class-incremental task stream manager
│   ├── dataset_builder.py        # Dataset classes and augmentation pipelines
│   ├── misc.py                   # Evaluation metrics (FAA, CAA, Forgetting) & utilities
│   └── vit_builder.py            # Vision Transformer (ViT) backbone definition
├── .env.example                  # Template containing all training & BRAID hyperparameters
├── Dockerfile                    # Docker image definition (based on python:3.10-slim)
├── docker-compose.yml            # Docker Compose service configuration with GPU support
├── requirements.txt              # Python package dependencies
├── train.py                      # Unified training & evaluation entry point
└── readme.md
```

---

## ⚙️ Requirements & Installation

You can run **BRAID** either via **Docker Compose** (recommended for seamless reproducibility) or in a local **Python 3.10** environment.

### Option 1: Docker Compose (Recommended)
- **Prerequisites:**
  - [Docker](https://docs.docker.com/get-docker/) & [Docker Compose](https://docs.docker.com/compose/install/)
  - [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) (for GPU acceleration)
- The container environment is automatically built on top of `python:3.10-slim` with all dependencies specified in [`requirements.txt`](requirements.txt).

### Option 2: Local Python Environment
- **Prerequisites:**
  - Linux with NVIDIA GPU & CUDA support
  - Python `3.10`
- **Install dependencies:**
  ```bash
  git clone https://github.com/nqh-tq-32052503/BRAID-Bidirectional-Robust-Adaptive-Initialization-of-Low-Rank-Directions.git
  cd BRAID-Bidirectional-Robust-Adaptive-Initialization-of-Low-Rank-Directions

  python3.10 -m venv .venv
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
  ```

**Core Dependencies (`requirements.txt`):**
- `python == 3.10`
- `torch == 2.9.1`
- `torchvision == 0.24.1`
- `timm == 0.9.8`
- `einops`, `scipy`, `wandb`

---

## 📦 Dataset Preparation

### 1. Download Datasets
Download and extract the three continual learning benchmarks:
- **CIFAR-100:** [https://www.cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)
- **ImageNet-R:** [https://github.com/hendrycks/imagenet-r](https://github.com/hendrycks/imagenet-r)
- **DomainNet:** [https://ai.bu.edu/M3SDA/](https://ai.bu.edu/M3SDA/)

### 2. Directory Layout
Organize the datasets under `./data/` with `train` and `val` splits arranged by class folders:

```text
data/
├── imagenet-r/
│   ├── train/
│   │   ├── n01443537/
│   │   └── ...
│   └── val/
│       ├── n01443537/
│       └── ...
├── CIFAR100/
│   ├── train/
│   └── val/
└── SDomainNet/
    ├── train/
    └── val/
```

Helper scripts are provided in [`tools/`](tools/) to arrange the train/validation directory splits:
```bash
python tools/split_imagenet_r.py --root_dir ./data/imagenet-r
python tools/split_sdomainnet.py --root_dir ./data/SDomainNet
python tools/split_cifar100.py --root_dir ./data/CIFAR100
```

---

## 🔧 Hyperparameter Configuration (`.env`)

All training, model, and BRAID algorithm hyperparameters are centrally managed via the **`.env`** file (no command-line arguments are needed).

First, initialize your `.env` file from the provided template:
```bash
cp .env.example .env
```

Below are the key configuration options in [`.env`](.env.example):

| Variable | Default | Description |
| :--- | :---: | :--- |
| **Benchmark & Runtime** | | |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU device ID(s) to use for training and evaluation |
| `RUN_ALL_BENCHMARKS` | `false` | Set `true` to sequentially run all 5 benchmark settings: ImageNet-R (`5, 10, 20`), CIFAR-100 (`10`), and SDomainNet (`5`) |
| `DATASET` | `imagenet_r` | Target dataset when `RUN_ALL_BENCHMARKS=false` (`imagenet_r`, `cifar100`, `sdomainet`) |
| `NUM_TASKS` | `5` | Number of incremental tasks (supports single value `5` or comma-separated list `5,10,20`) |
| `SEEDS` | `0` | Random seed(s) to run (supports single value `0` or comma-separated list `0,1,2`) |
| `OUTPUT_DIR` | `./results` | Directory where structured JSON evaluation results are saved |
| **Training Hyperparameters** | | |
| `MODEL_NAME` | `vit_base_patch16_224.augreg_in1k` | Pretrained ViT-B/16 checkpoint from `timm` |
| `EPOCHS` | `10` | Number of training epochs per incremental task |
| `BATCH_SIZE` | `256` | Training batch size |
| `LR` | `0.001` | Learning rate for LoRA parameters ($1 \times 10^{-3}$) |
| `HEAD_LR` | `0.01` | Learning rate for the classification head ($1 \times 10^{-2}$) |
| `WEIGHT_DECAY` | `0.00005` | Weight decay for the AdamW optimizer ($5 \times 10^{-5}$) |
| `TEMPERATURE` | `30.0` | Cross-entropy softmax temperature scaling |
| **BRAID Method Parameters** | | |
| `LORA_RANK` | `10` | Low-rank dimension $r$ for LoRA modules |
| `LORA_ALPHA` | `20.0` | LoRA scaling factor $\alpha$ |
| `LORA_TARGETS` | `k,v` | Adapted attention projections in each Transformer block |
| `BRAID_OPTIM_STEPS` | `1` | Number of alternating refinement iterations $K$ in Algorithm 1 |
| `BRAID_TAU_SCALING` | `0.5` | Scaling factor for the current-task plasticity threshold $\tau$ |
| `BRAID_DUAL_LR_RATIO` | `0.5` | Ratio of the dual plasticity step size relative to the Hedge rate ($\eta_\mu / \eta_w$) |
| `BRAID_HEDGE_SCALE` | `1.0` | Scaling factor $c$ for the theoretical Hedge learning rate ($\eta_w = c \cdot \eta_w^*$) (supports single value `1.0` or comma-separated list `0.1,0.5,1.0,2.0`) |
| `BRAID_MATRIX_SQRT_EPS` | `1e-12` | Diagonal regularization $\epsilon$ for PSD matrix square roots ($S_t^{1/2}, \Sigma_t^{1/2}$) |

---

## 🚀 Running Training & Reproduction

### 1. Run via Docker Compose (Recommended)
After configuring your desired experiment in `.env`, build and launch the training container:

```bash
# Build image and start training in the foreground
docker compose up --build

# Or run in detached (background) mode and follow logs
docker compose up --build -d
docker compose logs -f
```

### 2. Run Locally with Python
If running directly on the host machine, [`train.py`](train.py) automatically loads `.env` from the project root:

```bash
python train.py
```

### 3. Reproducing Specific Experiments via `.env`
- **Single benchmark setting (e.g., 20-task ImageNet-R across 3 seeds):**
  Edit `.env`:
  ```dotenv
  RUN_ALL_BENCHMARKS=false
  DATASET=imagenet_r
  NUM_TASKS=20
  SEEDS=0,1,2
  ```
- **Full paper reproduction across all benchmarks and 3 seeds:**
  Edit `.env`:
  ```dotenv
  RUN_ALL_BENCHMARKS=true
  SEEDS=0,1,2
  ```

### 4. Evaluation Outputs
Upon completing each experiment, [`train.py`](train.py) automatically exports structured JSON results to `OUTPUT_DIR` (`./results` by default):
- **Per-run detailed report:** `results/runs/{dataset}_{num_tasks}tasks_seed{seed}.json` (includes task-wise `FAA`, `CAA`, `forgetting`, full accuracy matrix $R_{i,j}$, per-task retention decay, and epoch-level training metrics).
- **Aggregated multi-seed summary:** `results/summary_results.json` (automatically computes `mean`, `max`, and `std` across all completed seeds for each benchmark configuration).

---

## 📝 Citation

If you find **BRAID** or this repository useful in your research, please consider citing our paper:

```bibtex
@inproceedings{nguyen2027braid,
  title     = {BRAID: Bidirectional Robust Adaptive Initialization of Low-Rank Directions},
  author    = {Nguyen, Quoc Hieu and Le, Duc-Trong and Pham Thi, Quynh-Trang},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027},
  url       = {https://github.com/nqh-tq-32052503/BRAID-Bidirectional-Robust-Adaptive-Initialization-of-Low-Rank-Directions}
}
```

---

## 📄 License

This project is released under the [Apache License 2.0](LICENSE).
