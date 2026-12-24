<div align="center">
  <h1>[AAAI 2025 Oral] DARR: A Dual-Branch Arithmetic Regression Reasoning Framework for Solving Machine Number Reasoning</h1>
  <div class="authors">
    <span><a href="https://wozhendetainanle.github.io/">Chengtai Li</a><sup>1,2*</sup>, <a href="https://scholar.google.com/citations?user=Q0HAjI4AAAAJ&hl=en">Yee Yang Tan</a><sup>3*</sup>, <a href="https://scholar.google.com/citations?user=xnNRSj8AAAAJ&hl=en">Yuting He</a><sup>1,4</sup>, <a href="https://research.nottingham.edu.cn/en/persons/jianfeng-ren">Jianfeng Ren</a><sup>1,5†</sup>, <a href="https://research.nottingham.edu.cn/en/persons/ruibin-bai">Ruibin Bai</a><sup>1,5</sup>, <a href="https://ytianzhao.github.io/">Yitian Zhao</a><sup>2</sup>, <a href="https://research.nottingham.edu.cn/en/persons/heng-yu">Heng Yu</a><sup>1</sup>, <a href="https://personal.ntu.edu.sg/exdjiang/default.htm">Xudong Jiang</a><sup>6</sup></span><br>
    <span style="color: #666; font-size: 0.9em;">
      <sup>1</sup> Digital Port Technologies Lab, School of Computer Science, University of Nottingham Ningbo China<br>
      <sup>2</sup> Cixi Institute of Biomedical Engineering, Ningbo Institute of Industrial Technology, CAS &nbsp;
      <sup>3</sup> School of Computer Science, University of Nottingham Malaysia<br>
      <sup>4</sup> Shenzhen Institute of Advanced Technology, CAS &nbsp;
      <sup>5</sup> Nottingham Ningbo China Beacons of Excellence Research and Innovation Institute<br>
      <sup>6</sup> School of Electrical &amp; Electronic Engineering, Nanyang Technological University<br>
      <sup>*</sup> Equal contribution &nbsp;&nbsp; <sup>†</sup> Corresponding author
    </span>
  </div>

  <p>
    <a href="https://ojs.aaai.org/index.php/AAAI/article/view/32127"><img src="https://img.shields.io/badge/AAAI%202025%20Oral-Paper-b31b1b.svg" alt="AAAI 2025 Paper"></a>
    <a href="https://underline.io/lecture/113331-darr-a-dual-branch-arithmetic-regression-reasoning-framework-for-solving-machine-number-reasoning"><img src="https://img.shields.io/badge/Underline-Video-2b7de9.svg" alt="Video"></a>
    <a href="https://underline.io/lecture/113331-darr-a-dual-branch-arithmetic-regression-reasoning-framework-for-solving-machine-number-reasoning?posterExpanded=true"><img src="https://img.shields.io/badge/Underline-Poster-5c6bc0.svg" alt="Poster"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
  </p>

  <img src="figures/model.png" alt="DARR architecture overview" width="100%" />
</div>

Official PyTorch implementation of **DARR** (*Dual-Branch Arithmetic Regression Reasoning*) and the **MNR** (*Machine Number Reasoning*) benchmark from AAAI 2025 (Oral).

---

## 1. Environment
- **DARR Training & Evaluation:** Python 3.8+, PyTorch >= 2.4 with matching torchvision (CUDA recommended)
- **MNR Dataset Generation (`mnr_dataset/`):** Python 2.7 + OpenCV (inherited from [Machine-Number-Sense-Dataset](https://github.com/zwh1999anne/Machine-Number-Sense-Dataset); see `mnr_dataset/requirements.txt`)

## 2. Install Dependencies
```bash
pip install -r requirements.txt
```

Runtime dependencies are PyTorch, torchvision, NumPy, and Pillow. OpenCV and tqdm are only needed by the separate dataset generator under `mnr_dataset/`. Verify the installation with:
```bash
python -m unittest discover -s tests -v
```

## 3. Machine Number Reasoning (MNR) Dataset
MNR consists of **145 problem configurations** spanning three geometric families (`combination`, `composition`, `partition`), five shapes, and two interpretations (`holistic`, `analytic`), with 1,000 problems per configuration (3 context panels + 8 candidate panels at `80×80` resolution).

<div align="center">
  <img src="figures/mnr_fig1_2.png" alt="MNR dataset examples" width="95%" />
</div>

Generate the MNR dataset from `mnr_dataset/`:
```bash
cd mnr_dataset
pip install -r requirements.txt
python main.py --num_prob 1000 --visualize 0
```

Expected MNR directory layout:
```text
datasets/MNR/
├── train_set/    # prob_<id>_<type>_problem_<shape>_<cond>_<interp>_<part>.npz
├── val_set/
└── test_set/
```

### Optional Packed MNR Cache (Recommended for Fast Training)
Pack the NPZ splits once into contiguous `uint8` NumPy arrays to eliminate disk I/O bottlenecks:
```bash
python -m data.pack_mnr --dataset-dir ./datasets/MNR --cache-dir ./datasets/MNR-packed -j 4
```

Each split produces `<split>_set_images.npy`, `<split>_set_targets.npy`, and `<split>_set_files.json` (~9.51 GiB total). Supported `--cache-mode` options:
- `gpu`: keeps packed `uint8` tensors directly in GPU VRAM (recommended on 24 GiB+ GPUs)
- `ram-tensor`: keeps packed tensors in host RAM with direct batching
- `ram` / `mmap`: standard `DataLoader` over in-memory or memory-mapped arrays

## 4. Training

### Train DARR on MNR (Protocol I)
```bash
python train.py --protocol 1 \
  --cache-dir ./datasets/MNR-packed --cache-mode gpu \
  --test-after-training --ckpt-dir ./ckpts/darr_mnr_p1
```

### Train on MNR Protocol II (Out-of-Distribution Configurations)
```bash
PROTOCOL=2 CACHE_DIR=./datasets/MNR-packed CACHE_MODE=gpu bash scripts/train_mnr.sh
```

### Train on RAVEN / I-RAVEN / RAVEN-FAIR
```bash
DATASET_NAME=I-RAVEN DATA_DIR=./datasets/I-RAVEN CACHE_MODE=ram-tensor bash scripts/train_raven.sh
```

> **Configuration options:** `--no-comparison`, `--no-swap-positive`, `--shift 0 --ink-jitter 0`, `--encoder-blocks`, `--slot-depth`, `--hidden-dim`, `--train-fraction 0.1|0.2|0.5|1.0`.

## 5. Evaluation
The evaluator automatically recovers the architecture, protocol, and split settings from the checkpoint (`--no-ema` forces raw weights instead of EMA):
```bash
python evaluate.py --checkpoint ./ckpts/darr_mnr_p1/model_best.pth.tar \
  --cache-dir ./datasets/MNR-packed --cache-mode gpu --split test --show-configs
```

### Published Paper Results

#### MNR Benchmark (Accuracy %, Protocol I / Protocol II)
| Model | Avg. | Comb. Hol. | Comb. Ana. | Comp. Hol. | Comp. Ana. | Par. Hol. | Par. Ana. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| WReN | 12.3 / 12.5 | 12.2 / 13.2 | 11.0 / 11.5 | 12.3 / 12.5 | 12.6 / 12.1 | 12.6 / 14.1 | 12.6 / 12.5 |
| SCL | 12.5 / 12.5 | 11.6 / 13.5 | 12.2 / 13.0 | 13.0 / 12.9 | 12.8 / 12.0 | 13.1 / 13.0 | 12.3 / 11.8 |
| STSN | 15.6 / 15.4 | 19.7 / 20.3 | 12.7 / 12.0 | 17.3 / 18.7 | 13.1 / 12.7 | 22.2 / 19.5 | 12.7 / 13.0 |
| RelBase | 32.6 / 32.0 | 43.4 / 40.6 | 26.2 / 26.3 | 37.5 / 37.5 | 25.7 / 26.3 | 45.9 / 44.4 | 26.9 / 25.3 |
| MRNet | 35.5 / 35.2 | 46.2 / 46.5 | 28.4 / 27.5 | 40.8 / 41.3 | 27.1 / 26.8 | 53.7 / 52.3 | 28.3 / 28.1 |
| SCAR | 48.6 / 45.5 | 51.3 / 52.6 | 46.8 / 41.2 | 41.5 / 43.1 | 49.8 / 43.3 | 56.6 / 56.7 | 47.2 / 40.9 |
| PredRNet | 49.0 / 48.1 | 54.1 / 54.5 | 45.8 / 44.5 | 45.5 / 45.0 | 47.2 / 46.2 | 59.8 / 57.5 | 45.9 / 45.0 |
| **DARR (Ours)** | **55.0 / 53.8** | **56.2 / 55.3** | **55.5 / 52.5** | **47.0 / 48.2** | **56.7 / 55.2** | **60.1 / 59.3** | **54.4 / 52.3** |

#### RAVEN Benchmarks (Accuracy %)
| Model | Avg. | RAVEN | I-RAVEN | RAVEN-FAIR |
| :--- | :---: | :---: | :---: | :---: |
| PredRNet | 96.5 | 95.8 | 96.5 | 97.1 |
| **DARR (Ours)** | **99.2** | **99.0** | **99.4** | **99.2** |

## 6. Project Structure
```text
DARR-MNR/
├── data/
│   ├── mnr.py                  # MNR dataset loader (Protocol I & II)
│   ├── panels.py               # Shared panel resizing helper
│   ├── tensor_loader.py        # Direct GPU and RAM tensor batching
│   ├── pack_mnr.py             # One-time packed cache builder
│   ├── mnr_augment.py          # On-device symmetry transforms and label remapping
│   ├── raven.py                # RAVEN / I-RAVEN / RAVEN-FAIR loader
│   └── analogy.py              # Visual Analogy loader
├── figures/                    # Architecture, task, and result figures
├── mnr_dataset/                # Procedural MNR dataset generator
├── models/
│   ├── __init__.py
│   └── darr.py                 # DARR architecture
├── scripts/
│   ├── train_mnr.sh
│   ├── train_raven.sh
│   └── eval.sh
├── tests/
│   └── test_darr.py            # Unit tests
├── checkpoint.py               # Checkpoint save/load helpers
├── evaluate.py                 # Standalone evaluation CLI
├── metrics.py                  # Per-regime accuracy reporting
├── runtime.py                  # Shared data, model and evaluation code
├── train.py                    # Training CLI
├── utils.py                    # Normalization and seeding helpers
└── requirements.txt
```

# Citation
If you find our work helpful, please **star 🌟** this repo and **cite 📑** our paper. Thanks for your support!
```bibtex
@inproceedings{li2025darr,
  title     = {DARR: A Dual-Branch Arithmetic Regression Reasoning Framework for Solving Machine Number Reasoning},
  author    = {Li, Chengtai and Tan, Yee Yang and He, Yuting and Ren, Jianfeng and Bai, Ruibin and Zhao, Yitian and Yu, Heng and Jiang, Xudong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  volume    = {39},
  number    = {2},
  pages     = {1373--1382},
  year      = {2025},
  doi       = {10.1609/aaai.v39i2.32127}
}
```

# Acknowledgement
We sincerely appreciate the following repositories for their valuable open-source codebases:
- [Machine-Number-Sense-Dataset](https://github.com/zwh1999anne/Machine-Number-Sense-Dataset)
- [AVR-PredRNet](https://github.com/ZjjConan/AVR-PredRNet)
