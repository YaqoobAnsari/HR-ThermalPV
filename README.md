# THED-PV: A High-Resolution Multi-Perspective Thermal Imaging Dataset for Photovoltaic Homography Estimation

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.17404247-blue)](https://doi.org/10.5281/zenodo.17404247)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

<p align="center">
  <img src="https://img.shields.io/badge/Dataset-26.6GB-green" alt="Dataset Size"/>
  <img src="https://img.shields.io/badge/Images-12,052-orange" alt="Image Count"/>
  <img src="https://img.shields.io/badge/Resolution-640×512-red" alt="Resolution"/>
</p>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset Highlights](#-dataset-highlights)
- [Repository Structure](#-repository-structure)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Data Pipeline](#-data-pipeline)
- [Scripts Documentation](#-scripts-documentation)
- [Benchmarking](#-benchmarking)
- [Citation](#-citation)
- [License](#-license)
- [Contact](#-contact)

---

## 🔬 Overview

**THED-PV** (Thermal Homography Estimation Dataset for Photovoltaics) is a high-resolution thermal imaging dataset comprising **12,052 raw thermal images** of photovoltaic (PV) panels captured under diverse and controlled conditions. This dataset is specifically designed to advance deep learning models for thermal homography estimation in solar energy systems and close-range robotic inspection scenarios.

### Key Contributions

- ✅ **High Resolution**: 640×512 pixel thermal images (14-bit TIFF format)
- ✅ **Multi-Perspective Capture**: 4 heights (10, 20, 30, 40cm) × 2 angles (30°, 60°)
- ✅ **Temporal Variation**: 4 daily capture times (8 AM, 10 AM, 12 PM, 2 PM)
- ✅ **Environmental Diversity**: 5 cleanliness levels (clean → progressively soiled over 5 days)
- ✅ **Homography-Ready**: Synthetic pair generation for 96,416 training pairs
- ✅ **Artifact Suppression**: Complete preprocessing pipeline for glare, shadow, and noise removal
- ✅ **Rich Metadata**: Comprehensive environmental measurements (irradiance, temperature, humidity, wind, soiling)
- ✅ **Production Code**: Complete preprocessing, generation, and validation scripts

---

## ✨ Dataset Highlights

| Metric | Value |
|--------|-------|
| **Raw Images** | 12,052 |
| **Resolution** | 640×512 pixels |
| **Bit Depth** | 14-bit TIFF |
| **Preprocessed Patches** | 48,208 (320×256) |
| **Homography Pairs** | 96,416 (synthetic) |
| **Collection Period** | 5 days (December 21-25, 2024) |
| **Capture Location** | Qatar Environment & Energy Research Institute (QEERI-OTF) |
| **Total Download Size** | ~26.6 GB |
| **Preprocessed Data Size** | ~4 GB |

### Capture Conditions

- **Heights**: 10cm, 20cm, 30cm, 40cm above PV panel surface
- **Angles**: 30° and 60° from vertical
- **Times**: 08:00, 10:00, 12:00, 14:00 (local time)
- **Progressive Soiling**: Clean (Day 1) → Heavily Soiled (Day 5)
- **Environmental Monitoring**: 1-minute resolution sensor data
  - Peak global horizontal irradiance: 652-704 W/m²
  - Mean daytime temperature: 17.0-21.8°C
  - Mean relative humidity: 27-62%
  - Mean wind speed: 1.3-3.3 m/s
  - Soiling loss: 18.9% → 41.2% (derived from reference-cell measurements; not the raw DustIQ ratio in the CSV files)

---

## 📁 Repository Structure

```
THED-PV/
├── 📂 configs/                        # Configuration files
│   └── preprocessing_config.yaml     # Preprocessing parameters
│
├── 📂 data/                          # Sample data & documentation
│   ├── clipped_frames.csv            # Frames with zero-clipped pixels, to exclude
│   ├── download_instructions.md      # Dataset download guide
│   └── README.md                     # Data organization details
│
├── 📂 docs/                          # Documentation
│   └── DATASET_STRUCTURE.md          # Complete dataset organization
│
├── 📂 scripts/                       # Utility scripts
│   ├── download_data.py              # Dataset downloader from Zenodo
│   ├── create_splits.py              # Small quick-check split
│   └── visualize_pairs.py            # Diagnostic visualizations
│
├── 📂 src/                           # Core source code
│   ├── __init__.py                   # Package initialization
│   ├── preprocess.py                 # Preprocessing pipeline
│   ├── generate_homography_pairs.py  # Synthetic pair generation
│   ├── split_dataset.py              # Dataset partitioning
│   ├── utils.py                      # Helper functions
│   └── validators.py                 # Data validation utilities
│
├── 📄 .gitignore                     # Git ignore rules
├── 📄 LICENSE                        # CC BY 4.0 License
├── 📄 README.md                      # This file
├── 📄 requirements.txt               # Python dependencies
└── 📄 setup.py                       # Package installation script
```

---

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip or conda package manager
- 40+ GB free disk space (for full dataset)

### Step 1: Clone the Repository

```bash
git clone https://github.com/YaqoobAnsari/THED-PV.git
cd THED-PV
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Using conda
conda create -n thedpv python=3.8
conda activate thedpv
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt

# Or install in editable mode for development
pip install -e .
```

### Dependencies

```
opencv-python>=4.5.0
numpy>=1.21.0
pandas>=1.3.0
scikit-image>=0.18.0
scipy>=1.7.0
matplotlib>=3.4.0
Pillow>=9.0.0
PyYAML>=6.0
tqdm>=4.62.0
requests>=2.28.0
```

---

## 🚀 Quick Start

### 1. Download the Dataset

```bash
# Download all data (~26.6 GB)
python scripts/download_data.py --output ./data --type all

# Or download specific components
python scripts/download_data.py --output ./data --type raw           # Raw images only
python scripts/download_data.py --output ./data --type preprocessed  # Preprocessed only
python scripts/download_data.py --output ./data --type metadata      # Metadata only
```

### 2. Preprocess Raw Images

```bash
python src/preprocess.py \
  --input_dir "path/to/raw/images" \
  --output_dir "path/to/preprocessed" \
  --config configs/preprocessing_config.yaml
```

**Output:** 12,052 enhanced frames (640×512, 16-bit). Add `--save_patches` to write the 48,208 patches (320×256) instead. Pair generation needs the full frames.

### 3. Generate Homography Pairs

```bash
python src/generate_homography_pairs.py \
  --input_dir "path/to/preprocessed" \
  --output_dir "path/to/pairs" \
  --num_pairs 8 \
  --overlap_range 0.25 0.55 \
  --perturbation_range 15 50
```

**Output:** 96,416 synthetic homography pairs (8 per frame). The Zenodo archive contains 100 example pairs; use this script to generate the full set.

### 4. Create Train/Val/Test Splits

```bash
python src/split_dataset.py \
  --input_dir "path/to/pairs" \
  --output_dir "path/to/splits" \
  --train_ratio 0.7 \
  --val_ratio 0.15 \
  --test_ratio 0.15
```

**Output:** Organized train/val/test directories. By default all pairs of one source image stay in the same subset; `--group_by pair` shuffles individual pairs instead.

---

## 🔄 Data Pipeline

### Complete Processing Workflow

```
Raw Thermal Images (12,052)
         ↓
   [Preprocessing]
    - Glare suppression → CLAHE → bilateral filter
    - Shadow correction → sharpening
    - 640×512, 16-bit output
         ↓
Enhanced Frames (12,052 = 48,208 patches of 320×256)
         ↓
[Synthetic Pair Generation]
    - Random homography transformations
    - Translation for a 25-55% overlap
    - Corner perturbation: 15-50 pixels
         ↓
Homography Pairs (96,416)
         ↓
   [Data Splitting]
    - Train: 70%
    - Val: 15%
    - Test: 15%
         ↓
Training-Ready Dataset
```

### Preprocessing Pipeline

`src/preprocess.py` scales each image to [0, 1] and applies five stages in this order:

1. **Glare suppression**: clamp at the frame mean + 2 standard deviations
2. **CLAHE**: clip limit 0.018 (scikit-image scale), 8×8 grid of tiles (80×64 pixels each)
3. **Bilateral filter**: σ_spatial = 8, σ_color = 0.015
4. **Shadow correction**: raise pixels below the local mean − standard deviation to that bound
5. **Sharpening**: unsharp mask, σ = 2, weights 1.5 and −0.5

The image is not resampled. For registration based on SIFT alone, difference of Gaussians in place of CLAHE gave better matching in our tests.

### Synthetic Pair Generation

`src/generate_homography_pairs.py` works on full 640×512 enhanced frames:

1. Sample a 256×256 window (patch A) with a bias towards the centre
2. Translate it for a target overlap of 25-55%
3. Displace each corner by 15-50 pixels along x and along y; reject the pair if a corner leaves the frame
4. Warp the full frame and crop patch B

The stored 3×3 matrix maps patch A to patch B in patch pixel coordinates, with h33 = 1. After the corner perturbation some pairs fall slightly outside the 25-55% target.

---

## 📜 Scripts Documentation

### `scripts/download_data.py`

Downloads THED-PV dataset from Zenodo.

```bash
python scripts/download_data.py --output ./data --type [all|raw|preprocessed|pairs|metadata|code]
```

### `scripts/create_splits.py`

Creates a small quick-check split (100 test samples). For the 70/15/15 split use `src/split_dataset.py`.

```bash
python scripts/create_splits.py \
  --input_dir "path/to/pairs" \
  --output_base "path/to/quick_split" \
  --test_size 100
```

### `scripts/visualize_pairs.py`

Visualizes homography pairs with keypoint matches and corner projections.

```bash
python scripts/visualize_pairs.py \
  --dataset_dir "path/to/pairs" \
  --output_dir "visualizations" \
  --max_pairs 10
```

---

## 🎯 Benchmarking

This repository provides the dataset tools. The accompanying paper benchmarks 19 methods on synthetic pairs:

- **Deep learning** (7, trained from scratch on THED-PV): DISK, LoFTR, LightGlue, R2D2, XFeat, SuperPoint+SuperGlue, D2-Net
- **Classical** (12): SIFT, ORB, BRISK, and KAZE, each with RANSAC, PROSAC, and MLESAC

| Method | Completion (%) | Mean MACE (px) | Median MACE (px) | Time (s) |
|--------|------|------|------|------|
| LightGlue | 96.66 | 0.182 | 0.123 | 4.202 |
| LoFTR | 97.09 | 0.299 | 0.115 | 0.647 |
| DISK | 97.95 | 0.678 | 0.089 | 3.658 |
| XFeat | 96.76 | 1.409 | 0.894 | 0.040 |
| SIFT+RANSAC | 59.33 | 17.375 | 0.349 | 0.048 |

MACE is computed over completed pairs only, so read it together with the completion rate.

---

## 📖 Citation

If you use THED-PV in your research, please cite:

```bibtex
@dataset{thed_pv_2024,
  title={THED-PV: A High-Resolution Multi-Perspective Thermal Imaging Dataset for Photovoltaic Homography Estimation},
  author={Ansari, Yaqoob and Contributors},
  year={2024},
  publisher={Zenodo},
  doi={10.5281/zenodo.17404247},
  url={https://doi.org/10.5281/zenodo.17404247}
}
```

---

## 📄 License

This dataset is licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**.

**You are free to:**
- Share — copy and redistribute the material in any medium or format
- Adapt — remix, transform, and build upon the material for any purpose, even commercially

**Under the following terms:**
- **Attribution** — You must give appropriate credit, provide a link to the license, and indicate if changes were made

See [LICENSE](LICENSE) for full details.

---

## 📞 Contact

**Maintainer:** Yaqoob Ansari

For questions, issues, or contributions:
- 🐛 Issues: [GitHub Issues](https://github.com/YaqoobAnsari/THED-PV/issues)
- 💬 Discussions: [GitHub Discussions](https://github.com/YaqoobAnsari/THED-PV/discussions)

---

## 🙏 Acknowledgments

This dataset was collected at the **Qatar Environment & Energy Research Institute (QEERI)** Outdoor Test Facility (OTF).

Special thanks to:
- QEERI-OTF for providing access to the facility
- Research team members for data collection assistance
- Carnegie Mellon University Qatar for institutional support

---

## 📊 Dataset Statistics

### Image Distribution

| Category | Count | Description |
|----------|-------|-------------|
| **Heights** | 4 | 10cm, 20cm, 30cm, 40cm |
| **Angles** | 2 | 30°, 60° from vertical |
| **Times** | 4 | 08:00, 10:00, 12:00, 14:00 |
| **Days** | 5 | Progressive soiling (clean → soiled) |
| **Total Raw Images** | 12,052 | 640×512 pixels, 14-bit |
| **Preprocessed Patches** | 48,208 | 320×256 pixels, 16-bit |
| **Homography Pairs** | 96,416 | Synthetic training pairs |

### Quality Metrics

- **Sharpness**: 96.8% of 154 sampled frames (two from each unaffected session) have a Laplacian variance above 100 after 8-bit scaling
- **Clipped frames**: 451 frames (3.7%) from 3 of the 80 sessions have 40-100% of their pixels stored as zero, and 333 of them are mostly blank. They are listed in `data/clipped_frames.csv`; exclude them for training or evaluation. The other 11,601 frames are unaffected.

---

## 🔗 Related Resources

- **Dataset Download**: [Zenodo Repository](https://doi.org/10.5281/zenodo.17404247)
- **Documentation**: `docs/DATASET_STRUCTURE.md`
- **Issue Tracker**: [GitHub Issues](https://github.com/YaqoobAnsari/THED-PV/issues)

---

**Happy Research! 🚀**
