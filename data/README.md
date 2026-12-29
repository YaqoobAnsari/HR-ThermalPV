# THED-PV Data Directory

## Overview

This directory is where you should place or download the THED-PV dataset files. **The actual data is NOT included in this repository** due to size constraints (GitHub has a 100GB repository limit and individual file size limits).

## Directory Structure

After downloading the dataset, your `data/` directory should look like this:

```
data/
├── README.md                    # This file
├── download_instructions.md     # Download guide
├── raw/                         # Raw 14-bit thermal images (12,052 images)
│   ├── 2024-12-21/             # Day 1 - Clean panels
│   ├── 2024-12-22/             # Day 2 - Soiled Level 1
│   ├── 2024-12-23/             # Day 3 - Soiled Level 2
│   ├── 2024-12-24/             # Day 4 - Soiled Level 3
│   └── 2024-12-25/             # Day 5 - Soiled Level 4
├── preprocessed/                # Enhanced 640×512 frames (12,052 images)
├── homography_pairs/            # Generated pairs (96,416 pairs)
└── splits/                      # Train/val/test splits
    ├── train/
    ├── val/
    └── test/
```

## Download Options

### Option 1: Download from Zenodo (Recommended)

The complete dataset is hosted on Zenodo at:
- **DOI**: [10.5281/zenodo.17404247](https://doi.org/10.5281/zenodo.17404247)

```bash
# Download raw data
python scripts/download_data.py --type raw --output ./data/raw

# Download preprocessed data
python scripts/download_data.py --type preprocessed --output ./data/preprocessed

# Download all
python scripts/download_data.py --type all --output ./data/
```

See [download_instructions.md](download_instructions.md) for detailed instructions.

### Option 2: Generate from Raw Data

If you only download the raw data, you can generate the preprocessed and homography pair datasets:

```bash
# Step 1: Preprocess raw images
python src/preprocess.py \
    --input_dir ./data/raw \
    --output_dir ./data/preprocessed \
    --config configs/preprocessing_config.yaml

# Step 2: Generate homography pairs
python src/generate_homography_pairs.py \
    --input_dir ./data/preprocessed \
    --output_dir ./data/homography_pairs \
    --num_pairs 8

# Step 3: Split dataset
python src/split_dataset.py \
    --input_dir ./data/homography_pairs \
    --output_dir ./data/splits \
    --train_ratio 0.70 --val_ratio 0.15 --test_ratio 0.15
```

## Storage Requirements

| Component | Size |
|-----------|------|
| Raw images | 22.8 GB |
| Preprocessed images | 3.8 GB |
| Example pairs, metadata, code | < 10 MB |
| **Total download** | **26.6 GB** |

Ensure you have sufficient disk space before downloading.

## Data Formats

### Raw Images
- **Format**: 14-bit TIFF
- **Resolution**: 640 × 512 pixels
- **Naming**: `YYYYMMDD_HHMMSS_###_IR.TIFF`

### Preprocessed Images
- **Format**: 16-bit TIFF
- **Resolution**: 640 × 512 pixels
- **Naming**: same as the raw images

### Homography Pairs
The Zenodo archive holds 100 example pairs (`patch_A.png`, `patch_B.png`, `H.txt`). Pairs generated with the script contain:
- `patch_A.tiff` - Original patch (256×256)
- `patch_B.tiff` - Warped patch (256×256)
- `homography_matrix.npy` - 3×3 homography matrix
- `4point_params.npy` - 8-element displacement vector
- `metadata.json` - Generation parameters

## Verification

`scripts/download_data.py` checks the MD5 checksum of every file.

## Important Notes

⚠️ **DO NOT commit data files to Git**

The `.gitignore` file is configured to exclude all data directories. Data should only be:
1. Downloaded from Zenodo
2. Generated locally using the provided scripts

⚠️ **Keep raw data as backup**

Preprocessed and homography pair datasets can be regenerated from raw data. Always keep the raw data as your source of truth.

## License

The THED-PV dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

When using this dataset, please cite:

```bibtex
@dataset{yaqoob2025thedpv,
  title={THED-PV: A High-Resolution Multi-Perspective Thermal Imaging Dataset for Photovoltaic Homography Estimation},
  author={Yaqoob, Mohammed and Ansari, Mohammed Yusuf and Pillai, Dhanup Somasekharan and Flushing, Eduardo Feo},
  publisher={Zenodo},
  year={2025},
  doi={10.5281/zenodo.17404247}
}
```

## Support

For issues with data download or processing:
- Open an issue on [GitHub](https://github.com/YaqoobAnsari/THED-PV/issues)
- Email: yansari@tamu.edu