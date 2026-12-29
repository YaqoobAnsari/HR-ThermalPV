"""
Create a small quick-check split from homography pairs.

This is NOT the 70/15/15 split of the paper; use src/split_dataset.py for that

Split ratios:
- Test: 100 samples (for quick validation)
- Val: Rest × 0.25
- Train: Rest × 0.75
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import shutil
import random
import json
import numpy as np

def create_splits(
    input_dir: Path,
    output_base: Path,
    test_size: int = 100,
    val_ratio: float = 0.25,
    seed: int = 42
):
    """
    Create stratified splits from homography pairs

    Args:
        input_dir: Directory containing sample_XXXXXX folders
        output_base: Base directory for splits (will create test/val/train subdirs)
        test_size: Number of samples for test set (default 100 for quick validation)
        val_ratio: Ratio of remaining samples for validation (default 0.25)
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    np.random.seed(seed)

    print("="*80)
    print("Creating Dataset Splits")
    print("="*80)

    # Find all samples
    input_dir = Path(input_dir)
    samples = sorted(list(input_dir.glob("sample_*")))

    print(f"\n1. Found {len(samples)} samples in {input_dir}")

    if len(samples) < test_size + 10:
        print(f"ERROR: Not enough samples! Need at least {test_size + 10}, found {len(samples)}")
        return

    # Shuffle samples
    samples_shuffled = samples.copy()
    random.shuffle(samples_shuffled)

    # Split
    test_samples = samples_shuffled[:test_size]
    remaining_samples = samples_shuffled[test_size:]

    val_size = int(len(remaining_samples) * val_ratio)
    val_samples = remaining_samples[:val_size]
    train_samples = remaining_samples[val_size:]

    print(f"\n2. Split sizes:")
    print(f"   Test:  {len(test_samples)} samples")
    print(f"   Val:   {len(val_samples)} samples")
    print(f"   Train: {len(train_samples)} samples")
    print(f"   Total: {len(test_samples) + len(val_samples) + len(train_samples)} samples")

    # Create output directories
    output_base = Path(output_base)
    test_dir = output_base / "test"
    val_dir = output_base / "val"
    train_dir = output_base / "train"

    for dir in [test_dir, val_dir, train_dir]:
        dir.mkdir(parents=True, exist_ok=True)

    # Copy samples
    print(f"\n3. Copying samples to splits...")

    def copy_samples(samples_list, target_dir, split_name):
        print(f"   Copying {len(samples_list)} {split_name} samples...")
        for i, sample_path in enumerate(samples_list):
            # Create target with sequential naming
            target_path = target_dir / f"sample_{i+1:06d}"

            # Copy entire sample directory
            if target_path.exists():
                shutil.rmtree(target_path)
            shutil.copytree(sample_path, target_path)

        print(f"   {split_name}: [OK] Copied {len(samples_list)} samples")

    copy_samples(test_samples, test_dir, "test")
    copy_samples(val_samples, val_dir, "val")
    copy_samples(train_samples, train_dir, "train")

    # Save split metadata
    metadata = {
        'seed': seed,
        'total_samples': len(samples),
        'test_size': len(test_samples),
        'val_size': len(val_samples),
        'train_size': len(train_samples),
        'test_ratio': len(test_samples) / len(samples),
        'val_ratio': len(val_samples) / len(samples),
        'train_ratio': len(train_samples) / len(samples),
        'source_dir': str(input_dir),
        'test_samples': [s.name for s in test_samples],
        'val_samples': [s.name for s in val_samples],
        'train_samples': [s.name for s in train_samples]
    }

    metadata_path = output_base / "split_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\n4. Metadata saved to: {metadata_path}")

    print("\n" + "="*80)
    print("Split creation complete!")
    print("="*80)
    print(f"\nOutput structure:")
    print(f"  {output_base}/")
    print(f"  ├── test/       ({len(test_samples)} samples)")
    print(f"  ├── val/        ({len(val_samples)} samples)")
    print(f"  ├── train/      ({len(train_samples)} samples)")
    print(f"  └── split_metadata.json")
    print("="*80)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Create train/val/test splits")
    parser.add_argument('--input_dir', type=str, required=True,
                       help='Input directory with sample_* folders')
    parser.add_argument('--output_base', type=str, required=True,
                       help='Output base directory for splits')
    parser.add_argument('--test_size', type=int, default=100,
                       help='Number of samples for test set (default: 100)')
    parser.add_argument('--val_ratio', type=float, default=0.25,
                       help='Validation ratio of remaining samples (default: 0.25)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')

    args = parser.parse_args()

    create_splits(
        input_dir=Path(args.input_dir),
        output_base=Path(args.output_base),
        test_size=args.test_size,
        val_ratio=args.val_ratio,
        seed=args.seed
    )
