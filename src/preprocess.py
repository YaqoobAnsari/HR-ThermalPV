"""
Thermal image preprocessing pipeline for THED-PV (paper Section IV.A).

Stages, in order, on a float image in [0, 1]:
    scaling -> glare suppression -> CLAHE -> bilateral filter -> shadow correction -> sharpening

The enhanced 640x512 frame is saved as a 16-bit TIFF; homography pairs are generated from it.
With --save_patches the frame is also divided into four 320x256 quadrants (no resampling).
"""

import cv2
import numpy as np
from pathlib import Path
import argparse
import yaml
from tqdm import tqdm
import logging
from skimage import exposure
from typing import Tuple, Optional, List

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ThermalPreprocessor:
    """Preprocessing pipeline of paper Section IV.A"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize preprocessor with config file or paper defaults.
        
        Args:
            config_path: Path to YAML config file. Uses paper defaults if None.
        """
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
            logger.info(f"Loaded config from: {config_path}")
        else:
            self.config = self._get_paper_defaults()
            logger.info("Using paper default parameters")
        
        self._log_config()
    
    def _get_paper_defaults(self) -> dict:
        """Default parameters (paper Table IV)"""
        return {
            'clahe': {
                'clip_limit': 0.018,
                'tile_grid_size': [8, 8]
            },
            'bilateral': {
                'd': 9,
                'sigma_color': 0.015,
                'sigma_space': 8
            },
            'glare': {
                'threshold_factor': 2.0
            },
            'shadow': {
                'enabled': True,
                'grid': [8, 8]  # Window of one CLAHE tile, in grid units
            },
            'sharpening': {
                'enabled': True,
                'sigma': 2.0,
                'alpha': 1.5,               # Weight for original
                'beta': -0.5                # Weight for blurred (negative = subtract)
            },
            'output': {
                'patch_size': [320, 256]    # Quarter from 640×512
            }
        }
    
    def _log_config(self):
        """Log configuration for reproducibility"""
        logger.info("Preprocessing Configuration:")
        logger.info(f"  CLAHE clip_limit: {self.config['clahe']['clip_limit']}")
        logger.info(f"  CLAHE tile_grid: {self.config['clahe']['tile_grid_size']}")
        logger.info(f"  Bilateral d: {self.config['bilateral']['d']}")
        logger.info(f"  Bilateral σ_color: {self.config['bilateral']['sigma_color']}")
        logger.info(f"  Bilateral σ_space: {self.config['bilateral']['sigma_space']}")
        logger.info(f"  Glare threshold: mean + {self.config['glare']['threshold_factor']}σ")
    
    def read_thermal_image(self, path: Path) -> np.ndarray:
        """
        Read 14-bit thermal TIFF image.
        
        Args:
            path: Path to TIFF file
            
        Returns:
            Image array (dtype: uint16 for 14-bit)
            
        Raises:
            ValueError: If image cannot be read
        """
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Failed to read image: {path}")
        return img
    
    @staticmethod
    def scale(img: np.ndarray) -> np.ndarray:
        """Scale to [0, 1] (float32)."""
        img = img.astype(np.float32)
        img = img - img.min()
        peak = float(img.max())
        if peak <= 0:
            logger.warning("Image has uniform intensity")
            return img
        return img / peak

    def suppress_glare(self, img: np.ndarray) -> np.ndarray:
        """Stage 1: clamp at the frame mean + k * standard deviation, then rescale."""
        k = self.config['glare']['threshold_factor']
        return self.scale(np.minimum(img, img.mean() + k * img.std()))

    def apply_clahe(self, img: np.ndarray) -> np.ndarray:
        """Stage 2: CLAHE. The clip limit is on scikit-image's normalized 0-1 scale.

        OpenCV's createCLAHE uses a different scale, on which 0.018 has almost no effect.
        """
        cols, rows = self.config['clahe']['tile_grid_size']
        kernel = (max(img.shape[0] // rows, 1), max(img.shape[1] // cols, 1))
        return exposure.equalize_adapthist(
            np.clip(img, 0, 1), kernel_size=kernel,
            clip_limit=self.config['clahe']['clip_limit']).astype(np.float32)

    def apply_bilateral_filter(self, img: np.ndarray) -> np.ndarray:
        """Stage 3: edge-preserving denoising (sigma_color on the 0-1 scale)."""
        c = self.config['bilateral']
        return cv2.bilateralFilter(img.astype(np.float32), c['d'], c['sigma_color'], c['sigma_space'])

    def correct_shadows(self, img: np.ndarray) -> np.ndarray:
        """Stage 4: raise pixels below (local mean - local std) to that bound."""
        c = self.config['shadow']
        if not c['enabled']:
            return img
        cols, rows = c['grid']
        window = ((img.shape[1] // cols) | 1, (img.shape[0] // rows) | 1)  # odd (width, height)
        mean = cv2.blur(img, window)
        std = np.sqrt(np.maximum(cv2.blur(img * img, window) - mean * mean, 0))
        return np.maximum(img, mean - std)

    def sharpen_image(self, img: np.ndarray) -> np.ndarray:
        """Stage 5: unsharp mask, alpha * image + beta * blurred."""
        c = self.config['sharpening']
        if not c['enabled']:
            return img
        blurred = cv2.GaussianBlur(img, (0, 0), c['sigma'])
        return np.clip(c['alpha'] * img + c['beta'] * blurred, 0, 1)

    def preprocess_image(self, img: np.ndarray) -> np.ndarray:
        """Run the full pipeline. Returns the enhanced frame as uint16."""
        x = self.scale(img)
        for stage in (self.suppress_glare, self.apply_clahe, self.apply_bilateral_filter,
                      self.correct_shadows, self.sharpen_image):
            x = stage(x)
        return np.round(np.clip(x, 0, 1) * 65535).astype(np.uint16)

    def quarter_image(self, img: np.ndarray) -> List[np.ndarray]:
        """
        Divide the 640×512 frame into four 320×256 patches (no resampling)
        
        Returns patches in order: [top-left, top-right, bottom-left, bottom-right]
        """
        h, w = img.shape[:2]
        
        if (h, w) != (512, 640):
            logger.warning(f"Expected 512×640, got {h}×{w}. Attempting to quarter anyway.")
        
        patches = []
        for i in range(2):
            for j in range(2):
                patch = img[i*256:(i+1)*256, j*320:(j+1)*320]
                
                # Validate patch size
                if patch.shape != (256, 320):
                    logger.error(f"Patch {len(patches)} has wrong shape: {patch.shape}")
                    # Pad if needed
                    padded = np.zeros((256, 320), dtype=img.dtype)
                    padded[:patch.shape[0], :patch.shape[1]] = patch
                    patch = padded
                
                patches.append(patch)
        
        return patches
    
    def process_file(self, input_path: Path, output_dir: Path, save_patches: bool = False) -> List[Path]:
        """
        Process one raw image and save the enhanced frame, or its four patches if save_patches is set
        
        Args:
            input_path: Path to input TIFF
            output_dir: Directory to save patches
            
        Returns:
            List of saved patch paths
        """
        # Read
        img = self.read_thermal_image(input_path)
        if np.mean(img == 0) > 0.01:
            logger.warning(f"Blank or partly blank frame (clipped pixels, see data/clipped_frames.csv): {input_path.name}")
        
        # Preprocess
        img_processed = self.preprocess_image(img)
        
        if not save_patches:
            output_path = output_dir / input_path.name
            if not cv2.imwrite(str(output_path), img_processed):
                raise IOError(f"Failed to save: {output_path}")
            return [output_path]

        # Quarter
        patches = self.quarter_image(img_processed)
        
        # Save
        saved_paths = []
        for idx, patch in enumerate(patches):
            output_name = f"{input_path.stem}_patch{idx}.tiff"
            output_path = output_dir / output_name
            
            if cv2.imwrite(str(output_path), patch):
                saved_paths.append(output_path)
            else:
                logger.error(f"Failed to save: {output_path}")
        
        return saved_paths


def process_dataset(
    input_dir: Path,
    output_dir: Path,
    config_path: Optional[str] = None,
    save_patches: bool = False
):
    """
    Process entire dataset with progress tracking
    
    Args:
        input_dir: Root directory of raw images
        output_dir: Root directory for preprocessed output
        config_path: Optional config file path
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    
    if not input_dir.exists():
        raise ValueError(f"Input directory not found: {input_dir}")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize
    preprocessor = ThermalPreprocessor(config_path)
    
    # Find all TIFF files
    tiff_files = sorted(p for p in input_dir.rglob("*") if p.suffix.lower() in (".tif", ".tiff"))
    
    if not tiff_files:
        raise ValueError(f"No TIFF files found in {input_dir}")
    
    logger.info(f"\nFound {len(tiff_files)} thermal images")
    logger.info(f"Expected output: {len(tiff_files) * (4 if save_patches else 1)} files\n")
    
    # Process
    total_patches = 0
    failed = []
    
    for tiff_path in tqdm(tiff_files, desc="Preprocessing"):
        # Maintain directory structure
        rel_path = tiff_path.relative_to(input_dir)
        output_subdir = output_dir / rel_path.parent
        output_subdir.mkdir(parents=True, exist_ok=True)
        
        try:
            saved = preprocessor.process_file(tiff_path, output_subdir, save_patches)
            total_patches += len(saved)
        except Exception as e:
            logger.error(f"Failed {tiff_path.name}: {e}")
            failed.append(str(tiff_path))
    
    # Summary
    logger.info(f"\n{'='*60}")
    logger.info("Preprocessing Complete")
    logger.info(f"{'='*60}")
    logger.info(f"  Processed: {len(tiff_files) - len(failed)}/{len(tiff_files)} images")
    logger.info(f"  Output files: {total_patches}")
    logger.info(f"  Output directory: {output_dir}")
    
    if failed:
        logger.warning(f"  Failed: {len(failed)} images")
        fail_log = output_dir / "failed_files.txt"
        fail_log.write_text('\n'.join(failed))
        logger.info(f"  Failed files logged: {fail_log}")
    
    logger.info(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="THED-PV Image Preprocessing Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Pipeline (paper Section IV.A):
  0. Scale to [0, 1]
  1. Glare suppression (frame mean + 2 std)
  2. CLAHE (clip limit 0.018, 8x8 grid of tiles)
  3. Bilateral filter (sigma_color=0.015, sigma_space=8)
  4. Shadow correction (local mean - std lower bound)
  5. Sharpening (unsharp mask)

Example:
  python src/preprocess.py \\
      --input_dir ./data/raw \\
      --output_dir ./data/preprocessed
        """
    )
    
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Input directory with raw thermal images')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for enhanced frames')
    parser.add_argument('--config', type=str, default=None,
                        help='Config YAML file (optional, uses paper defaults)')
    
    parser.add_argument('--save_patches', action='store_true',
                        help='Save four 320x256 patches per image instead of the full enhanced frame')
    
    args = parser.parse_args()
    
    process_dataset(args.input_dir, args.output_dir, args.config, args.save_patches)


if __name__ == "__main__":
    main()