"""
Homography pair generation for THED-PV (paper Section IV.B, Algorithm 1).

Pairs are generated from the full 640x512 enhanced frame:
  1. sample a 256x256 window A at p;  2. translate it by tau to p' for the target overlap;
  3. displace its corners b_i by 15-50 px per axis to q_i;  4. solve G with G(b_i) = q_i;
  5. resample the frame, I'(x) = I(Gx);  6. crop A from I at p and B from I' at p'.
The stored matrix maps patch A to patch B:  H_AB = T(-p') G^-1 T(p), scaled so that h33 = 1.
"""

import cv2
import numpy as np
from pathlib import Path
import argparse
import json
from tqdm import tqdm
import logging
from typing import Tuple, List, Optional

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class HomographyPairGenerator:
    """Generate homography pairs from thermal images"""
    
    def __init__(
        self,
        patch_size: int = 256,
        perturbation_range: Tuple[int, int] = (15, 50),
        overlap_range: Tuple[float, float] = (0.25, 0.55),
        center_bias: float = 0.2,
        max_attempts: int = 1000,
        seed: int = 42
    ):
        """
        Args:
            patch_size: Size of patches to extract (default 256x256)
            perturbation_range: Min and max pixel perturbation for corners
            overlap_range: Min and max overlap ratio between patches
            center_bias: Standard deviation of the window centre, as a fraction of the frame size (0 = uniform)
            max_attempts: Maximum attempts to generate valid pair
            seed: Random seed
        """
        self.patch_size = patch_size
        self.perturbation_range = perturbation_range
        self.overlap_range = overlap_range
        self.center_bias = center_bias
        self.max_attempts = max_attempts
        self.rng = np.random.default_rng(seed)
        
        logger.info(f"Initialized HomographyPairGenerator:")
        logger.info(f"  Patch size: {patch_size}x{patch_size}")
        logger.info(f"  Perturbation range: {perturbation_range}")
        logger.info(f"  Overlap range: {overlap_range}")
    
    def sample_patch_location(self, img_shape: Tuple[int, int]) -> np.ndarray:
        """Sample the top-left corner p = (x, y) of patch A with center bias."""
        h, w = img_shape
        n = self.patch_size
        if h < n or w < n:
            raise ValueError(f"Image too small for patch size {n}")
        if self.center_bias > 0:
            x = self.rng.normal(w / 2, self.center_bias * w) - n / 2
            y = self.rng.normal(h / 2, self.center_bias * h) - n / 2
        else:
            x, y = self.rng.uniform(0, w - n), self.rng.uniform(0, h - n)
        return np.array([int(np.clip(x, 0, w - n)), int(np.clip(y, 0, h - n))])

    def get_patch_corners(self, top_left: np.ndarray) -> np.ndarray:
        """Four corners (x, y) of a patch: top-left, top-right, bottom-right, bottom-left."""
        x, y = top_left
        n = self.patch_size
        return np.float32([[x, y], [x + n, y], [x + n, y + n], [x, y + n]])

    def sample_translation(self) -> np.ndarray:
        """Translation tau = (dx, dy) that gives the target overlap ratio."""
        overlap = self.rng.uniform(*self.overlap_range)
        direction = np.array([[1, 0], [-1, 0], [0, 1], [0, -1],
                              [1, 1], [1, -1], [-1, 1], [-1, -1]][self.rng.integers(8)])
        diagonal = np.abs(direction).sum() == 2
        distance = self.patch_size * (1 - (np.sqrt(overlap) if diagonal else overlap))
        return np.round(direction * distance).astype(int)

    def perturb_corners(self, corners: np.ndarray) -> np.ndarray:
        """Displace each corner by 15-50 px (default) along x and along y, with random signs."""
        magnitude = self.rng.uniform(*self.perturbation_range, (4, 2))
        sign = self.rng.choice([-1, 1], (4, 2))
        return corners + (magnitude * sign).astype(np.float32)

    def generate_pair(self, img: np.ndarray) -> Optional[dict]:
        """Generate one valid pair, or None after max_attempts."""
        h, w = img.shape[:2]
        n = self.patch_size

        for attempt in range(1, self.max_attempts + 1):
            p = self.sample_patch_location((h, w))
            p2 = p + self.sample_translation()
            if p2.min() < 0 or p2[0] + n > w or p2[1] + n > h:
                continue
            b = self.get_patch_corners(p2)
            q = self.perturb_corners(b)
            # Corners inside the frame mean that patch B has no padding
            if (q < 0).any() or (q[:, 0] > w - 1).any() or (q[:, 1] > h - 1).any():
                continue
            if not cv2.isContourConvex(q):
                continue

            G = cv2.getPerspectiveTransform(b, q)
            warped = cv2.warpPerspective(img, G, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

            def T(v):
                return np.array([[1, 0, v[0]], [0, 1, v[1]], [0, 0, 1]], dtype=np.float64)
            H = T(-p2) @ np.linalg.inv(G) @ T(p)
            H /= H[2, 2]

            corners_a = self.get_patch_corners((0, 0))
            projected = cv2.perspectiveTransform(corners_a[None], H)[0]
            return {
                'patch_A': img[p[1]:p[1] + n, p[0]:p[0] + n],
                'patch_B': warped[p2[1]:p2[1] + n, p2[0]:p2[0] + n],
                'homography_matrix': H,
                '4point_params': (projected - corners_a).flatten(),
                'corners1': self.get_patch_corners(p),
                'corners2': q,
                'patch1_tl': p.tolist(),
                'patch2_tl': p2.tolist(),
                'attempts': attempt
            }

        logger.warning(f"Failed to generate valid pair after {self.max_attempts} attempts")
        return None

    def save_pair(
        self,
        pair_data: dict,
        output_dir: Path,
        sample_id: int
    ):
        """Save homography pair to disk"""
        sample_dir = output_dir / f"sample_{sample_id:06d}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        
        # Save patches
        cv2.imwrite(str(sample_dir / "patch_A.tiff"), pair_data['patch_A'])
        cv2.imwrite(str(sample_dir / "patch_B.tiff"), pair_data['patch_B'])
        
        # Save homography matrix
        np.save(sample_dir / "homography_matrix.npy", pair_data['homography_matrix'])
        
        # Save 4-point params (for HomographyNet)
        np.save(sample_dir / "4point_params.npy", pair_data['4point_params'])
        
        # Save metadata
        metadata = {
            'sample_id': sample_id,
            'patch1_topleft': pair_data['patch1_tl'],
            'patch2_topleft': pair_data['patch2_tl'],
            'corners1': pair_data['corners1'].tolist(),
            'corners2': pair_data['corners2'].tolist(),
            'attempts': pair_data['attempts'],
            'source_image': pair_data.get('source_image')
        }
        
        with open(sample_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)


def process_dataset(
    input_dir: Path,
    output_dir: Path,
    num_pairs_per_image: int = 8,
    **generator_kwargs
):
    """Generate homography pairs for entire dataset"""
    
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize generator
    generator = HomographyPairGenerator(**generator_kwargs)
    
    # Find all preprocessed images
    image_files = sorted(p for p in input_dir.rglob("*") if p.suffix.lower() in (".tif", ".tiff"))
    
    if not image_files:
        raise ValueError(f"No images found in {input_dir}")
    
    logger.info(f"Found {len(image_files)} images")
    logger.info(f"Target: {num_pairs_per_image} pairs per image")
    logger.info(f"Total pairs to generate: {len(image_files) * num_pairs_per_image}")
    
    sample_counter = 0
    failed_images = []
    
    for img_path in tqdm(image_files, desc="Generating homography pairs"):
        # Read image
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            logger.error(f"Failed to read {img_path}")
            failed_images.append(str(img_path))
            continue
        if img.shape != (512, 640):
            logger.error(f"Expected a full 640x512 frame, got {img.shape[::-1]}: {img_path}")
            failed_images.append(str(img_path))
            continue
        
        # Generate pairs for this image
        pairs_generated = 0
        for _ in range(num_pairs_per_image):
            pair_data = generator.generate_pair(img)
            
            if pair_data is not None:
                pair_data['source_image'] = img_path.relative_to(input_dir).as_posix()
                generator.save_pair(pair_data, output_dir, sample_counter)
                sample_counter += 1
                pairs_generated += 1
            else:
                logger.warning(f"Could not generate pair for {img_path.name}")
        
        if pairs_generated == 0:
            failed_images.append(str(img_path))
    
    # Summary
    logger.info(f"\n{'='*60}")
    logger.info(f"Generation complete!")
    logger.info(f"Total pairs generated: {sample_counter}")
    logger.info(f"Images processed: {len(image_files) - len(failed_images)}/{len(image_files)}")
    if failed_images:
        logger.warning(f"Failed images ({len(failed_images)}): See failed_images.txt")
        with open(output_dir / "failed_images.txt", 'w') as f:
            f.write('\n'.join(failed_images))
    logger.info(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Generate homography pairs for THED-PV dataset"
    )
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Directory with enhanced 640x512 frames')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for homography pairs')
    parser.add_argument('--num_pairs', type=int, default=8,
                        help='Number of pairs per 640x512 frame (default: 8)')
    parser.add_argument('--patch_size', type=int, default=256,
                        help='Patch size (default: 256)')
    parser.add_argument('--perturbation_range', type=int, nargs=2, default=[15, 50],
                        help='Min and max perturbation in pixels (default: 15 50)')
    parser.add_argument('--overlap_range', type=float, nargs=2, default=[0.25, 0.55],
                        help='Min and max overlap ratio (default: 0.25 0.55)')
    parser.add_argument('--center_bias', type=float, default=0.2,
                        help='Std of the window centre as a fraction of the frame size (default: 0.2)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    
    args = parser.parse_args()
    
    process_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        num_pairs_per_image=args.num_pairs,
        patch_size=args.patch_size,
        perturbation_range=tuple(args.perturbation_range),
        overlap_range=tuple(args.overlap_range),
        center_bias=args.center_bias,
        seed=args.seed
    )


if __name__ == "__main__":
    main()