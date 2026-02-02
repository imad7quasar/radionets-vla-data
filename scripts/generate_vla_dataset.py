"""
VLA Dataset Generation Script

Generates a complete RadioNets-compatible dataset with VLA simulated data.
Produces dirty images (inputs) and ground truth clean images (targets).

Usage:
    python generate_vla_dataset.py --n-samples 1000 --config A --output-dir ./data

"""

import argparse
import numpy as np
import random
import os
from pathlib import Path
from datetime import datetime
import sys
import json

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.simulation.vla_config import VLAConfiguration
from src.simulation.sky_models import (
    gaussian_source, multi_gaussian_sources, 
    jet_like_structure, complex_source_field
)
from src.simulation.visibility_simulator import compute_visibilities, add_system_noise
from src.simulation.imaging import create_radionets_dataset_item

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


class VLADatasetGenerator:
    """
    Generate VLA simulated dataset for RadioNets training.
    
    Orchestrates the complete pipeline:
    1. Generate random sky models
    2. Compute UV coverage for given VLA configuration
    3. Simulate visibilities
    4. Create dirty and clean images
    5. Save in RadioNets format
    
    Notes
    -----
    Implements full random seed control for reproducibility across NumPy
    and Python's random module. Each sample can be generated reproducibly
    by seeding with sample_id + seed_offset.
    """
    
    def __init__(self, config='A', image_size=64, output_dir='./data', seed=None):
        """
        Initialize dataset generator.
        
        Parameters
        ----------
        config : str, optional
            VLA configuration ('A', 'B', 'C', 'D'). Default is 'A'.
        image_size : int, optional
            Size of output images. Default is 64.
        output_dir : str, optional
            Root output directory. Default is './data'.
        seed : int, optional
            Global random seed for reproducibility. Default is None (unseeded).
            If provided, all random operations will be deterministic.
        """
        self.config = config
        self.image_size = image_size
        self.output_dir = Path(output_dir)
        self.vla = VLAConfiguration(config=config)
        self.debug_samples = []  # Store samples for quick-look plots
        self.seed = seed
        
        # Set global seeds if provided
        if seed is not None:
            self.set_seed(seed)
        
        # Create output directories
        self._create_output_dirs()
    
    @staticmethod
    def set_seed(seed):
        """
        Set random seeds for reproducibility.
        
        Seeds both NumPy and Python's random module to ensure all stochastic
        operations are reproducible.
        
        Parameters
        ----------
        seed : int
            Random seed value
        """
        np.random.seed(seed)
        random.seed(seed)
    
    def _get_sample_seed(self, sample_id):
        """
        Get deterministic seed for a specific sample.
        
        Parameters
        ----------
        sample_id : int
            Sample identifier
        
        Returns
        -------
        int
            Seed value (self.seed + sample_id if seed is set, else None)
        """
        if self.seed is not None:
            return self.seed + sample_id
        return None
    
    def _create_output_dirs(self):
        """Create output directory structure."""
        for split in ['train', 'val', 'test']:
            for subdir in ['inputs', 'targets']:
                path = self.output_dir / split / subdir
                path.mkdir(parents=True, exist_ok=True)
                print(f"Created directory: {path}")
    
    def _select_sky_model(self, seed=None):
        """
        Randomly select and generate a sky model.
        
        Parameters
        ----------
        seed : int, optional
            Random seed for reproducibility
        
        Returns
        -------
        ndarray
            Sky model image, shape (image_size, image_size)
        """
        if seed is not None:
            VLADatasetGenerator.set_seed(seed)
        
        # Randomly choose sky model type
        model_type = np.random.choice([
            'single_gaussian',
            'multi_gaussian',
            'jet_like',
            'complex_field'
        ])
        
        if model_type == 'single_gaussian':
            sky = gaussian_source(
                image_size=self.image_size,
                amplitude=np.random.uniform(0.5, 1.0),
                sigma=np.random.uniform(1.5, 3.0),
                seed=seed
            )
        
        elif model_type == 'multi_gaussian':
            sky = multi_gaussian_sources(
                n_sources=np.random.randint(2, 6),
                image_size=self.image_size,
                amplitude_range=(0.3, 1.0),
                sigma_range=(1.0, 3.0),
                seed=seed
            )
        
        elif model_type == 'jet_like':
            sky = jet_like_structure(
                image_size=self.image_size,
                brightness=np.random.uniform(0.5, 1.0),
                core_size=np.random.uniform(1.5, 3.0),
                jet_length=np.random.uniform(12, 25),
                jet_width=np.random.uniform(1.5, 3.0),
                angle=np.random.uniform(0, 180),
                seed=seed
            )
        
        else:  # complex_field
            sky = complex_source_field(
                image_size=self.image_size,
                n_point_sources=np.random.randint(1, 4),
                n_extended=np.random.randint(1, 3),
                seed=seed
            )
        
        return sky
    
    def _generate_observation_params(self, seed=None):
        """
        Generate random observation parameters.
        
        Parameters
        ----------
        seed : int, optional
            Random seed for reproducibility
        
        Returns
        -------
        dict
            Observation parameters
        """
        if seed is not None:
            VLADatasetGenerator.set_seed(seed)
        
        obs_time = datetime(2023, 6, 15, 12, 0, 0).isoformat()
        declination = np.random.uniform(-30, 30)  # degrees
        frequency = np.random.choice([1.4, 4.8, 10.5, 22.0]) * 1e9  # Hz
        
        return {
            'obs_time': obs_time,
            'declination': declination,
            'frequency': frequency,
            'integration_time': 10.0,  # seconds
            'n_timesteps': np.random.randint(50, 150),
        }
    
    def generate_sample(self, sample_id, seed=None):
        """
        Generate a single dataset sample.
        
        Parameters
        ----------
        sample_id : int
            Sample identifier
        seed : int, optional
            Random seed for reproducibility. If not provided but the generator
            was initialized with a seed, uses sample_id + generator seed.
        
        Returns
        -------
        dict
            Dataset item with 'dirty', 'clean', 'psf', and metadata
        """
        # Use provided seed or derive from generator seed + sample_id
        if seed is None and self.seed is not None:
            seed = self._get_sample_seed(sample_id)
        
        if seed is not None:
            VLADatasetGenerator.set_seed(seed)
        
        # Generate sky model (ground truth)
        clean_image = self._select_sky_model(seed=seed)
        
        # Generate observation parameters
        obs_params = self._generate_observation_params(seed=seed)
        
        # Generate UV coverage
        u_coords, v_coords = self.vla.get_uv_coverage(
            obs_time=obs_params['obs_time'],
            declination=obs_params['declination'],
            frequency=obs_params['frequency'],
            n_timesteps=obs_params['n_timesteps'],
            seed=seed
        )
        
        # Flatten UV coordinates for visibility computation
        u_flat = u_coords.ravel()
        v_flat = v_coords.ravel()
        
        # Compute visibilities
        vis_result = compute_visibilities(
            clean_image,
            (u_flat, v_flat),
            noise_std=0.01,  # Add noise
            seed=seed
        )
        
        visibilities_noisy = vis_result['visibilities']
        visibilities_clean = vis_result['visibilities_clean']
        
        # Optionally add system noise
        # visibilities_noisy = add_system_noise(visibilities_noisy, seed=seed)
        
        # Create dirty image from visibilities
        # Reshape visibilities back to time-baseline grid for proper imaging
        visibilities_reshaped = visibilities_noisy.reshape(u_coords.shape)
        
        # Simple dirty image: inverse FFT of sampled visibilities
        dirty_image = np.zeros((self.image_size, self.image_size), dtype=complex)
        
        # Grid visibilities to image plane (simplified)
        for t in range(visibilities_reshaped.shape[0]):
            u_t = u_coords[t]
            v_t = v_coords[t]
            vis_t = visibilities_reshaped[t]
            
            # Scale UV to pixel coordinates
            u_px = (u_t / (u_t.max() - u_t.min()) * self.image_size).astype(int)
            v_px = (v_t / (v_t.max() - v_t.min()) * self.image_size).astype(int)
            
            u_px = np.clip(u_px, 0, self.image_size - 1)
            v_px = np.clip(v_px, 0, self.image_size - 1)
            
            for i, (u_idx, v_idx) in enumerate(zip(u_px, v_px)):
                dirty_image[v_idx, u_idx] += vis_t[i]
        
        # Normalize
        if np.abs(dirty_image).max() > 0:
            dirty_image = dirty_image / np.abs(dirty_image).max()
        
        # Format as RadioNets dataset item
        dataset_item = create_radionets_dataset_item(
            dirty_image=dirty_image,
            clean_image=clean_image,
            image_size=self.image_size,
            normalize=True
        )
        
        # Add metadata
        dataset_item['metadata'] = {
            'sample_id': sample_id,
            'vla_config': self.config,
            'observation': obs_params,
            'seed': seed,
        }
        
        return dataset_item
    
    def save_sample(self, dataset_item, sample_id, split='train'):
        """
        Save a dataset sample to disk.
        
        Ensures all arrays are float32 for PyTorch compatibility.
        
        Parameters
        ----------
        dataset_item : dict
            Dataset item from generate_sample()
        sample_id : int
            Sample identifier
        split : str, optional
            Dataset split ('train', 'val', 'test'). Default is 'train'.
        """
        split_dir = self.output_dir / split
        
        # Ensure float32 for all arrays
        dirty_array = np.asarray(dataset_item['dirty'], dtype=np.float32)
        clean_array = np.asarray(dataset_item['clean'], dtype=np.float32)
        psf_array = np.asarray(dataset_item['psf'], dtype=np.float32)
        
        # Validate shapes
        assert dirty_array.shape[0] == 2, f"Dirty shape {dirty_array.shape} - first dim must be 2 (channels)"
        assert clean_array.shape[0] == 2, f"Clean shape {clean_array.shape} - first dim must be 2 (channels)"
        assert len(psf_array.shape) == 2, f"PSF shape {psf_array.shape} - must be 2D"
        
        # Save dirty image (input) - shape (2, H, W)
        dirty_path = split_dir / 'inputs' / f'sample_{sample_id:06d}.npy'
        np.save(dirty_path, dirty_array)
        
        # Save clean image (target) - shape (2, H, W)
        clean_path = split_dir / 'targets' / f'sample_{sample_id:06d}.npy'
        np.save(clean_path, clean_array)
        
        # Save PSF - shape (H, W)
        psf_path = split_dir / 'targets' / f'sample_{sample_id:06d}_psf.npy'
        np.save(psf_path, psf_array)
        
        # Save metadata
        meta_path = split_dir / f'sample_{sample_id:06d}_meta.json'
        with open(meta_path, 'w') as f:
            # Convert metadata to JSON-serializable format
            meta = {
                'sample_id': dataset_item['metadata']['sample_id'],
                'vla_config': dataset_item['metadata']['vla_config'],
                'observation': {
                    'obs_time': dataset_item['metadata']['observation']['obs_time'],
                    'declination': float(dataset_item['metadata']['observation']['declination']),
                    'frequency': float(dataset_item['metadata']['observation']['frequency']),
                    'integration_time': float(dataset_item['metadata']['observation']['integration_time']),
                    'n_timesteps': int(dataset_item['metadata']['observation']['n_timesteps']),
                },
                'seed': dataset_item['metadata']['seed'],
                'array_info': {
                    'dirty_shape': list(dirty_array.shape),
                    'dirty_dtype': str(dirty_array.dtype),
                    'clean_shape': list(clean_array.shape),
                    'clean_dtype': str(clean_array.dtype),
                    'psf_shape': list(psf_array.shape),
                    'psf_dtype': str(psf_array.dtype),
                },
            }
            json.dump(meta, f, indent=2)
    
    def generate_dataset(self, n_samples=100, train_split=0.8, 
                        val_split=0.1, test_split=0.1, 
                        seed_start=0, verbose=True):
        """
        Generate complete dataset with train/val/test splits.
        
        Parameters
        ----------
        n_samples : int, optional
            Total number of samples to generate. Default is 100.
        train_split : float, optional
            Fraction for training set. Default is 0.8.
        val_split : float, optional
            Fraction for validation set. Default is 0.1.
        test_split : float, optional
            Fraction for test set. Default is 0.1.
        seed_start : int, optional
            Starting seed value. Default is 0.
        verbose : bool, optional
            Print progress. Default is True.
        
        Returns
        -------
        dict
            Summary statistics
        """
        # Calculate split sizes
        n_train = int(n_samples * train_split)
        n_val = int(n_samples * val_split)
        n_test = n_samples - n_train - n_val
        
        splits = {
            'train': n_train,
            'val': n_val,
            'test': n_test,
        }
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"Generating VLA Dataset")
            print(f"{'='*60}")
            print(f"Configuration: {self.config}")
            print(f"Image size: {self.image_size}x{self.image_size}")
            print(f"Total samples: {n_samples}")
            print(f"  Train: {n_train} ({train_split*100:.0f}%)")
            print(f"  Val: {n_val} ({val_split*100:.0f}%)")
            print(f"  Test: {n_test} ({test_split*100:.0f}%)")
            print(f"{'='*60}\n")
        
        sample_id = 0
        stats = {
            'total': n_samples,
            'generated': 0,
            'failed': 0,
            'splits': {},
        }
        
        for split, n_split in splits.items():
            if verbose:
                print(f"Generating {split} set ({n_split} samples)...")
            
            stats['splits'][split] = {'total': n_split, 'generated': 0}
            
            for i in range(n_split):
                try:
                    seed = seed_start + sample_id
                    
                    # Generate sample
                    dataset_item = self.generate_sample(sample_id, seed=seed)
                    
                    # Store for debug plots
                    self.debug_samples.append({
                        'id': sample_id,
                        'split': split,
                        'item': dataset_item,
                    })
                    
                    # Save sample
                    self.save_sample(dataset_item, sample_id, split=split)
                    
                    stats['generated'] += 1
                    stats['splits'][split]['generated'] += 1
                    sample_id += 1
                    
                    if verbose and (i + 1) % max(1, n_split // 10) == 0:
                        print(f"  {split}: {i + 1}/{n_split} samples generated")
                
                except Exception as e:
                    stats['failed'] += 1
                    if verbose:
                        print(f"  ERROR sample {sample_id}: {e}")
                    continue
        
        # Save dataset manifest
        manifest = {
            'dataset_info': {
                'total_samples': n_samples,
                'generated': stats['generated'],
                'failed': stats['failed'],
                'image_size': self.image_size,
                'vla_config': self.config,
                'generation_time': datetime.now().isoformat(),
            },
            'splits': stats['splits'],
        }
        
        manifest_path = self.output_dir / 'manifest.json'
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"Dataset Generation Complete")
            print(f"{'='*60}")
            print(f"Total generated: {stats['generated']}/{n_samples}")
            print(f"Total failed: {stats['failed']}/{n_samples}")
            print(f"Output directory: {self.output_dir}")
            print(f"Manifest: {manifest_path}")
            print(f"{'='*60}\n")
        
        return stats
    
    def save_debug_plots(self, output_dir=None, max_samples=10):
        """
        Save quick-look plots for debugging.
        
        Creates visualizations of generated samples for quick validation.
        
        Parameters
        ----------
        output_dir : str, optional
            Directory to save plots. Default is output_dir/debug_plots
        max_samples : int, optional
            Maximum number of samples to plot. Default is 10.
        """
        if not HAS_MATPLOTLIB:
            print("Warning: matplotlib not available for debug plots")
            return
        
        if output_dir is None:
            output_dir = self.output_dir / 'debug_plots'
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nGenerating debug plots ({min(len(self.debug_samples), max_samples)} samples)...")
        
        for idx, sample_data in enumerate(self.debug_samples[:max_samples]):
            sample_id = sample_data['id']
            split = sample_data['split']
            item = sample_data['item']
            
            # Create figure
            fig, axes = plt.subplots(2, 3, figsize=(12, 8))
            fig.suptitle(f"Sample {sample_id} ({split})", fontsize=14, fontweight='bold')
            
            # Dirty image
            dirty = item['dirty']
            dirty_amp = dirty[0]
            dirty_phase = dirty[1]
            
            im1 = axes[0, 0].imshow(dirty_amp, cmap='viridis')
            axes[0, 0].set_title('Dirty: Amplitude')
            axes[0, 0].set_ylabel(f"[{dirty_amp.min():.2f}, {dirty_amp.max():.2f}]")
            plt.colorbar(im1, ax=axes[0, 0])
            
            im2 = axes[0, 1].imshow(dirty_phase, cmap='hsv')
            axes[0, 1].set_title('Dirty: Phase')
            axes[0, 1].set_ylabel(f"[{dirty_phase.min():.2f}, {dirty_phase.max():.2f}]")
            plt.colorbar(im2, ax=axes[0, 1])
            
            # Clean image
            clean = item['clean']
            clean_amp = clean[0]
            clean_phase = clean[1]
            
            im3 = axes[1, 0].imshow(clean_amp, cmap='viridis')
            axes[1, 0].set_title('Clean: Amplitude')
            axes[1, 0].set_ylabel(f"[{clean_amp.min():.2f}, {clean_amp.max():.2f}]")
            plt.colorbar(im3, ax=axes[1, 0])
            
            im4 = axes[1, 1].imshow(clean_phase, cmap='hsv')
            axes[1, 1].set_title('Clean: Phase')
            axes[1, 1].set_ylabel(f"[{clean_phase.min():.2f}, {clean_phase.max():.2f}]")
            plt.colorbar(im4, ax=axes[1, 1])
            
            # PSF
            psf = item['psf']
            im5 = axes[0, 2].imshow(psf, cmap='gray')
            axes[0, 2].set_title('PSF (Point Spread Function)')
            axes[0, 2].set_ylabel(f"[{psf.min():.2f}, {psf.max():.2f}]")
            plt.colorbar(im5, ax=axes[0, 2])
            
            # Metadata
            meta_text = f"""
            Sample ID: {sample_id}
            Config: {item['metadata']['vla_config']}
            
            Observation:
              Declination: {item['metadata']['observation']['declination']:.1f}°
              Frequency: {item['metadata']['observation']['frequency']/1e9:.2f} GHz
              Timesteps: {item['metadata']['observation']['n_timesteps']}
            
            Array Info:
              Dirty: {item['dirty'].shape}
              Clean: {item['clean'].shape}
              dtype: {item['dirty'].dtype}
            """
            
            axes[1, 2].text(0.05, 0.95, meta_text, transform=axes[1, 2].transAxes,
                           fontsize=9, verticalalignment='top', fontfamily='monospace',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
            axes[1, 2].axis('off')
            
            plt.tight_layout()
            
            # Save
            output_path = output_dir / f'sample_{sample_id:06d}_{split}.png'
            plt.savefig(output_path, dpi=100, bbox_inches='tight')
            print(f"  Saved: {output_path.name}")
            plt.close()
        
        print(f"Debug plots saved to: {output_dir}\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Generate VLA simulated dataset for RadioNets'
    )
    
    parser.add_argument(
        '--n-samples', type=int, default=100,
        help='Total number of samples to generate (default: 100)'
    )
    parser.add_argument(
        '--config', type=str, default='A', choices=['A', 'B', 'C', 'D'],
        help='VLA configuration (default: A)'
    )
    parser.add_argument(
        '--image-size', type=int, default=64,
        help='Output image size (default: 64)'
    )
    parser.add_argument(
        '--output-dir', type=str, default='./data',
        help='Output directory (default: ./data)'
    )
    parser.add_argument(
        '--train-split', type=float, default=0.8,
        help='Training set fraction (default: 0.8)'
    )
    parser.add_argument(
        '--val-split', type=float, default=0.1,
        help='Validation set fraction (default: 0.1)'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed for reproducibility (default: 42). Set to ensure all '
             'stochastic operations are deterministic across NumPy and random modules.'
    )
    parser.add_argument(
        '--debug', action='store_true',
        help='Debug mode: generate only 10 samples and save quick-look plots'
    )
    
    args = parser.parse_args()
    
    # Override samples if debug mode
    n_samples = 10 if args.debug else args.n_samples
    
    # Create generator with seed control
    generator = VLADatasetGenerator(
        config=args.config,
        image_size=args.image_size,
        output_dir=args.output_dir,
        seed=args.seed  # Pass seed to generator for full control
    )
    
    # Calculate test split
    test_split = 1.0 - args.train_split - args.val_split
    
    # Generate dataset
    stats = generator.generate_dataset(
        n_samples=n_samples,
        train_split=args.train_split,
        val_split=args.val_split,
        test_split=test_split,
        seed_start=args.seed,
        verbose=True
    )
    
    # Save debug plots if in debug mode
    if args.debug:
        generator.save_debug_plots(
            output_dir=Path(args.output_dir) / 'debug_plots'
        )


if __name__ == '__main__':
    main()
