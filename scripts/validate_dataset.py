"""
Dataset Validation and Visualization Script

Loads and visualizes dataset samples, UV coverage, and statistics.

Usage:
    python validate_dataset.py --data-dir ./data --n-samples 3 --output-dir ./validation

"""

import argparse
import numpy as np
import os
from pathlib import Path
import json
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data.radionets_dataset import RadioNetsVLADataset, validate_dataset_format
from src.simulation.vla_config import VLAConfiguration

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not available. Visualization will be skipped.")


class DatasetValidator:
    """
    Validates and visualizes VLA dataset.
    """
    
    def __init__(self, data_dir, output_dir='./validation'):
        """
        Initialize validator.
        
        Parameters
        ----------
        data_dir : str
            Root dataset directory
        output_dir : str, optional
            Output directory for visualizations. Default is './validation'.
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def validate_format(self):
        """
        Validate dataset format and structure.
        
        Returns
        -------
        dict
            Validation results
        """
        print("\n" + "="*70)
        print("DATASET FORMAT VALIDATION")
        print("="*70 + "\n")
        
        results = validate_dataset_format(self.data_dir, num_samples=3)
        
        for msg in results['messages']:
            print(f"  {msg}")
        
        if results['valid']:
            print("\n✓ Dataset format is VALID")
        else:
            print("\n✗ Dataset format has ERRORS")
        
        return results
    
    def print_statistics(self):
        """
        Print dataset statistics.
        """
        print("\n" + "="*70)
        print("DATASET STATISTICS")
        print("="*70 + "\n")
        
        stats = {
            'train': {'n_samples': 0, 'dirty': {}, 'clean': {}},
            'val': {'n_samples': 0, 'dirty': {}, 'clean': {}},
            'test': {'n_samples': 0, 'dirty': {}, 'clean': {}},
        }
        
        for split in ['train', 'val', 'test']:
            try:
                dataset = RadioNetsVLADataset(self.data_dir, split=split)
                n_samples = len(dataset)
                stats[split]['n_samples'] = n_samples
                
                # Sample statistics
                all_dirty = []
                all_clean = []
                
                for idx in range(min(10, n_samples)):  # Use first 10 samples
                    info = dataset.get_sample_info(idx)
                    all_dirty.append(info['dirty'])
                    all_clean.append(info['clean'])
                
                # Aggregate statistics
                if all_dirty:
                    dirty_mins = [d['min'] for d in all_dirty]
                    dirty_maxs = [d['max'] for d in all_dirty]
                    dirty_means = [d['mean'] for d in all_dirty]
                    
                    stats[split]['dirty'] = {
                        'min': np.mean(dirty_mins),
                        'max': np.mean(dirty_maxs),
                        'mean': np.mean(dirty_means),
                    }
                    
                    clean_mins = [c['min'] for c in all_clean]
                    clean_maxs = [c['max'] for c in all_clean]
                    clean_means = [c['mean'] for c in all_clean]
                    
                    stats[split]['clean'] = {
                        'min': np.mean(clean_mins),
                        'max': np.mean(clean_maxs),
                        'mean': np.mean(clean_means),
                    }
            
            except ValueError:
                pass
        
        # Print statistics
        for split in ['train', 'val', 'test']:
            if stats[split]['n_samples'] > 0:
                print(f"{split.upper()} SET ({stats[split]['n_samples']} samples)")
                print(f"  Dirty Image:")
                print(f"    min: {stats[split]['dirty']['min']:.4f}")
                print(f"    max: {stats[split]['dirty']['max']:.4f}")
                print(f"    mean: {stats[split]['dirty']['mean']:.4f}")
                print(f"  Clean Image:")
                print(f"    min: {stats[split]['clean']['min']:.4f}")
                print(f"    max: {stats[split]['clean']['max']:.4f}")
                print(f"    mean: {stats[split]['clean']['mean']:.4f}")
                print()
        
        return stats
    
    def visualize_samples(self, split='train', n_samples=3, seed=42):
        """
        Visualize sample pairs (dirty vs clean).
        
        Parameters
        ----------
        split : str, optional
            Dataset split. Default is 'train'.
        n_samples : int, optional
            Number of samples to visualize. Default is 3.
        seed : int, optional
            Random seed. Default is 42.
        """
        if not HAS_MATPLOTLIB:
            print("Skipping visualization (matplotlib not available)")
            return
        
        print(f"\nVisualizing {n_samples} {split} samples...")
        
        try:
            dataset = RadioNetsVLADataset(self.data_dir, split=split)
        except ValueError:
            print(f"Split '{split}' not available")
            return
        
        np.random.seed(seed)
        sample_indices = np.random.choice(len(dataset), min(n_samples, len(dataset)), replace=False)
        
        for sample_idx, idx in enumerate(sample_indices):
            info = dataset.get_sample_info(idx)
            sample_id = info['sample_id']
            
            # Load arrays
            inputs_path = self.data_dir / split / 'inputs' / f'sample_{sample_id}.npy'
            targets_path = self.data_dir / split / 'targets' / f'sample_{sample_id}.npy'
            
            dirty = np.load(inputs_path)  # (2, H, W)
            clean = np.load(targets_path)  # (2, H, W)
            
            # Create figure
            fig, axes = plt.subplots(2, 4, figsize=(14, 7))
            fig.suptitle(f"Sample {sample_id} ({split})", fontsize=14, fontweight='bold')
            
            # Dirty image
            dirty_amp = dirty[0]  # Amplitude channel
            dirty_phase = dirty[1]  # Phase channel
            
            im1 = axes[0, 0].imshow(dirty_amp, cmap='viridis')
            axes[0, 0].set_title('Dirty: Amplitude')
            axes[0, 0].set_xlabel(f"min={dirty_amp.min():.3f}, max={dirty_amp.max():.3f}")
            plt.colorbar(im1, ax=axes[0, 0])
            
            im2 = axes[0, 1].imshow(dirty_phase, cmap='hsv')
            axes[0, 1].set_title('Dirty: Phase')
            axes[0, 1].set_xlabel(f"min={dirty_phase.min():.3f}, max={dirty_phase.max():.3f}")
            plt.colorbar(im2, ax=axes[0, 1])
            
            # Clean image
            clean_amp = clean[0]  # Amplitude channel
            clean_phase = clean[1]  # Phase channel
            
            im3 = axes[1, 0].imshow(clean_amp, cmap='viridis')
            axes[1, 0].set_title('Clean: Amplitude')
            axes[1, 0].set_xlabel(f"min={clean_amp.min():.3f}, max={clean_amp.max():.3f}")
            plt.colorbar(im3, ax=axes[1, 0])
            
            im4 = axes[1, 1].imshow(clean_phase, cmap='hsv')
            axes[1, 1].set_title('Clean: Phase')
            axes[1, 1].set_xlabel(f"min={clean_phase.min():.3f}, max={clean_phase.max():.3f}")
            plt.colorbar(im4, ax=axes[1, 1])
            
            # Difference (dirty - clean)
            diff_amp = np.abs(dirty_amp - clean_amp)
            im5 = axes[0, 2].imshow(diff_amp, cmap='hot')
            axes[0, 2].set_title('|Dirty - Clean| (Amplitude)')
            axes[0, 2].set_xlabel(f"mean diff={diff_amp.mean():.4f}")
            plt.colorbar(im5, ax=axes[0, 2])
            
            # Histogram
            axes[0, 3].hist(dirty_amp.ravel(), bins=30, alpha=0.5, label='Dirty')
            axes[0, 3].hist(clean_amp.ravel(), bins=30, alpha=0.5, label='Clean')
            axes[0, 3].set_title('Amplitude Distribution')
            axes[0, 3].legend()
            axes[0, 3].set_xlabel('Amplitude')
            axes[0, 3].set_ylabel('Count')
            
            # Statistics text
            stats_text = f"""
            Sample ID: {sample_id}
            
            Dirty Stats:
              Amp: [{dirty_amp.min():.3f}, {dirty_amp.max():.3f}]
              Phase: [{dirty_phase.min():.3f}, {dirty_phase.max():.3f}]
            
            Clean Stats:
              Amp: [{clean_amp.min():.3f}, {clean_amp.max():.3f}]
              Phase: [{clean_phase.min():.3f}, {clean_phase.max():.3f}]
            
            Metadata:
            """
            
            if 'metadata' in info:
                meta = info['metadata']
                if 'observation' in meta:
                    obs = meta['observation']
                    stats_text += f"""
              Config: {meta.get('vla_config', 'N/A')}
              Freq: {obs.get('frequency', 0)/1e9:.2f} GHz
              Dec: {obs.get('declination', 0):.1f}°
              Samples: {obs.get('n_timesteps', 0)}
            """
            
            axes[1, 2].text(0.05, 0.95, stats_text, transform=axes[1, 2].transAxes,
                           fontsize=9, verticalalignment='top', fontfamily='monospace',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            axes[1, 2].axis('off')
            
            axes[1, 3].axis('off')
            
            plt.tight_layout()
            
            # Save figure
            output_path = self.output_dir / f'{split}_sample_{sample_id:06d}.png'
            plt.savefig(output_path, dpi=100, bbox_inches='tight')
            print(f"  Saved: {output_path}")
            plt.close()
    
    def visualize_uv_coverage(self, config='A', n_samples=5):
        """
        Visualize UV coverage for a given configuration.
        
        Parameters
        ----------
        config : str, optional
            VLA configuration. Default is 'A'.
        n_samples : int, optional
            Number of timesteps to visualize. Default is 5.
        """
        if not HAS_MATPLOTLIB:
            print("Skipping UV coverage visualization (matplotlib not available)")
            return
        
        print(f"\nVisualizing UV coverage for configuration {config}...")
        
        vla = VLAConfiguration(config=config)
        
        # Get UV coverage
        u, v = vla.get_uv_coverage(
            obs_time='2023-06-15T12:00:00',
            declination=30.0,
            frequency=1.4e9,
            n_timesteps=n_samples,
            seed=42
        )
        
        # Create figure
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(f"UV Coverage - VLA {config} Configuration", fontsize=14, fontweight='bold')
        
        # Plot UV plane
        u_flat = u.ravel()
        v_flat = v.ravel()
        
        axes[0].scatter(u_flat, v_flat, s=1, alpha=0.5, c='C0')
        axes[0].scatter(-u_flat, -v_flat, s=1, alpha=0.5, c='C0')  # Hermitian symmetry
        axes[0].set_xlabel('U (wavelengths)')
        axes[0].set_ylabel('V (wavelengths)')
        axes[0].set_title('UV Plane Coverage')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_aspect('equal')
        
        # Plot baseline lengths
        baseline_lengths = vla.get_baseline_lengths() / 1000  # km
        
        axes[1].hist(baseline_lengths, bins=20, edgecolor='black', alpha=0.7)
        axes[1].set_xlabel('Baseline Length (km)')
        axes[1].set_ylabel('Count')
        axes[1].set_title('Baseline Length Distribution')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f'uv_coverage_{config}.png'
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        print(f"  Saved: {output_path}")
        plt.close()
        
        # Print coverage statistics
        print(f"\n  UV Coverage Statistics (Config {config}):")
        print(f"    U range: [{u.min():.1f}, {u.max():.1f}] wavelengths")
        print(f"    V range: [{v.min():.1f}, {v.max():.1f}] wavelengths")
        print(f"    N baselines: {len(baseline_lengths)}")
        print(f"    Baseline range: {baseline_lengths.min():.2f} - {baseline_lengths.max():.2f} km")
        print(f"    Mean baseline: {baseline_lengths.mean():.2f} km")
    
    def create_summary_report(self):
        """
        Create a comprehensive validation report.
        """
        print("\n" + "="*70)
        print("CREATING VALIDATION REPORT")
        print("="*70 + "\n")
        
        report = {
            'timestamp': str(np.datetime64('now')),
            'data_dir': str(self.data_dir),
            'output_dir': str(self.output_dir),
        }
        
        # Format validation
        report['format'] = self.validate_format()
        
        # Statistics
        report['statistics'] = self.print_statistics()
        
        # Save report
        report_path = self.output_dir / 'validation_report.json'
        with open(report_path, 'w') as f:
            # Convert numpy types to Python types for JSON serialization
            def convert(obj):
                if isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, dict):
                    return {k: convert(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert(v) for v in obj]
                return obj
            
            json.dump(convert(report), f, indent=2)
        
        print(f"\nValidation report saved to: {report_path}")
        
        return report


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Validate and visualize RadioNets VLA dataset'
    )
    
    parser.add_argument(
        '--data-dir', type=str, required=True,
        help='Root dataset directory'
    )
    parser.add_argument(
        '--output-dir', type=str, default='./validation',
        help='Output directory for visualizations (default: ./validation)'
    )
    parser.add_argument(
        '--n-samples', type=int, default=3,
        help='Number of samples to visualize (default: 3)'
    )
    parser.add_argument(
        '--split', type=str, default='train', choices=['train', 'val', 'test'],
        help='Dataset split to visualize (default: train)'
    )
    parser.add_argument(
        '--vla-config', type=str, default='A', choices=['A', 'B', 'C', 'D'],
        help='VLA configuration for UV coverage plot (default: A)'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed (default: 42)'
    )
    
    args = parser.parse_args()
    
    # Create validator
    validator = DatasetValidator(args.data_dir, args.output_dir)
    
    # Run validation
    print("\n" + "="*70)
    print("RadioNets VLA Dataset Validation")
    print("="*70)
    
    # Format validation
    validator.validate_format()
    
    # Statistics
    validator.print_statistics()
    
    # Visualizations
    if HAS_MATPLOTLIB:
        validator.visualize_samples(
            split=args.split,
            n_samples=args.n_samples,
            seed=args.seed
        )
        validator.visualize_uv_coverage(
            config=args.vla_config,
            n_samples=50
        )
    
    # Summary report
    validator.create_summary_report()
    
    print("\n" + "="*70)
    print("Validation Complete")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
