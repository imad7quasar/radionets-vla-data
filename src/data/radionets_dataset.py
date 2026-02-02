"""
PyTorch Dataset Loader for RadioNets

Provides a PyTorch Dataset class for loading generated VLA simulation data
in RadioNets format.
"""

import os
import json
import numpy as np
from pathlib import Path
import torch
from torch.utils.data import Dataset


class RadioNetsVLADataset(Dataset):
    """
    PyTorch Dataset for RadioNets VLA simulation data.
    
    Loads dirty (input) and clean (target) images in the RadioNets format:
    - Input (dirty image): shape (2, H, W), channels [amplitude, phase]
    - Target (clean image): shape (2, H, W), channels [amplitude, phase]
    - All values in float32, normalized to [0, 1]
    """
    
    def __init__(self, data_dir, split='train', transform=None, return_meta=False):
        """
        Initialize RadioNets VLA Dataset.
        
        Parameters
        ----------
        data_dir : str or Path
            Root directory containing train/val/test splits
        split : str, optional
            Dataset split ('train', 'val', 'test'). Default is 'train'.
        transform : callable, optional
            Optional transforms to apply. Default is None.
        return_meta : bool, optional
            Whether to return metadata along with images. Default is False.
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.return_meta = return_meta
        
        self.split_dir = self.data_dir / split
        self.inputs_dir = self.split_dir / 'inputs'
        self.targets_dir = self.split_dir / 'targets'
        
        # Validate split directory
        if not self.inputs_dir.exists() or not self.targets_dir.exists():
            raise ValueError(f"Split '{split}' not found in {self.data_dir}")
        
        # Find all samples
        self.sample_ids = self._find_samples()
        
        if len(self.sample_ids) == 0:
            raise ValueError(f"No samples found in {self.split_dir}")
    
    def _find_samples(self):
        """Find all sample IDs in the split directory."""
        sample_ids = set()
        
        # Look for input files
        for input_file in self.inputs_dir.glob('sample_*.npy'):
            sample_id = input_file.stem.replace('sample_', '')
            sample_ids.add(sample_id)
        
        return sorted(list(sample_ids))
    
    def __len__(self):
        """Get dataset size."""
        return len(self.sample_ids)
    
    def __getitem__(self, idx):
        """
        Get a dataset item.
        
        Parameters
        ----------
        idx : int
            Sample index
        
        Returns
        -------
        dict or tuple
            If return_meta=False, returns (dirty, clean)
            If return_meta=True, returns {
                'dirty': dirty image (2, H, W),
                'clean': clean image (2, H, W),
                'metadata': metadata dict
            }
        """
        sample_id = self.sample_ids[idx]
        
        # Load images
        dirty_path = self.inputs_dir / f'sample_{sample_id}.npy'
        clean_path = self.targets_dir / f'sample_{sample_id}.npy'
        
        dirty = np.load(dirty_path).astype(np.float32)
        clean = np.load(clean_path).astype(np.float32)
        
        # Validate shapes
        assert dirty.shape == clean.shape, \
            f"Shape mismatch: dirty {dirty.shape} != clean {clean.shape}"
        assert dirty.ndim == 3 and dirty.shape[0] == 2, \
            f"Expected shape (2, H, W), got {dirty.shape}"
        
        # Apply transforms if provided
        if self.transform is not None:
            dirty = self.transform(dirty)
            clean = self.transform(clean)
        
        # Convert to torch tensors
        dirty_tensor = torch.from_numpy(dirty)
        clean_tensor = torch.from_numpy(clean)
        
        if self.return_meta:
            # Load metadata
            meta_path = self.split_dir / f'sample_{sample_id}_meta.json'
            metadata = {}
            if meta_path.exists():
                with open(meta_path, 'r') as f:
                    metadata = json.load(f)
            
            return {
                'dirty': dirty_tensor,
                'clean': clean_tensor,
                'metadata': metadata,
                'sample_id': sample_id,
            }
        else:
            return dirty_tensor, clean_tensor
    
    def get_sample_info(self, idx):
        """
        Get detailed information about a sample.
        
        Parameters
        ----------
        idx : int
            Sample index
        
        Returns
        -------
        dict
            Information including metadata, shapes, value ranges, etc.
        """
        sample_id = self.sample_ids[idx]
        
        dirty_path = self.inputs_dir / f'sample_{sample_id}.npy'
        clean_path = self.targets_dir / f'sample_{sample_id}.npy'
        
        dirty = np.load(dirty_path)
        clean = np.load(clean_path)
        
        info = {
            'sample_id': sample_id,
            'dirty': {
                'shape': dirty.shape,
                'dtype': str(dirty.dtype),
                'min': float(dirty.min()),
                'max': float(dirty.max()),
                'mean': float(dirty.mean()),
            },
            'clean': {
                'shape': clean.shape,
                'dtype': str(clean.dtype),
                'min': float(clean.min()),
                'max': float(clean.max()),
                'mean': float(clean.mean()),
            },
        }
        
        # Load metadata
        meta_path = self.split_dir / f'sample_{sample_id}_meta.json'
        if meta_path.exists():
            with open(meta_path, 'r') as f:
                info['metadata'] = json.load(f)
        
        return info


def load_vla_datasets(data_dir, batch_size=32, num_workers=0, 
                     return_meta=False, shuffle_train=True):
    """
    Create PyTorch DataLoaders for all splits.
    
    Parameters
    ----------
    data_dir : str or Path
        Root dataset directory
    batch_size : int, optional
        Batch size. Default is 32.
    num_workers : int, optional
        Number of data loading workers. Default is 0.
    return_meta : bool, optional
        Whether to return metadata. Default is False.
    shuffle_train : bool, optional
        Whether to shuffle training set. Default is True.
    
    Returns
    -------
    dict
        Dictionary with keys 'train', 'val', 'test' containing DataLoaders
    """
    dataloaders = {}
    
    for split in ['train', 'val', 'test']:
        try:
            dataset = RadioNetsVLADataset(
                data_dir, split=split, return_meta=return_meta
            )
            
            dataloader = torch.utils.data.DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(shuffle_train and split == 'train'),
                num_workers=num_workers,
                pin_memory=True,
            )
            
            dataloaders[split] = dataloader
            print(f"Loaded {split} set: {len(dataset)} samples")
        
        except ValueError as e:
            print(f"Warning: {e}")
            continue
    
    return dataloaders


def validate_dataset_format(data_dir, num_samples=5):
    """
    Validate dataset format and shapes.
    
    Parameters
    ----------
    data_dir : str or Path
        Root dataset directory
    num_samples : int, optional
        Number of samples to validate. Default is 5.
    
    Returns
    -------
    dict
        Validation results
    """
    results = {
        'valid': True,
        'messages': [],
        'samples': {},
    }
    
    data_dir = Path(data_dir)
    
    # Check manifest
    manifest_path = data_dir / 'manifest.json'
    if manifest_path.exists():
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
        results['manifest'] = manifest
    else:
        results['messages'].append("Warning: manifest.json not found")
    
    # Validate each split
    for split in ['train', 'val', 'test']:
        try:
            dataset = RadioNetsVLADataset(data_dir, split=split)
            results['samples'][split] = []
            
            for idx in range(min(num_samples, len(dataset))):
                info = dataset.get_sample_info(idx)
                results['samples'][split].append(info)
                
                # Check format
                if info['dirty']['shape'][0] != 2:
                    results['valid'] = False
                    results['messages'].append(
                        f"{split} sample {idx}: dirty image has wrong channel count"
                    )
                
                if info['dirty']['dtype'] != 'float32':
                    results['valid'] = False
                    results['messages'].append(
                        f"{split} sample {idx}: dtype is {info['dirty']['dtype']}, expected float32"
                    )
                
                if info['dirty']['min'] < 0 or info['dirty']['max'] > 1:
                    results['valid'] = False
                    results['messages'].append(
                        f"{split} sample {idx}: values out of [0,1] range: [{info['dirty']['min']}, {info['dirty']['max']}]"
                    )
        
        except ValueError:
            results['messages'].append(f"Split '{split}' not found")
    
    if results['valid']:
        results['messages'].append("✓ Dataset format is valid")
    
    return results
