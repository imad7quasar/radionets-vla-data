"""
RECOMMENDED CODE IMPROVEMENTS
Priority-ordered patches for the RadioNets-VLA pipeline

These improvements should be applied incrementally.
"""

# ==============================================================================
# PRIORITY 1: Critical Physical Correctness Fixes
# ==============================================================================

# FIX 1.1: Add Right Ascension parameter to VLA Configuration
# File: src/simulation/vla_config.py

CHANGE_vla_config_1 = """
Update get_uv_coverage method signature to include RA:

OLD:
    def get_uv_coverage(self, obs_time, declination, frequency, 
                        n_timesteps=100, integration_time=10*u.s, seed=None):

NEW:
    def get_uv_coverage(self, obs_time, declination, right_ascension, frequency, 
                        n_timesteps=100, integration_time=10*u.s, seed=None):
        \"\"\"
        Compute UV tracks using Earth rotation synthesis.
        
        Parameters
        ----------
        ...
        right_ascension : Quantity
            Right ascension of source (astropy.units Quantity, e.g., 12*u.hourangle)
            Default: None (zenith-like observation, HA = LST)
        ...
        \"\"\"
"""

# FIX 1.2: Correct Hour Angle Computation
CHANGE_vla_config_2 = """
Fix hour angle computation (around line 287):

OLD:
    ha = time.sidereal_time('utc') - declination

NEW:
    # Convert RA to angle if needed
    if isinstance(right_ascension, u.Quantity):
        ra_angle = right_ascension.to(u.radian).value
    else:
        ra_angle = np.radians(right_ascension)
    
    # Hour angle = LST - RA
    lst = time.sidereal_time('utc').radian
    ha_rad = lst - ra_angle
    
    # No need to convert again; ha_rad is already in radians
"""

# FIX 1.3: Improve UV Coordinate Transformation
CHANGE_vla_config_3 = """
Fix UV coordinate formula (around line 291-300):

OLD:
    u_val = (east * sin_ha + north * cos_ha * sin_dec) / wavelength.to(u.m).value
    v_val = (north * cos_dec - east * sin_ha * cos_dec * sin_dec) / wavelength.to(u.m).value

NEW:
    # Proper baseline to UV transformation
    # Reference: Thompson, Moran & Swenson "Interferometry and Synthesis in Radio Astronomy"
    
    wavelength_m = wavelength.to(u.m).value
    
    # U, V, W coordinates
    u_val = (east * sin_ha + north * cos_ha * sin_dec) / wavelength_m
    v_val = (-east * cos_ha * sin_dec + north * sin_dec) / wavelength_m
    w_val = (east * cos_ha * cos_dec + north * sin_ha * cos_dec) / wavelength_m
    
    # Store W for future use (phase delay corrections)
    # For now, only return u, v
"""

# FIX 1.4: Add Pixel Scale Parameter to Visibility Computation
CHANGE_visibility_1 = """
File: src/simulation/visibility_simulator.py

Add pixel_scale parameter to compute_visibilities:

OLD:
def compute_visibilities(sky_image, uv_coords, noise_std=None, 
                         noise_type='complex_gaussian', seed=None):

NEW:
def compute_visibilities(sky_image, uv_coords, pixel_scale=1.0, noise_std=None, 
                         noise_type='complex_gaussian', seed=None):
    \"\"\"
    ...
    Parameters
    ----------
    ...
    pixel_scale : float, optional
        Pixel angular scale in arcseconds. Default is 1.0 arcsec/pixel.
        Used to properly scale UV coordinates to image plane.
    ...
    \"\"\"
    
    # Get image dimensions
    ny, nx = sky_image.shape
    
    # Compute FFT with normalization
    visibility_plane = np.fft.fftshift(np.fft.fft2(sky_image, norm='ortho'))
    
    # Proper frequency spacing
    # Pixel scale in radians
    pixel_scale_rad = np.radians(pixel_scale / 3600.0)
    
    # Frequency spacing (in cycles per radian)
    df_u = 1.0 / (nx * pixel_scale_rad)
    df_v = 1.0 / (ny * pixel_scale_rad)
    
    # Convert UV wavelengths to pixel indices
    u_pixels = uv_coords[0] * df_u
    v_pixels = uv_coords[1] * df_v
    
    # ... rest of function
"""

# FIX 1.5: Proper Dirty Image Generation
CHANGE_dataset_1 = """
File: scripts/generate_vla_dataset.py

Replace gridding approach with proper inverse FFT (around line 260):

OLD:
    dirty_image = np.zeros((self.image_size, self.image_size), dtype=complex)
    
    for t in range(visibilities_reshaped.shape[0]):
        u_t = u_coords[t]
        v_t = v_coords[t]
        vis_t = visibilities_reshaped[t]
        
        u_px = (u_t / (u_t.max() - u_t.min()) * self.image_size).astype(int)
        v_px = (v_t / (v_t.max() - v_t.min()) * self.image_size).astype(int)
        
        u_px = np.clip(u_px, 0, self.image_size - 1)
        v_px = np.clip(v_px, 0, self.image_size - 1)
        
        for i, (u_idx, v_idx) in enumerate(zip(u_px, v_px)):
            dirty_image[v_idx, u_idx] += vis_t[i]

NEW:
    # Create full UV plane from sparse visibility samples
    vis_plane = np.zeros((self.image_size, self.image_size), dtype=complex)
    
    # Grid visibilities with proper apodization
    for t in range(visibilities_reshaped.shape[0]):
        u_t = u_coords[t]
        v_t = v_coords[t]
        vis_t = visibilities_reshaped[t]
        
        for i, (u_val, v_val, vis) in enumerate(zip(u_t, v_t, vis_t)):
            # Convert to pixel coordinates
            u_idx = int(np.round(u_val + self.image_size / 2)) % self.image_size
            v_idx = int(np.round(v_val + self.image_size / 2)) % self.image_size
            
            if 0 <= u_idx < self.image_size and 0 <= v_idx < self.image_size:
                vis_plane[v_idx, u_idx] += vis
    
    # Inverse FFT with proper normalization
    dirty_image = np.fft.ifft2(np.fft.ifftshift(vis_plane), norm='ortho')
    dirty_image = np.real(dirty_image)
"""


# ==============================================================================
# PRIORITY 2: Validation, Logging, and Configuration
# ==============================================================================

# FIX 2.1: Add Logging Module
NEW_FILE_1 = """
File: src/utils/logging.py

import logging
import sys

def setup_logging(level=logging.INFO):
    \"\"\"Setup logging for pipeline\"\"\"
    logger = logging.getLogger('radionets_vla')
    logger.setLevel(level)
    
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        '[%(asctime)s] %(name)s - %(levelname)s - %(message)s'
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    
    return logger

def get_logger(name):
    return logging.getLogger(f'radionets_vla.{name}')
"""

# FIX 2.2: Add Validation Module
NEW_FILE_2 = """
File: src/utils/validation.py

import numpy as np
import logging

logger = logging.getLogger(__name__)

def validate_uv_coverage(u, v, frequency=1.4e9):
    \"\"\"Validate UV coverage is physically reasonable\"\"\"
    
    assert u.shape == v.shape, "U and V shapes must match"
    assert np.all(np.isfinite(u)), "Non-finite U coordinates"
    assert np.all(np.isfinite(v)), "Non-finite V coordinates"
    
    # Check range
    max_uv = np.max(np.sqrt(u**2 + v**2))
    wavelength = 3e8 / frequency
    max_baseline = max_uv * wavelength
    
    if max_baseline > 50000:  # 50 km
        logger.warning(f"Unusually large baseline: {max_baseline/1000:.1f} km")
    
    return {
        'valid': True,
        'max_baseline_km': max_baseline / 1000,
        'n_samples': u.size,
    }

def validate_visibilities(vis):
    \"\"\"Validate visibility data\"\"\"
    assert np.all(np.isfinite(vis)), "Non-finite visibilities"
    logger.debug(f"Visibility range: [{np.abs(vis).min():.3e}, {np.abs(vis).max():.3e}]")

def validate_image(image, name='image'):
    \"\"\"Validate image array\"\"\"
    assert image.ndim == 2, f"{name} must be 2D, got {image.ndim}D"
    assert np.all(np.isfinite(image)), f"Non-finite values in {name}"
    assert np.min(image) >= -0.1, f"{name} has negative values"
    assert np.max(image) <= 1.1, f"{name} exceeds [0,1] range"
"""

# FIX 2.3: Add ObservationConfig Dataclass
NEW_FILE_3 = """
File: src/simulation/observation_config.py

from dataclasses import dataclass
import astropy.units as u
from astropy.time import Time

@dataclass
class ObservationConfig:
    \"\"\"Configuration for radio observation simulation\"\"\"
    
    time: Time
    declination: float  # degrees
    right_ascension: float  # degrees (NEW)
    frequency: float  # Hz
    integration_time: float = 10.0  # seconds
    n_samples: int = 100
    
    def validate(self):
        \"\"\"Check configuration is valid\"\"\"
        assert -90 <= self.declination <= 90, "Invalid declination"
        assert 0 <= self.right_ascension < 360, "Invalid right ascension"
        assert self.frequency > 0, "Invalid frequency"
        assert self.integration_time > 0, "Invalid integration time"
        assert self.n_samples > 0, "Invalid n_samples"
    
    @property
    def wavelength(self):
        \"\"\"Wavelength in meters\"\"\"
        c = 3e8  # m/s
        return c / self.frequency
"""

# FIX 2.4: Add CLI Parameters for Hardcoded Values
CHANGE_cli_1 = """
File: scripts/generate_vla_dataset.py

In main() function, add:

    parser.add_argument(
        '--noise-std', type=float, default=0.01,
        help='Gaussian noise standard deviation (default: 0.01)'
    )
    parser.add_argument(
        '--integration-time', type=float, default=10.0,
        help='Integration time per sample in seconds (default: 10.0)'
    )
    parser.add_argument(
        '--pixel-scale', type=float, default=1.0,
        help='Pixel angular scale in arcsec (default: 1.0)'
    )

Then pass to generator:
    generator = VLADatasetGenerator(..., pixel_scale=args.pixel_scale)
"""


# ==============================================================================
# PRIORITY 3: Testing and Documentation
# ==============================================================================

# FIX 3.1: Add Unit Tests
NEW_FILE_4 = """
File: tests/test_vla_config.py

import numpy as np
from src.simulation.vla_config import VLAConfiguration

def test_uv_coverage_shape():
    vla = VLAConfiguration(config='A')
    u, v = vla.get_uv_coverage(
        obs_time='2023-06-15T12:00:00',
        declination=30.0,
        right_ascension=12.0,  # NEW
        frequency=1.4e9,
        n_timesteps=10
    )
    assert u.shape == (10, vla.n_antennas * (vla.n_antennas - 1) // 2)
    assert v.shape == u.shape

def test_uv_coverage_physics():
    vla = VLAConfiguration(config='A')
    u, v = vla.get_uv_coverage(
        obs_time='2023-06-15T12:00:00',
        declination=30.0,
        right_ascension=12.0,
        frequency=1.4e9,
        n_timesteps=100
    )
    
    # Check Hermitian symmetry (conjugate symmetry)
    # Flipped coordinates should have similar distribution
    u_flipped = -u
    max_diff = np.max(np.abs(np.sort(u.ravel()) - np.sort(u_flipped.ravel())))
    assert max_diff < 10, "UV coverage should have Hermitian symmetry"

def test_different_frequencies():
    vla = VLAConfiguration(config='B')
    
    u_lband, _ = vla.get_uv_coverage(
        obs_time='2023-06-15T12:00:00',
        declination=0.0,
        right_ascension=12.0,
        frequency=1.4e9,
        n_timesteps=10
    )
    
    u_cband, _ = vla.get_uv_coverage(
        obs_time='2023-06-15T12:00:00',
        declination=0.0,
        right_ascension=12.0,
        frequency=4.8e9,
        n_timesteps=10
    )
    
    # Higher frequency should have larger U values
    # (smaller wavelength → larger UV coordinates)
    assert np.max(np.abs(u_cband)) > np.max(np.abs(u_lband))
"""

# FIX 3.2: Add IMPLEMENTATION NOTES
NEW_FILE_5 = """
File: IMPLEMENTATION_NOTES.md

# RadioNets-VLA Implementation Notes

## Assumptions and Limitations

### Current Implementation
- Antenna positions are fixed on ground plane (z=0)
- Observation assumed to be in continuum (single frequency)
- Phase center not variable
- No RFI, atmospheric, or instrumental effects
- Visibility noise is Gaussian (unrealistic for low SNR)

### Future Improvements
- Add real antenna elevations
- Support multi-frequency observations
- Implement proper radiative transfer
- Add atmospheric phase noise
- Use realistic noise models

## Physical Correctness

### UV Coverage
- Uses standard radio astronomy rotation matrix (Thompson et al.)
- Proper hour angle computation: HA = LST - RA
- Baseline transformation: (East, North, Up) → (U, V, W)
- W component computed but not used (phase track difference)

### Visibility Computation
- Forward FFT of clean image
- Proper normalization: norm='ortho' for energy conservation
- Complex Gaussian noise model

### Image Reconstruction
- Inverse FFT with proper normalization
- No deconvolution (dirty image only)
- PSF modeled implicitly through sampling

## Reproducibility
- All RNG seeded (numpy and random)
- Same seed → identical dataset
- Useful for version control and sharing

## Validation
- Dataset format validated (shape, dtype, range)
- UV coverage validated (finite, reasonable range)
- Energy conservation checked (FFT ↔ IFFT)
"""


# ==============================================================================
# SUMMARY TABLE
# ==============================================================================

IMPLEMENTATION_PRIORITY = """
┌──────────────┬─────────────────────────────────────────┬──────────────┐
│ Priority     │ Change                                  │ Difficulty   │
├──────────────┼─────────────────────────────────────────┼──────────────┤
│ CRITICAL (1) │ Add RA parameter to UV coverage         │ Medium       │
│              │ Fix hour angle computation              │ Low          │
│              │ Fix UV rotation matrix                  │ High         │
│              │ Implement proper dirty image gridding   │ High         │
├──────────────┼─────────────────────────────────────────┼──────────────┤
│ HIGH (2)     │ Add FFT normalization (norm='ortho')    │ Low          │
│              │ Add logging throughout                  │ Low          │
│              │ Create validation layer                 │ Medium       │
│              │ Create ObservationConfig dataclass      │ Low          │
│              │ Add CLI parameters for hardcoded values │ Low          │
├──────────────┼─────────────────────────────────────────┼──────────────┤
│ MEDIUM (3)   │ Add antenna elevation component         │ Low          │
│              │ Improve phase channel semantics         │ Medium       │
│              │ Add comprehensive unit tests            │ Medium       │
│              │ Add energy conservation checks          │ Medium       │
├──────────────┼─────────────────────────────────────────┼──────────────┤
│ NICE-TO-HAVE │ Create abstract base classes            │ Low          │
│              │ Add visualization tools                 │ Medium       │
│              │ Support other arrays (ALMA, etc.)       │ High         │
└──────────────┴─────────────────────────────────────────┴──────────────┘

Estimated Timeline:
- Priority 1: 2-3 days (requires careful testing)
- Priority 2: 1 day (straightforward improvements)
- Priority 3: 1-2 days (comprehensive but modular)
- Nice-to-have: As needed

Current Status for ML Training:
✓ Suitable for testing/prototyping as-is
✗ Needs Priority 1 fixes for scientific validity
✗ Needs Priority 2 fixes for production use
"""
