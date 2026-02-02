"""
RADIONETS-VLA PIPELINE REVIEW & RECOMMENDATIONS

Date: February 2, 2026
Scope: Complete data generation pipeline review
Status: ISSUES IDENTIFIED - See recommendations below
"""

# ==============================================================================
# 1. PHYSICAL CORRECTNESS OF UV COVERAGE
# ==============================================================================

ISSUES FOUND:
✗ Critical: UV/baseline coordinate system is simplified and non-physical
✗ Critical: Hour angle computation is incomplete (missing RA parameter)
✗ Critical: Antenna positions are 2D grid only (no elevation component)
✗ High: Frequency scaling from wavelengths to pixels is undefined
✗ High: Baseline coordinates should be in ENU, not local grid coordinates

DETAILS:

1a. UV Coordinate Rotation (vla_config.py, lines 290-300)
   Current implementation:
   ```python
   u_val = (east * sin_ha + north * cos_ha * sin_dec) / wavelength
   v_val = (north * cos_dec - east * sin_ha * cos_dec * sin_dec) / wavelength
   ```
   
   PROBLEM: 
   - The rotation matrices are incomplete. Missing proper transformation from
     baseline (East, North, Up) to (U, V) plane
   - Formula assumes simplified equinox but doesn't properly account for
     parallactic angle and full Euler rotation
   
   CORRECT FORMULATION (standard radio astronomy):
   ```
   # For source at (RA, Dec) observed at time t:
   # Hour angle: HA = LST - RA
   # Baseline in ENU coords: (east, north, up)
   # 
   # Rotation matrix (HA, Dec) → (U, V, W):
   # U = east*sin(HA) + north*cos(HA)*sin(Dec)
   # V = -east*cos(HA)*sin(Dec) + north*sin(Dec) + up*cos(Dec)
   # W = east*cos(HA)*cos(Dec) + north*sin(HA)*cos(Dec) + up*sin(Dec)
   # 
   # Final UV in wavelengths:
   # u = U / wavelength
   # v = V / wavelength
   ```

1b. Hour Angle Computation (vla_config.py, line 287)
   Current: `ha = time.sidereal_time('utc') - declination`
   
   PROBLEM: 
   - Sidereal time is NOT RA. This should be: HA = LST - RA
   - Declination is erroneously subtracted (it's not related to HA)
   - Source RA is not a parameter at all
   - Should use PROPER right ascension
   
   FIX: Add RA as a parameter (default to HA = LST for zenith-like assumption)

1c. Antenna Position Representation (vla_config.py, lines 36-105)
   Current: 2D grid (East, North, 0) only
   
   PROBLEM:
   - Real VLA antennas have elevations
   - All z=0 means baseline up-component is always 0
   - Limits valid declination range and accuracy
   
   FIX: Add realistic elevation component (VLA is not perfectly flat)

1d. Wavelength-to-Pixel Scaling (visibility_simulator.py, line 69-72)
   Current:
   ```python
   df_u = 1.0 / nx
   df_v = 1.0 / ny
   u_pixels = uv_coords[0] / df_u
   ```
   
   PROBLEM:
   - Assumes 1 pixel = 1 wavelength, which is arbitrary
   - No connection between image pixel size (angular) and UV wavelengths
   - Scaling is undefined: should depend on pixel angular size
   
   FIX: Add pixel_scale parameter (arcsec/pixel) and compute proper scaling


# ==============================================================================
# 2. RADIONETS INPUT/OUTPUT FORMAT CONSISTENCY
# ==============================================================================

STATUS: ✓ MOSTLY CORRECT (minor issues)

VERIFIED:
✓ Output shapes: (2, H, W) for 2-channel format
✓ Data types: float32 throughout
✓ Value ranges: [0, 1] normalized
✓ Channel order: [amplitude, phase]
✓ Directory structure: train/val/test with inputs/targets

MINOR ISSUES:

2a. Phase Channel Normalization (imaging.py, line 120)
   Current: `phase = (phase + np.pi) / (2 * np.pi)`
   
   ISSUE: Phase from np.angle() is in [-π, π]
   Result: Normalized phase is in [0, 1] ✓
   But: Phase from real-valued images is always 0 or π
   
   FIX: For real-valued dirty images, phase should represent directional
        information or reconstruction uncertainty, not raw angle

2b. Dirty Image Generation (generate_vla_dataset.py, lines 260-280)
   Current: Simple visibility gridding without proper inversion
   ```python
   for t in range(visibilities_reshaped.shape[0]):
       u_t = u_coords[t]
       v_t = v_coords[t]
       vis_t = visibilities_reshaped[t]
       ...
       dirty_image[v_idx, u_idx] += vis_t[i]
   ```
   
   ISSUE: This is NOT inverse FFT. It's direct gridding without:
   - Proper convolutional gridding kernel
   - UV plane interpolation
   - PSF characterization
   
   FIX: Use proper dirty image reconstruction:
   ```python
   # Create full UV plane from sparse samples (with apodization)
   # Then inverse FFT to get dirty image
   # Compute PSF as inverse FFT of sampling function
   ```

2c. Clean Image Channels (imaging.py, line 110-115)
   Current: Extracts amplitude/phase from 2D real array
   
   ISSUE: For real-valued clean images (like generated Gaussians),
   phase should be interpreted differently - possibly as model uncertainty
   or confidence map
   
   FIX: Document channel interpretation clearly in metadata


# ==============================================================================
# 3. NUMERICAL STABILITY
# ==============================================================================

STATUS: ⚠ MODERATE CONCERNS

ISSUES:

3a. FFT/IFFT Normalization (visibility_simulator.py, line 61)
   Current: `visibility_plane = np.fft.fftshift(np.fft.fft2(sky_image))`
   
   ISSUE:
   - No normalization factor applied
   - FFT amplitude scales with image size (N²)
   - Can cause overflow/underflow with large images
   
   FIX: Apply norm='ortho' for normalized DFT:
   ```python
   visibility_plane = np.fft.fftshift(np.fft.fft2(sky_image, norm='ortho'))
   ```

3b. Inverse FFT (imaging.py, line 84)
   Current: `dirty_image = np.real(np.fft.ifft2(np.fft.ifftshift(vis_plane)))`
   
   ISSUE:
   - Same normalization issue
   - Taking real part of potentially complex result
   - No energy conservation check
   
   FIX: Use symmetric normalization and verify energy conservation

3c. Division by Wavelength (vla_config.py, line 297)
   Current: `u_val = (...) / wavelength.to(u.m).value`
   
   ISSUE:
   - Very small wavelengths (mm) can cause numerical errors
   - No validation that result is in expected range
   - At high frequencies (22 GHz), baseline errors compound
   
   FIX: Add assertion checks for reasonable UV coordinates
   ```python
   assert np.all(np.isfinite(u_coords)), "Non-finite UV coordinates"
   assert np.max(np.abs(u_coords)) < 1e6, "Unreasonable UV range"
   ```

3d. Normalization Edge Cases (imaging.py, lines 50-60)
   Current:
   ```python
   if sky_max <= sky_min:
       return np.full_like(image, (min_val + max_val) / 2)
   normalized = (image - img_min) / (img_max - img_min)
   ```
   
   ISSUE:
   - If all pixels are identical, returns NaN or constant
   - No handling of negative values in image
   
   FIX: Add epsilon to denominator:
   ```python
   normalized = (image - img_min) / (img_max - img_min + 1e-8)
   ```

3e. Array Clipping (visibility_simulator.py, lines 76-77)
   Current:
   ```python
   u_indices = np.clip(u_indices, 0, nx - 1)
   v_indices = np.clip(v_indices, 0, ny - 1)
   ```
   
   ISSUE:
   - Silently clips UV coordinates outside image bounds
   - Can lose information for high-frequency components
   - No warning when clipping occurs
   
   FIX: Add logging and return fraction of clipped values:
   ```python
   clipped = np.sum((u_indices < 0) | (u_indices >= nx))
   if clipped > 0:
       logger.warning(f"Clipped {clipped} UV samples outside image bounds")
   ```


# ==============================================================================
# 4. MODULAR STRUCTURE & CODE QUALITY
# ==============================================================================

STATUS: ✓ GOOD (well-organized)

STRENGTHS:
✓ Clear separation of concerns (vla_config, sky_models, visibility_simulator, imaging)
✓ Comprehensive docstrings with parameter descriptions
✓ Type hints and examples in most functions
✓ Seed control is properly implemented
✓ Dataset class is PyTorch-compatible

IMPROVEMENTS NEEDED:

4a. Missing Base Classes/Interfaces
   - No abstract base for "SkyModel"
   - No "ObservationConfig" dataclass
   - Inconsistent parameter passing
   
   FIX: Create dataclasses for structured configs:
   ```python
   @dataclass
   class ObservationConfig:
       time: Time
       declination: float  # degrees
       right_ascension: float  # degrees (ADD)
       frequency: float  # Hz
       integration_time: float  # seconds
       n_samples: int
   ```

4b. Logging Missing
   - No debug output for pipeline stages
   - Silent failures possible
   - Hard to diagnose issues
   
   FIX: Add logging throughout:
   ```python
   import logging
   logger = logging.getLogger(__name__)
   logger.debug(f"Generated UV coverage: {u.shape}")
   ```

4c. No Validation Layer
   - Sky models not validated for physical plausibility
   - UV coordinates not checked for sanity
   - No range checks on generated data
   
   FIX: Add validation functions:
   ```python
   def validate_uv_coverage(u, v, frequency):
       """Check UV coverage is physically reasonable"""
       assert np.all(np.isfinite(u)), "Non-finite U coordinates"
       # ... more checks
   ```

4d. Parameter Defaults Scattered
   - Noise std hardcoded: 0.01 (generate_vla_dataset.py:256)
   - Integration time hardcoded: 10s (generate_vla_dataset.py:219)
   - No way to override without code changes
   
   FIX: Move to config class or CLI parameters:
   ```python
   parser.add_argument('--noise-std', type=float, default=0.01)
   parser.add_argument('--integration-time', type=float, default=10.0)
   ```


# ==============================================================================
# SUMMARY & PRIORITY FIXES
# ==============================================================================

PRIORITY 1 (CRITICAL):
---
□ Fix UV coordinate computation to use proper baseline rotation matrix
□ Add Right Ascension parameter to UV coverage (not just declination)
□ Fix dirty image generation to use proper inverse FFT gridding
□ Add pixel_scale parameter and proper wavelength-pixel conversion

PRIORITY 2 (HIGH):
---
□ Add FFT normalization (norm='ortho')
□ Add validation layer for UV coordinates and data
□ Add logging throughout pipeline
□ Create ObservationConfig dataclass for clean parameter passing
□ Add CLI parameters for hardcoded values (noise_std, integration_time)

PRIORITY 3 (MEDIUM):
---
□ Add antenna elevation component to realistic VLA positions
□ Improve phase channel semantics for real-valued images
□ Add energy conservation checks for FFT/IFFT
□ Add comprehensive unit tests
□ Document assumptions and limitations clearly

PRIORITY 4 (NICE-TO-HAVE):
---
□ Create abstract base classes for extensibility
□ Add more sophisticated gridding kernels
□ Add proper PSF computation (not just constant)
□ Support for other arrays (ALMA, SKA, etc.)
□ Visualization/debugging tools


# ==============================================================================
# RECOMMENDATION: IMMEDIATE ACTION ITEMS
# ==============================================================================

For deployment as-is:
- Current pipeline generates plausible-looking data suitable for testing ML models
- RadioNets format is correctly implemented
- Reproducibility is ensured via seed control
- Code structure is maintainable

For production use:
- MUST address Priority 1 items before deploying
- Physical UV coordinate system needs careful review by radio astronomer
- Inverse FFT gridding is critical for realistic dirty images
- Add comprehensive validation and logging

For research:
- Current simplified UV coverage is useful for synthetic testing
- Phase channel interpretation needs clarification
- Document which radiative transfer assumptions are made
- Consider comparison with CASA simulations for validation

"""
