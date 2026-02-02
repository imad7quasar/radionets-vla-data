"""
Visibility Simulator Module

Computes interferometric visibilities from sky images using FFT and applies
realistic sampling and noise based on UV coverage.
"""

import numpy as np
from scipy import signal


def compute_visibilities(sky_image, uv_coords, noise_std=None, 
                         noise_type='complex_gaussian', seed=None):
    """
    Compute complex visibilities from a sky image using FFT.
    
    Transforms the sky image into the visibility plane using FFT, applies UV
    sampling based on provided coordinates, and optionally adds noise.
    
    Parameters
    ----------
    sky_image : ndarray
        Clean sky image (2D), shape (height, width). Should be the "ground truth"
        clean component image.
    uv_coords : tuple of ndarray
        (u, v) coordinates specifying which UV plane samples to extract.
        Each array has shape (n_samples,) or (n_timesteps, n_baselines).
        Coordinates should be in units of wavelengths.
    noise_std : float, optional
        Standard deviation of complex Gaussian noise per visibility.
        If None, no noise is added. Default is None.
    noise_type : str, optional
        Type of noise model. Currently supports 'complex_gaussian'.
        Default is 'complex_gaussian'.
    seed : int, optional
        Random seed for noise generation. Default is None.
    
    Returns
    -------
    dict
        Dictionary containing:
        - 'visibilities' : ndarray
            Complex visibilities with noise, same shape as input uv_coords
        - 'visibilities_clean' : ndarray
            Noise-free complex visibilities
        - 'noise' : ndarray or None
            Added noise array (None if noise_std is None)
    
    Notes
    -----
    The visibility plane is computed using FFT with proper scaling. The origin
    of the UV plane is placed at the center for easier indexing.
    
    Examples
    --------
    >>> sky = np.random.randn(64, 64)
    >>> u = np.array([10, 20, 30])
    >>> v = np.array([5, 15, 25])
    >>> vis = compute_visibilities(sky, (u, v), noise_std=0.01, seed=42)
    >>> vis['visibilities'].shape
    (3,)
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Get image dimensions
    ny, nx = sky_image.shape
    
    # Compute FFT (visibility plane)
    # Use fftshift to center zero frequency at image center
    visibility_plane = np.fft.fftshift(np.fft.fft2(sky_image))
    
    # Frequency spacing (in 1/pixels)
    df_u = 1.0 / nx
    df_v = 1.0 / ny
    
    # UV grid in wavelengths (assuming 1 pixel ~ 1 wavelength for now)
    # u, v in wavelengths need to be converted to pixel indices
    u_pixels = uv_coords[0] / df_u
    v_pixels = uv_coords[1] / df_v
    
    # Shift to center
    u_indices = np.array(u_pixels + nx // 2, dtype=int).ravel()
    v_indices = np.array(v_pixels + ny // 2, dtype=int).ravel()
    
    # Clip to valid range
    u_indices = np.clip(u_indices, 0, nx - 1)
    v_indices = np.clip(v_indices, 0, ny - 1)
    
    # Extract visibilities at UV coordinates
    visibilities_clean = visibility_plane[v_indices, u_indices].copy()
    
    # Add noise if specified
    noise = None
    visibilities = visibilities_clean.copy()
    
    if noise_std is not None:
        if noise_type == 'complex_gaussian':
            # Complex Gaussian noise: N(0, std) + i*N(0, std)
            real_noise = np.random.normal(0, noise_std, visibilities.shape)
            imag_noise = np.random.normal(0, noise_std, visibilities.shape)
            noise = real_noise + 1j * imag_noise
            visibilities = visibilities_clean + noise
        else:
            raise ValueError(f"Unknown noise type: {noise_type}")
    
    # Reshape back to original UV coordinates shape
    visibilities = visibilities.reshape(uv_coords[0].shape)
    visibilities_clean = visibilities_clean.reshape(uv_coords[0].shape)
    if noise is not None:
        noise = noise.reshape(uv_coords[0].shape)
    
    return {
        'visibilities': visibilities,
        'visibilities_clean': visibilities_clean,
        'noise': noise,
    }


def apply_uv_sampling_mask(visibilities_plane, u_coords, v_coords, 
                          image_size=None, mask_value=0.0):
    """
    Apply UV sampling mask to visibility plane.
    
    Creates a mask of sampled (unmasked) points in the UV plane based on
    provided UV coordinates. Useful for visualization and analysis of UV coverage.
    
    Parameters
    ----------
    visibilities_plane : ndarray
        2D complex visibility plane from FFT
    u_coords : ndarray
        U coordinates in wavelengths or pixel units
    v_coords : ndarray
        V coordinates in wavelengths or pixel units
    image_size : tuple, optional
        (height, width) of visibility plane. If None, uses input shape.
        Default is None.
    mask_value : float, optional
        Value to set for masked (unsampled) points. Default is 0.0.
    
    Returns
    -------
    ndarray
        Masked visibility plane with same shape as input
    
    Examples
    --------
    >>> vis_plane = np.random.randn(64, 64) + 1j * np.random.randn(64, 64)
    >>> u = np.array([10, 20, 30])
    >>> v = np.array([5, 15, 25])
    >>> masked = apply_uv_sampling_mask(vis_plane, u, v)
    >>> masked.shape
    (64, 64)
    """
    if image_size is None:
        image_size = visibilities_plane.shape
    
    # Create mask (all zeros initially)
    mask = np.zeros(image_size, dtype=bool)
    
    # Get dimensions
    ny, nx = image_size
    
    # Frequency spacing
    df_u = 1.0 / nx
    df_v = 1.0 / ny
    
    # Convert UV coordinates to pixel indices
    u_indices = (np.array(u_coords).ravel() / df_u + nx // 2).astype(int)
    v_indices = (np.array(v_coords).ravel() / df_v + ny // 2).astype(int)
    
    # Clip to valid range
    u_indices = np.clip(u_indices, 0, nx - 1)
    v_indices = np.clip(v_indices, 0, ny - 1)
    
    # Set mask to True at sampled points
    mask[v_indices, u_indices] = True
    
    # Apply mask to visibility plane
    masked_vis = visibilities_plane.copy()
    masked_vis[~mask] = mask_value
    
    return masked_vis


def add_system_noise(visibilities, system_temperature=100.0, 
                     integration_time=10.0, bandwidth=1e6, seed=None):
    """
    Add realistic system noise to visibilities.
    
    Simulates thermal noise from the receiver and background radiation based
    on system parameters.
    
    Parameters
    ----------
    visibilities : ndarray
        Complex visibilities
    system_temperature : float, optional
        System temperature in Kelvin. Default is 100.0 K (typical for VLA at L-band).
    integration_time : float, optional
        Integration time in seconds. Default is 10.0 s.
    bandwidth : float, optional
        Receiver bandwidth in Hz. Default is 1e6 (1 MHz).
    seed : int, optional
        Random seed for reproducibility. Default is None.
    
    Returns
    -------
    ndarray
        Complex visibilities with system noise added
    
    Notes
    -----
    Uses radiometer equation: noise ~ 1/sqrt(2 * BW * tau)
    where BW is bandwidth and tau is integration time.
    
    Examples
    --------
    >>> vis = np.random.randn(100) + 1j * np.random.randn(100)
    >>> vis_noisy = add_system_noise(vis, system_temperature=50.0, seed=42)
    >>> vis_noisy.shape
    (100,)
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Compute noise standard deviation from radiometer equation
    # sigma = Tsys / sqrt(2 * BW * tau)
    k_b = 1.38e-23  # Boltzmann constant
    noise_std = system_temperature / np.sqrt(2 * bandwidth * integration_time)
    
    # Add complex Gaussian noise
    real_noise = np.random.normal(0, noise_std, visibilities.shape)
    imag_noise = np.random.normal(0, noise_std, visibilities.shape)
    thermal_noise = real_noise + 1j * imag_noise
    
    visibilities_noisy = visibilities + thermal_noise
    
    return visibilities_noisy


def visibility_to_dirty_image(visibilities, image_size=64, 
                              uv_coords=None, weight=None):
    """
    Convert sampled visibilities back to dirty image using inverse FFT.
    
    Parameters
    ----------
    visibilities : ndarray
        Complex visibilities (sampled or full plane)
    image_size : int or tuple, optional
        Size of output image. If int, creates square. Default is 64.
    uv_coords : tuple, optional
        (u, v) coordinate arrays if visibilities are sparsely sampled.
        If None, assumes dense visibility plane. Default is None.
    weight : ndarray, optional
        Weighting for visibility plane. Default is None (uniform).
    
    Returns
    -------
    ndarray
        Dirty image (real-valued intensity)
    
    Examples
    --------
    >>> vis = np.random.randn(100) + 1j * np.random.randn(100)
    >>> dirty = visibility_to_dirty_image(vis, image_size=64)
    >>> dirty.shape
    (64, 64)
    """
    if isinstance(image_size, int):
        shape = (image_size, image_size)
    else:
        shape = image_size
    
    # Create visibility plane
    if uv_coords is None:
        # Assume full plane input
        vis_plane = visibilities
    else:
        # Reconstruct from sparse samples
        vis_plane = np.zeros(shape, dtype=complex)
        u_indices = (uv_coords[0].ravel() / shape[1] + shape[1] // 2).astype(int)
        v_indices = (uv_coords[1].ravel() / shape[0] + shape[0] // 2).astype(int)
        u_indices = np.clip(u_indices, 0, shape[1] - 1)
        v_indices = np.clip(v_indices, 0, shape[0] - 1)
        vis_plane[v_indices, u_indices] = visibilities.ravel()
    
    # Apply weighting if provided
    if weight is not None:
        vis_plane = vis_plane * weight
    
    # Inverse FFT to get dirty image
    dirty_image = np.real(np.fft.ifft2(np.fft.ifftshift(vis_plane)))
    
    # Normalize
    dirty_image = dirty_image / np.max(np.abs(dirty_image)) if np.max(np.abs(dirty_image)) > 0 else dirty_image
    
    return dirty_image
