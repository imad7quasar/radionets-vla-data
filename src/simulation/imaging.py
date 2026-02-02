"""
Imaging Module

Functions to reconstruct images from visibilities and format them according
to RadioNets input specifications (dirty beam + amplitude/phase channels).
"""

import numpy as np
from scipy import signal
from scipy.ndimage import convolve


def create_dirty_image(visibilities, image_size=64, uv_weights=None):
    """
    Create dirty image from visibilities using inverse FFT.
    
    Transforms visibility plane (or sampled visibilities) back to image space
    using inverse FFT, accounting for sampling and weighting.
    
    Parameters
    ----------
    visibilities : ndarray
        Complex visibilities. Can be:
        - 2D array: full visibility plane, shape (ny, nx)
        - 1D/higher-D array: sparse samples (will be gridded)
    image_size : int or tuple, optional
        Output image size. If int, creates square (image_size, image_size).
        Default is 64.
    uv_weights : ndarray, optional
        Weighting in UV plane (e.g., for natural or uniform weighting).
        Must match visibility plane dimensions. Default is None (uniform).
    
    Returns
    -------
    ndarray
        Dirty image (complex-valued), shape (image_size, image_size)
    
    Examples
    --------
    >>> vis = np.random.randn(64, 64) + 1j * np.random.randn(64, 64)
    >>> dirty = create_dirty_image(vis, image_size=64)
    >>> dirty.shape
    (64, 64)
    """
    if isinstance(image_size, int):
        shape = (image_size, image_size)
    else:
        shape = image_size
    
    # Handle different visibility array shapes
    vis_array = np.asarray(visibilities)
    
    if vis_array.ndim == 2:
        # Full visibility plane provided
        vis_plane = vis_array
    else:
        # Sparse samples - would need gridding, for now handle 1D
        # This is simplified; full implementation would use gridding
        vis_plane = np.zeros(shape, dtype=complex)
        # In practice, would use vis_array with uv_coords to grid
        return None  # Placeholder
    
    # Ensure correct size
    if vis_plane.shape != shape:
        # Pad or crop as needed
        if vis_plane.shape[0] < shape[0] or vis_plane.shape[1] < shape[1]:
            padded = np.zeros(shape, dtype=complex)
            padded[:vis_plane.shape[0], :vis_plane.shape[1]] = vis_plane
            vis_plane = padded
        else:
            vis_plane = vis_plane[:shape[0], :shape[1]]
    
    # Apply weighting if provided
    if uv_weights is not None:
        vis_plane = vis_plane * uv_weights
    
    # Inverse FFT: from frequency to image domain
    # ifftshift moves zero frequency from center to corner for ifft2
    dirty_image = np.fft.ifft2(np.fft.ifftshift(vis_plane))
    
    # Take real part (proper inverse FFT of Hermitian-symmetric input gives real)
    # but keep complex for phase information
    dirty_image = np.real(dirty_image)
    
    return dirty_image


def compute_psf(image_size=64, uv_coverage=None):
    """
    Compute Point Spread Function (dirty beam) from UV coverage.
    
    The PSF is the inverse Fourier transform of the sampling function in the
    UV plane. It describes how a point source appears in the dirty image.
    
    Parameters
    ----------
    image_size : int or tuple, optional
        Size of PSF. If int, creates square (image_size, image_size).
        Default is 64.
    uv_coverage : ndarray, optional
        UV plane mask indicating sampled points (True) and unsampled (False).
        If None, assumes uniform coverage. Default is None.
    
    Returns
    -------
    ndarray
        Point spread function (real-valued), shape (image_size, image_size),
        with peak normalized to 1.0.
    
    Examples
    --------
    >>> psf = compute_psf(image_size=64)
    >>> psf.shape
    (64, 64)
    >>> psf.max()
    1.0
    """
    if isinstance(image_size, int):
        shape = (image_size, image_size)
    else:
        shape = image_size
    
    # Create sampling function (1 at sampled points, 0 elsewhere)
    if uv_coverage is None:
        # Uniform coverage
        sampling = np.ones(shape)
    else:
        sampling = uv_coverage.astype(float)
    
    # PSF is inverse FFT of sampling function
    psf = np.real(np.fft.ifft2(np.fft.ifftshift(sampling)))
    
    # Normalize to peak = 1.0
    psf = np.abs(psf)
    if psf.max() > 0:
        psf = psf / psf.max()
    
    return psf


def normalize_to_radionets_range(image, min_val=0.0, max_val=1.0):
    """
    Normalize image to RadioNets input range.
    
    Scales image intensity to [min_val, max_val] range for compatibility
    with RadioNets preprocessing expectations.
    
    Parameters
    ----------
    image : ndarray
        Input image
    min_val : float, optional
        Minimum value in output range. Default is 0.0.
    max_val : float, optional
        Maximum value in output range. Default is 1.0.
    
    Returns
    -------
    ndarray
        Normalized image
    
    Examples
    --------
    >>> img = np.random.randn(64, 64)
    >>> normalized = normalize_to_radionets_range(img, min_val=0.0, max_val=1.0)
    >>> normalized.min() >= 0.0 and normalized.max() <= 1.0
    True
    """
    image = np.asarray(image)
    
    # Handle case where image is constant
    img_min = image.min()
    img_max = image.max()
    
    if img_max <= img_min:
        # Constant image
        return np.full_like(image, (min_val + max_val) / 2, dtype=float)
    
    # Linear scaling
    normalized = (image - img_min) / (img_max - img_min)
    normalized = normalized * (max_val - min_val) + min_val
    
    return normalized


def format_radionets_image(dirty_image, clean_image=None, 
                           image_size=64, normalize=True):
    """
    Format image as RadioNets input: 2-channel (amplitude, phase).
    
    Creates the dual-channel format expected by RadioNets:
    - Channel 0: Amplitude (magnitude)
    - Channel 1: Phase (angle)
    
    Parameters
    ----------
    dirty_image : ndarray
        Dirty image from inverse FFT (may be real or complex)
    clean_image : ndarray, optional
        Clean image (ground truth). If provided, returns both dirty and clean
        in the 2-channel format. Default is None.
    image_size : int or tuple, optional
        Target image size. If int, creates square. Default is 64.
    normalize : bool, optional
        Whether to normalize to [0, 1] range. Default is True.
    
    Returns
    -------
    dict
        Dictionary containing:
        - 'dirty_image' : ndarray, shape (2, H, W)
            Dirty image with amplitude and phase channels
        - 'clean_image' : ndarray, shape (2, H, W), or None
            Clean image if provided, same format
        - 'psf' : ndarray, shape (H, W)
            Point spread function
    
    Examples
    --------
    >>> dirty = np.random.randn(64, 64) + 1j * np.random.randn(64, 64)
    >>> clean = np.random.randn(64, 64)
    >>> result = format_radionets_image(dirty, clean, image_size=64, normalize=True)
    >>> result['dirty_image'].shape
    (2, 64, 64)
    """
    if isinstance(image_size, int):
        shape = (image_size, image_size)
    else:
        shape = image_size
    
    # Resize images if needed
    dirty_image = np.asarray(dirty_image)
    if dirty_image.shape != shape:
        dirty_image = resize_image(dirty_image, shape)
    
    # Create PSF
    psf = compute_psf(image_size=shape)
    
    # Process dirty image
    dirty_channels = _extract_amplitude_phase(dirty_image, normalize=normalize)
    
    # Process clean image if provided
    clean_channels = None
    if clean_image is not None:
        clean_image = np.asarray(clean_image)
        if clean_image.shape != shape:
            clean_image = resize_image(clean_image, shape)
        clean_channels = _extract_amplitude_phase(clean_image, normalize=normalize)
    
    return {
        'dirty_image': dirty_channels,
        'clean_image': clean_channels,
        'psf': psf,
    }


def _extract_amplitude_phase(image, normalize=True):
    """
    Extract amplitude and phase channels from image.
    
    Formats output as float32 tensor compatible with PyTorch.
    
    Parameters
    ----------
    image : ndarray
        Input image (real or complex)
    normalize : bool, optional
        Whether to normalize channels. Default is True.
    
    Returns
    -------
    ndarray
        2-channel image, shape (2, H, W) where:
        - Channel 0: Amplitude
        - Channel 1: Phase
        dtype: float32
    """
    image = np.asarray(image)
    
    # Get amplitude
    if np.iscomplexobj(image):
        amplitude = np.abs(image)
    else:
        # For real images, treat as magnitude
        amplitude = np.abs(image)
    
    # Get phase
    if np.iscomplexobj(image):
        phase = np.angle(image)
    else:
        # For real images, phase is either 0 or pi
        phase = np.zeros_like(image)
    
    # Normalize amplitude to [0, 1]
    if normalize:
        amplitude = normalize_to_radionets_range(amplitude, 0.0, 1.0)
        # Phase: map from [-pi, pi] to [0, 1]
        phase = (phase + np.pi) / (2 * np.pi)
    else:
        # Just clip to valid ranges
        amplitude = np.clip(amplitude, 0, 1)
        phase = np.clip(phase, -np.pi, np.pi)
    
    # Stack channels
    channels = np.stack([amplitude, phase], axis=0)
    
    # Convert to float32 for PyTorch compatibility
    channels = channels.astype(np.float32)
    
    return channels


def resize_image(image, target_shape):
    """
    Resize image to target shape using interpolation.
    
    Parameters
    ----------
    image : ndarray
        Input image
    target_shape : tuple
        Target (height, width)
    
    Returns
    -------
    ndarray
        Resized image
    """
    from scipy.ndimage import zoom
    
    current_shape = image.shape
    zoom_factors = (target_shape[0] / current_shape[0], 
                   target_shape[1] / current_shape[1])
    
    resized = zoom(image, zoom_factors, order=1)  # Bilinear interpolation
    
    return resized


def create_radionets_dataset_item(dirty_image, clean_image, 
                                  image_size=64, normalize=True):
    """
    Create a single RadioNets dataset item.
    
    Packages dirty and clean images into the format expected by RadioNets
    training pipeline. All outputs are float32 for PyTorch compatibility.
    
    Parameters
    ----------
    dirty_image : ndarray
        Dirty image from interferometric observations
    clean_image : ndarray
        Clean/ground-truth image
    image_size : int or tuple, optional
        Output image size. Default is 64.
    normalize : bool, optional
        Whether to normalize. Default is True.
    
    Returns
    -------
    dict
        Dataset item with keys:
        - 'dirty' : ndarray, shape (2, H, W), dtype=float32
            Dirty image (amplitude + phase channels)
        - 'clean' : ndarray, shape (2, H, W), dtype=float32
            Clean image (amplitude + phase channels)
        - 'psf' : ndarray, shape (H, W), dtype=float32
            Point spread function
    
    Notes
    -----
    All tensors are in float32 format for PyTorch Dataset compatibility.
    Values are normalized to [0, 1] range.
    
    Examples
    --------
    >>> dirty = np.random.randn(64, 64)
    >>> clean = np.random.randn(64, 64)
    >>> item = create_radionets_dataset_item(dirty, clean, image_size=64)
    >>> item['dirty'].shape
    (2, 64, 64)
    >>> item['dirty'].dtype
    dtype('float32')
    """
    result = format_radionets_image(dirty_image, clean_image, 
                                   image_size=image_size, normalize=normalize)
    
    return {
        'dirty': result['dirty_image'].astype(np.float32),
        'clean': result['clean_image'].astype(np.float32),
        'psf': result['psf'].astype(np.float32),
    }
