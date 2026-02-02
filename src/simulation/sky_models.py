"""
Sky Model Generation Module

Functions to generate synthetic radio sky images for interferometric simulation,
including Gaussian sources, multi-component sources, and jet-like structures.
"""

import numpy as np
from scipy.ndimage import gaussian_filter


def gaussian_source(image_size=64, amplitude=1.0, center=None, sigma=2.0, seed=None):
    """
    Generate a single Gaussian source.
    
    Parameters
    ----------
    image_size : int or tuple, optional
        Size of the output image. If int, creates square image (image_size, image_size).
        Default is 64.
    amplitude : float, optional
        Peak intensity/flux of the Gaussian. Default is 1.0.
    center : tuple, optional
        (y, x) center position in pixels. Default is image center.
    sigma : float, optional
        Standard deviation of Gaussian in pixels. Default is 2.0.
    seed : int, optional
        Random seed for reproducibility. Default is None.
    
    Returns
    -------
    ndarray
        Clean sky image with single Gaussian source, shape (image_size, image_size)
        with normalized flux values.
    
    Examples
    --------
    >>> sky = gaussian_source(image_size=64, amplitude=1.0, sigma=2.0)
    >>> sky.shape
    (64, 64)
    >>> sky.max()
    1.0
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Handle image size
    if isinstance(image_size, int):
        shape = (image_size, image_size)
    else:
        shape = image_size
    
    # Default center
    if center is None:
        center = (shape[0] // 2, shape[1] // 2)
    
    # Create coordinate grids
    y, x = np.ogrid[:shape[0], :shape[1]]
    
    # Compute Gaussian
    gaussian = amplitude * np.exp(-((x - center[1])**2 + (y - center[0])**2) / (2 * sigma**2))
    
    return gaussian


def multi_gaussian_sources(n_sources=3, image_size=64, amplitude_range=(0.5, 1.0),
                           sigma_range=(1.5, 3.0), seed=None):
    """
    Generate multiple randomly positioned Gaussian sources.
    
    Parameters
    ----------
    n_sources : int, optional
        Number of Gaussian sources to generate. Default is 3.
    image_size : int or tuple, optional
        Size of the output image. If int, creates square (image_size, image_size).
        Default is 64.
    amplitude_range : tuple, optional
        (min, max) amplitude range for sources. Default is (0.5, 1.0).
    sigma_range : tuple, optional
        (min, max) sigma range for sources. Default is (1.5, 3.0).
    seed : int, optional
        Random seed for reproducibility. Default is None.
    
    Returns
    -------
    ndarray
        Clean sky image with multiple Gaussian sources, shape (image_size, image_size)
        with normalized flux values.
    
    Examples
    --------
    >>> sky = multi_gaussian_sources(n_sources=5, image_size=64, seed=42)
    >>> sky.shape
    (64, 64)
    >>> sky.sum() > 0
    True
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Handle image size
    if isinstance(image_size, int):
        shape = (image_size, image_size)
    else:
        shape = image_size
    
    # Initialize image
    sky = np.zeros(shape)
    
    # Add Gaussian sources
    for _ in range(n_sources):
        # Random amplitude
        amplitude = np.random.uniform(*amplitude_range)
        
        # Random sigma
        sigma = np.random.uniform(*sigma_range)
        
        # Random center position (with margin to avoid edge effects)
        margin = int(3 * sigma)
        y_center = np.random.randint(margin, shape[0] - margin)
        x_center = np.random.randint(margin, shape[1] - margin)
        center = (y_center, x_center)
        
        # Create and add Gaussian
        gaussian = gaussian_source(image_size=shape, amplitude=amplitude, 
                                   center=center, sigma=sigma)
        sky += gaussian
    
    # Normalize to max = 1.0
    if sky.max() > 0:
        sky = sky / sky.max()
    
    return sky


def jet_like_structure(image_size=64, brightness=1.0, core_size=2.0, 
                       jet_length=20, jet_width=2.0, angle=45, seed=None):
    """
    Generate a jet-like structure with core and elongated lobes.
    
    Simulates a compact central source with two symmetric jets extending outward.
    
    Parameters
    ----------
    image_size : int or tuple, optional
        Size of the output image. If int, creates square (image_size, image_size).
        Default is 64.
    brightness : float, optional
        Peak brightness/flux of the core. Default is 1.0.
    core_size : float, optional
        Sigma of central Gaussian core in pixels. Default is 2.0.
    jet_length : float, optional
        Length of jets in pixels. Default is 20.
    jet_width : float, optional
        Width (sigma) of jets in pixels. Default is 2.0.
    angle : float, optional
        Orientation angle of jets in degrees (0=vertical, 90=horizontal).
        Default is 45.
    seed : int, optional
        Random seed for reproducibility. Default is None.
    
    Returns
    -------
    ndarray
        Clean sky image with jet-like structure, shape (image_size, image_size)
        with normalized flux values.
    
    Examples
    --------
    >>> sky = jet_like_structure(image_size=64, brightness=1.0, angle=0)
    >>> sky.shape
    (64, 64)
    >>> sky.max()
    1.0
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Handle image size
    if isinstance(image_size, int):
        shape = (image_size, image_size)
    else:
        shape = image_size
    
    center = (shape[0] // 2, shape[1] // 2)
    
    # Create coordinate grids
    y, x = np.ogrid[:shape[0], :shape[1]]
    
    # Central core (Gaussian)
    core = brightness * np.exp(-((x - center[1])**2 + (y - center[0])**2) / (2 * core_size**2))
    
    # Convert angle to radians
    angle_rad = np.radians(angle)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    
    # Rotate coordinates to jet orientation
    x_rot = (x - center[1]) * cos_a - (y - center[0]) * sin_a
    y_rot = (x - center[1]) * sin_a + (y - center[0]) * cos_a
    
    # Create jets (two lobes along the rotated x-axis)
    # Upper jet (positive x_rot)
    upper_jet = np.exp(-((x_rot - jet_length/2)**2 / (2 * (jet_length/4)**2) + 
                         y_rot**2 / (2 * jet_width**2)))
    upper_jet = upper_jet * (x_rot > 0)  # Only positive side
    
    # Lower jet (negative x_rot)
    lower_jet = np.exp(-((x_rot + jet_length/2)**2 / (2 * (jet_length/4)**2) + 
                         y_rot**2 / (2 * jet_width**2)))
    lower_jet = lower_jet * (x_rot < 0)  # Only negative side
    
    # Combine components
    sky = core + 0.6 * brightness * (upper_jet + lower_jet)
    
    # Normalize to max = 1.0
    if sky.max() > 0:
        sky = sky / sky.max()
    
    return sky


def complex_source_field(image_size=64, n_point_sources=2, n_extended=1, seed=None):
    """
    Generate a complex source field with mix of point and extended sources.
    
    Creates a realistic radio sky with a combination of point-like sources and
    extended structures.
    
    Parameters
    ----------
    image_size : int or tuple, optional
        Size of the output image. If int, creates square (image_size, image_size).
        Default is 64.
    n_point_sources : int, optional
        Number of unresolved point sources. Default is 2.
    n_extended : int, optional
        Number of extended structures (jets, etc.). Default is 1.
    seed : int, optional
        Random seed for reproducibility. Default is None.
    
    Returns
    -------
    ndarray
        Complex sky image with multiple source types, shape (image_size, image_size)
        with normalized flux values.
    
    Examples
    --------
    >>> sky = complex_source_field(image_size=64, n_point_sources=3, n_extended=2, seed=42)
    >>> sky.shape
    (64, 64)
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Handle image size
    if isinstance(image_size, int):
        shape = (image_size, image_size)
    else:
        shape = image_size
    
    sky = np.zeros(shape)
    
    # Add point sources
    for i in range(n_point_sources):
        amplitude = np.random.uniform(0.3, 1.0)
        sigma = np.random.uniform(0.5, 1.5)
        margin = int(3 * sigma) + 5
        y_center = np.random.randint(margin, shape[0] - margin)
        x_center = np.random.randint(margin, shape[1] - margin)
        center = (y_center, x_center)
        
        point_source = gaussian_source(image_size=shape, amplitude=amplitude,
                                       center=center, sigma=sigma)
        sky += point_source
    
    # Add extended structures
    for i in range(n_extended):
        brightness = np.random.uniform(0.3, 0.8)
        angle = np.random.uniform(0, 180)
        jet_length = np.random.uniform(12, 25)
        
        jet = jet_like_structure(image_size=shape, brightness=brightness,
                                jet_length=jet_length, angle=angle)
        sky += jet
    
    # Normalize to max = 1.0
    if sky.max() > 0:
        sky = sky / sky.max()
    
    return sky
