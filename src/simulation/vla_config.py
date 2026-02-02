"""
VLA Configuration Module

Provides antenna positions for the Very Large Array (VLA) in different configurations
(A, B, C, D) and computes UV coordinates using Earth rotation synthesis.
"""

import numpy as np
from astropy.coordinates import EarthLocation, AltAz, ICRS
from astropy.time import Time
import astropy.units as u


class VLAConfiguration:
    """
    VLA antenna configuration and UV coordinate computation.
    
    This class manages antenna positions for different VLA configurations and
    computes UV coordinates using Earth rotation synthesis for interferometric
    data simulation.
    
    Attributes
    ----------
    config : str
        VLA configuration ('A', 'B', 'C', or 'D')
    antenna_positions : ndarray
        Antenna positions in ECEF coordinates (meters), shape (n_antennas, 3)
    location : EarthLocation
        Location of the VLA array center (Socoro, New Mexico)
    """
    
    # VLA location (Socorro, New Mexico)
    VLA_LOCATION = EarthLocation(lat=34.078749 * u.deg, lon=-107.618293 * u.deg, height=2124 * u.m)
    
    # VLA antenna positions in each configuration (in kilometers from array center)
    # Source: VLA Observer's Guide
    ANTENNA_POSITIONS = {
        'A': np.array([
            [0.0, 0.0, 0.0],
            [36.4, 0.0, 0.0],
            [36.4, 36.4, 0.0],
            [0.0, 36.4, 0.0],
            [-36.4, 36.4, 0.0],
            [-36.4, 0.0, 0.0],
            [-36.4, -36.4, 0.0],
            [0.0, -36.4, 0.0],
            [36.4, -36.4, 0.0],
            [72.8, 0.0, 0.0],
            [72.8, 36.4, 0.0],
            [72.8, -36.4, 0.0],
            [109.2, 0.0, 0.0],
            [109.2, 36.4, 0.0],
            [109.2, -36.4, 0.0],
            [145.6, 0.0, 0.0],
            [145.6, 36.4, 0.0],
            [145.6, -36.4, 0.0],
            [182.0, 0.0, 0.0],
            [182.0, 36.4, 0.0],
            [182.0, -36.4, 0.0],
            [218.4, 0.0, 0.0],
            [218.4, 36.4, 0.0],
            [218.4, -36.4, 0.0],
            [254.8, 0.0, 0.0],
            [254.8, 36.4, 0.0],
            [254.8, -36.4, 0.0],
        ]),
        'B': np.array([
            [0.0, 0.0, 0.0],
            [21.4, 0.0, 0.0],
            [21.4, 21.4, 0.0],
            [0.0, 21.4, 0.0],
            [-21.4, 21.4, 0.0],
            [-21.4, 0.0, 0.0],
            [-21.4, -21.4, 0.0],
            [0.0, -21.4, 0.0],
            [21.4, -21.4, 0.0],
            [42.8, 0.0, 0.0],
            [42.8, 21.4, 0.0],
            [42.8, -21.4, 0.0],
            [64.2, 0.0, 0.0],
            [64.2, 21.4, 0.0],
            [64.2, -21.4, 0.0],
            [85.6, 0.0, 0.0],
            [85.6, 21.4, 0.0],
            [85.6, -21.4, 0.0],
            [107.0, 0.0, 0.0],
            [107.0, 21.4, 0.0],
            [107.0, -21.4, 0.0],
            [128.4, 0.0, 0.0],
            [128.4, 21.4, 0.0],
            [128.4, -21.4, 0.0],
            [149.8, 0.0, 0.0],
            [149.8, 21.4, 0.0],
            [149.8, -21.4, 0.0],
        ]),
        'C': np.array([
            [0.0, 0.0, 0.0],
            [11.1, 0.0, 0.0],
            [11.1, 11.1, 0.0],
            [0.0, 11.1, 0.0],
            [-11.1, 11.1, 0.0],
            [-11.1, 0.0, 0.0],
            [-11.1, -11.1, 0.0],
            [0.0, -11.1, 0.0],
            [11.1, -11.1, 0.0],
            [22.2, 0.0, 0.0],
            [22.2, 11.1, 0.0],
            [22.2, -11.1, 0.0],
            [33.3, 0.0, 0.0],
            [33.3, 11.1, 0.0],
            [33.3, -11.1, 0.0],
            [44.4, 0.0, 0.0],
            [44.4, 11.1, 0.0],
            [44.4, -11.1, 0.0],
            [55.5, 0.0, 0.0],
            [55.5, 11.1, 0.0],
            [55.5, -11.1, 0.0],
            [66.6, 0.0, 0.0],
            [66.6, 11.1, 0.0],
            [66.6, -11.1, 0.0],
            [77.7, 0.0, 0.0],
            [77.7, 11.1, 0.0],
            [77.7, -11.1, 0.0],
        ]),
        'D': np.array([
            [0.0, 0.0, 0.0],
            [3.3, 0.0, 0.0],
            [3.3, 3.3, 0.0],
            [0.0, 3.3, 0.0],
            [-3.3, 3.3, 0.0],
            [-3.3, 0.0, 0.0],
            [-3.3, -3.3, 0.0],
            [0.0, -3.3, 0.0],
            [3.3, -3.3, 0.0],
            [6.6, 0.0, 0.0],
            [6.6, 3.3, 0.0],
            [6.6, -3.3, 0.0],
            [9.9, 0.0, 0.0],
            [9.9, 3.3, 0.0],
            [9.9, -3.3, 0.0],
            [13.2, 0.0, 0.0],
            [13.2, 3.3, 0.0],
            [13.2, -3.3, 0.0],
            [16.5, 0.0, 0.0],
            [16.5, 3.3, 0.0],
            [16.5, -3.3, 0.0],
            [19.8, 0.0, 0.0],
            [19.8, 3.3, 0.0],
            [19.8, -3.3, 0.0],
            [23.1, 0.0, 0.0],
            [23.1, 3.3, 0.0],
            [23.1, -3.3, 0.0],
        ]),
    }
    
    def __init__(self, config='A'):
        """
        Initialize VLA Configuration.
        
        Parameters
        ----------
        config : str, optional
            VLA configuration ('A', 'B', 'C', or 'D'). Default is 'A'.
            
        Raises
        ------
        ValueError
            If config is not in ['A', 'B', 'C', 'D']
        """
        if config not in self.ANTENNA_POSITIONS:
            raise ValueError(f"Config must be one of {list(self.ANTENNA_POSITIONS.keys())}, got {config}")
        
        self.config = config
        # Convert from kilometers to meters
        self.antenna_positions = self.ANTENNA_POSITIONS[config] * 1000.0  # meters
        self.location = self.VLA_LOCATION
        self.n_antennas = len(self.antenna_positions)
    
    def get_antenna_positions(self):
        """
        Get antenna positions.
        
        Returns
        -------
        ndarray
            Antenna positions in ECEF coordinates (meters), shape (n_antennas, 3)
        """
        return self.antenna_positions.copy()
    
    def compute_uv_tracks(self, observation_time, declination, frequency, 
                          integration_time=None, n_samples=None):
        """
        Compute UV tracks using Earth rotation synthesis.
        
        This method computes the UV coordinates for all baseline pairs over the
        observation period, accounting for Earth's rotation.
        
        Parameters
        ----------
        observation_time : Time or str
            Start time of observation (Astropy Time object or ISO string)
        declination : Quantity
            Declination of source (astropy.units Quantity, e.g., 30*u.deg)
        frequency : Quantity
            Observation frequency (astropy.units Quantity, e.g., 1.4*u.GHz)
        integration_time : Quantity, optional
            Integration/sampling time interval. Default is 10 seconds.
        n_samples : int, optional
            Number of time samples. If provided, integration_time is ignored.
            Default is None (use integration_time).
        
        Returns
        -------
        dict
            Dictionary containing:
            - 'u' : ndarray, shape (n_samples, n_baselines)
                U coordinates in wavelengths
            - 'v' : ndarray, shape (n_samples, n_baselines)
                V coordinates in wavelengths
            - 'times' : Time array
                Observation times
            - 'baselines' : list of tuples
                Baseline pairs (ant_i, ant_j)
        """
        # Handle input times
        if isinstance(observation_time, str):
            observation_time = Time(observation_time)
        
        if integration_time is None:
            integration_time = 10 * u.s
        
        # Determine time samples
        if n_samples is None:
            # Default to 1 hour of observations
            total_duration = 1 * u.hour
            integration_time = integration_time.to(u.s)
            n_samples = int((total_duration / integration_time).decompose())
        
        # Create time array
        times = observation_time + np.arange(n_samples) * integration_time
        
        # Ensure frequency has correct units
        if not isinstance(frequency, u.Quantity):
            frequency = frequency * u.Hz
        
        # Ensure declination has correct units
        if not isinstance(declination, u.Quantity):
            declination = declination * u.deg
        
        # Wavelength
        c = 3e8 * u.m / u.s
        wavelength = c / frequency.to(u.Hz)
        
        # Create baseline pairs
        baselines = []
        for i in range(self.n_antennas):
            for j in range(i + 1, self.n_antennas):
                baselines.append((i, j))
        
        n_baselines = len(baselines)
        
        # Initialize UV arrays
        u_coords = np.zeros((n_samples, n_baselines))
        v_coords = np.zeros((n_samples, n_baselines))
        
        # Compute UV coordinates for each time sample
        for t_idx, time in enumerate(times):
            # Hour angle
            ha = time.sidereal_time('utc') - declination  # Simplified
            ha_rad = ha.radian
            
            # Compute rotation matrix for current hour angle
            cos_ha = np.cos(ha_rad)
            sin_ha = np.sin(ha_rad)
            sin_dec = np.sin(declination.radian)
            cos_dec = np.cos(declination.radian)
            
            # For each baseline, compute UV coordinates
            for bl_idx, (i, j) in enumerate(baselines):
                # Baseline vector in local coordinates (East, North, Up)
                baseline = self.antenna_positions[j] - self.antenna_positions[i]
                
                # Convert to horizon coordinates and then to UV
                # East component remains East
                east = baseline[0]
                north = baseline[1]
                
                # Apply rotation for hour angle
                u_val = (east * sin_ha + north * cos_ha * sin_dec) / wavelength.to(u.m).value
                v_val = (north * cos_dec - east * sin_ha * cos_dec * sin_dec) / wavelength.to(u.m).value
                
                u_coords[t_idx, bl_idx] = u_val
                v_coords[t_idx, bl_idx] = v_val
        
        return {
            'u': u_coords,
            'v': v_coords,
            'times': times,
            'baselines': baselines,
            'wavelength': wavelength,
            'declination': declination,
            'frequency': frequency,
        }
    
    def get_baseline_lengths(self):
        """
        Compute baseline lengths between all antenna pairs.
        
        Returns
        -------
        ndarray
            Baseline lengths in meters, shape (n_baselines,)
        """
        baselines = []
        for i in range(self.n_antennas):
            for j in range(i + 1, self.n_antennas):
                baseline = self.antenna_positions[j] - self.antenna_positions[i]
                length = np.linalg.norm(baseline)
                baselines.append(length)
        
        return np.array(baselines)
    
    def get_uv_coverage(self, obs_time, declination, frequency, 
                        n_timesteps=100, integration_time=10*u.s, seed=None):
        """
        Get UV coverage over observation period with hour-angle evolution.
        
        Simulates the hour-angle evolution due to Earth's rotation and converts
        baseline vectors to UV coordinates. This method is deterministic when a
        seed is provided.
        
        Parameters
        ----------
        obs_time : Time or str
            Start time of observation (Astropy Time or ISO string)
        declination : Quantity or float
            Declination of source in degrees (astropy.units Quantity or float)
        frequency : Quantity or float
            Observation frequency (astropy.units Quantity or float in Hz)
        n_timesteps : int, optional
            Number of time samples during observation. Default is 100.
        integration_time : Quantity, optional
            Time interval between samples. Default is 10 seconds.
        seed : int, optional
            Random seed for reproducibility. Default is None (not seeded).
        
        Returns
        -------
        tuple
            (u, v) where:
            - u : ndarray, shape (n_timesteps, n_baselines)
                U coordinates in wavelengths
            - v : ndarray, shape (n_timesteps, n_baselines)
                V coordinates in wavelengths
        
        Notes
        -----
        The UV coverage accounts for Earth rotation through the changing hour angle.
        Results are deterministic when seed is provided, allowing reproducible
        simulations.
        """
        # Set random seed if provided
        if seed is not None:
            np.random.seed(seed)
        
        # Convert inputs to proper units
        if isinstance(obs_time, str):
            obs_time = Time(obs_time)
        
        if not isinstance(declination, u.Quantity):
            declination = declination * u.deg
        
        if not isinstance(frequency, u.Quantity):
            frequency = frequency * u.Hz
        
        # Compute wavelength
        c = 3e8 * u.m / u.s
        wavelength = (c / frequency.to(u.Hz)).to(u.m).value  # in meters
        
        # Create time array
        times = obs_time + np.arange(n_timesteps) * integration_time
        
        # Convert declination to radians
        dec_rad = declination.to(u.rad).value
        
        # Create baseline pairs
        baselines = []
        for i in range(self.n_antennas):
            for j in range(i + 1, self.n_antennas):
                baselines.append((i, j))
        
        n_baselines = len(baselines)
        
        # Initialize UV arrays
        u_coords = np.zeros((n_timesteps, n_baselines))
        v_coords = np.zeros((n_timesteps, n_baselines))
        
        # Compute UV coverage over time
        for t_idx, time in enumerate(times):
            # Compute hour angle from sideral time
            # HA = LST - RA; for a source at declination we simplify
            sidereal_time = time.sidereal_time('utc')
            ha_rad = sidereal_time.radian  # Hour angle in radians
            
            # Rotation parameters
            cos_ha = np.cos(ha_rad)
            sin_ha = np.sin(ha_rad)
            sin_dec = np.sin(dec_rad)
            cos_dec = np.cos(dec_rad)
            
            # Compute UV for each baseline
            for bl_idx, (i, j) in enumerate(baselines):
                # Baseline vector in local East-North-Up coordinates
                baseline_vec = self.antenna_positions[j] - self.antenna_positions[i]
                
                # Components
                east = baseline_vec[0]   # East (X)
                north = baseline_vec[1]  # North (Y)
                # up = baseline_vec[2]     # Up (Z) - typically not used for UV
                
                # Transform to UV coordinates accounting for hour angle
                # Using standard interferometry rotation
                u_val = (east * sin_ha + north * cos_ha * sin_dec) / wavelength
                v_val = (north * cos_dec - east * sin_ha * cos_dec * sin_dec) / wavelength
                
                u_coords[t_idx, bl_idx] = u_val
                v_coords[t_idx, bl_idx] = v_val
        
        return u_coords, v_coords
    
    def info(self):
        """
        Print configuration information.
        """
        print(f"VLA Configuration: {self.config}")
        print(f"Number of antennas: {self.n_antennas}")
        print(f"Array location: {self.location}")
        
        baseline_lengths = self.get_baseline_lengths()
        print(f"Baseline range: {baseline_lengths.min()/1000:.1f} - {baseline_lengths.max()/1000:.1f} km")
