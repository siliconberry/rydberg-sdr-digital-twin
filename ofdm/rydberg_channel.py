import numpy as np
from scipy import signal

def apply_rydberg_channel(tx_samples, sample_rate=2.0e6, laser_linewidth=50e3, 
                          eit_bandwidth=1.2e6, saturation_factor=0.7, snr_db=15):
    """
    Emulates the physical degradation of an RF signal passing through a 
    Rubidium Rydberg Vapor Cell EIT receiver.
    
    Parameters:
    -----------
    tx_samples        : np.ndarray (complex) -> Raw IQ samples from transmitter
    sample_rate       : float -> Sample rate in Hz (default 2.0 MSPS)
    laser_linewidth   : float -> Combined laser phase jitter linewidth in Hz
    eit_bandwidth     : float -> Coherence bandwidth of the EIT window in Hz
    saturation_factor : float -> 0.0 (linear) to 2.0 (heavy atomic clipping)
    snr_db            : float -> Photon shot noise floor in dB
    """
    iq_signal = np.copy(tx_samples)
    N = len(iq_signal)
    
    # ----------------------------------------------------
    # 1. ATOMIC SATURATION (Non-linear Distortion)
    # ----------------------------------------------------
    if saturation_factor > 0:
        # Scale magnitude through a tanh curve to simulate EIT peak flattening
        mag = np.abs(iq_signal)
        phase = np.angle(iq_signal)
        
        # Avoid division by zero
        mag_saturated = np.tanh(saturation_factor * mag) / (saturation_factor + 1e-12)
        iq_signal = mag_saturated * np.exp(1j * phase)

    # ----------------------------------------------------
    # 2. EIT BANDWIDTH CONSTRAINT (Filtering)
    # ----------------------------------------------------
    # Model the EIT window as a 5th-order lowpass Butterworth filter
    nyquist = sample_rate / 2.0
    cutoff_norm = (eit_bandwidth / 2.0) / nyquist
    
    b, a = signal.butter(5, cutoff_norm, btype='low')
    iq_signal = signal.lfilter(b, a, iq_signal)

    # ----------------------------------------------------
    # 3. LASER LINEWIDTH JITTER (Cumulative Phase Noise)
    # ----------------------------------------------------
    # Standard deviation of phase steps based on laser linewidth per sample period
    dt = 1.0 / sample_rate
    phase_sigma = np.sqrt(2 * np.pi * laser_linewidth * dt)
    
    # Cumulative sum of white noise creates the random walk (Wiener Process)
    phase_walk = np.cumsum(np.random.normal(0, phase_sigma, N))
    
    # Apply fixed laboratory phase offset (e.g., 5.8 degrees) + random walk
    fixed_offset = np.radians(5.83)
    iq_signal = iq_signal * np.exp(1j * (phase_walk + fixed_offset))

    # ----------------------------------------------------
    # 4. PHOTON SHOT NOISE (Quantum AWGN)
    # ----------------------------------------------------
    sig_power = np.mean(np.abs(iq_signal)**2)
    noise_power = sig_power / (10**(snr_db / 10.0))
    
    # Generate complex Gaussian noise
    noise = np.sqrt(noise_power / 2.0) * (np.random.normal(0, 1, N) + 1j * np.random.normal(0, 1, N))
    corrupted_signal = iq_signal + noise

    return corrupted_signal
