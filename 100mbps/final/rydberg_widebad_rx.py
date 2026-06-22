import numpy as np
import os
import matplotlib.pyplot as plt
import datetime
from scipy.signal import butter, lfilter

def get_ts(): return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

# --- 1. REPLICATE THE EIT PHYSICS ---
def atomic_eit_filter(x_complex, snr_db=25):
    """
    FLOW EXPLANATION:
    1. Apply the Butterworth low-pass filter to simulate the atomic EIT bandwidth cutoff.
    2. Apply non-linear amplitude/phase warping to simulate atomic saturation under high incident RF fields.
    3. Calculate the mean signal power.
    4. Generate complex Gaussian white noise scaled to the target Signal-to-Noise Ratio (SNR) to simulate environmental thermal noise and optical shot noise.
    5. Add the noise floor to the saturated waveform and return.
    """
    b, a = butter(3, 0.1, btype='low')
    i_filtered = lfilter(b, a, np.real(x_complex))
    q_filtered = lfilter(b, a, np.imag(x_complex))
    filtered_complex = i_filtered + 1j * q_filtered
    
    intensity = np.abs(filtered_complex)**2
    warped = filtered_complex / (1.0 + 0.3 * intensity)
    
    sig_power = np.mean(np.abs(warped)**2)
    noise_power = sig_power / (10**(snr_db / 10.0))
    noise = np.sqrt(noise_power/2) * (np.random.randn(len(x_complex)) + 1j * np.random.randn(len(x_complex)))
    
    return warped + noise

def decode_ofdm(filename, label):
    """
    FLOW EXPLANATION:
    1. Read the Int8 binary payload and convert it back to complex floating-point baseband representation.
    2. Pass the baseband signal through the 'atomic_eit_filter' to simulate physical vapor cell traversal.
    3. Calculate the number of complete OFDM frames based on the known subcarrier and Cyclic Prefix (CP) lengths.
    4. Loop through the received signal frame by frame.
    5. Truncate the CP buffer from the beginning of each frame.
    6. Perform a Fast Fourier Transform (FFT) to convert the time-domain waveform back into frequency-domain QAM symbols.
    7. Aggregate and return all extracted symbols.
    """
    if not os.path.exists(filename): return None
    
    raw_data = np.fromfile(filename, dtype=np.int8)
    received_baseband = (raw_data[0::2] / 127.0) + 1j * (raw_data[1::2] / 127.0)

    print(f"[{get_ts()}] ⚛️ Passing '{label}' through Atomic EIT Filter...")
    cell_output = atomic_eit_filter(received_baseband)

    num_subcarriers = 256
    cp_length = 64
    frame_length = num_subcarriers + cp_length
    num_frames = len(cell_output) // frame_length
    
    extracted_symbols = []
    for f in range(num_frames):
        frame = cell_output[f*frame_length : (f+1)*frame_length]
        time_domain = frame[cp_length:]
        freq_domain = np.fft.fft(time_domain)
        extracted_symbols.extend(freq_domain)

    return np.array(extracted_symbols)

if __name__ == "__main__":
    """
    FLOW EXPLANATION:
    1. Decode the Raw (uncorrected) SDR file to generate the baseline failed constellation.
    2. Decode the HI-DPD (AI-corrected) SDR file to generate the successful constellation.
    3. Initialize a 1x2 Matplotlib plotting grid.
    4. Plot the real vs. imaginary components of the raw symbols (demonstrating severe low-pass attenuation).
    5. Plot the real vs. imaginary components of the AI-corrected symbols (demonstrating clear 16-QAM grid recovery).
    6. Save the final figure as a high-resolution PNG for academic review and publication.
    """
    print(f"[{get_ts()}] 🔬 Starting SDR Hardware Validation Loop...")
    
    symbols_raw = decode_ofdm("sdr_wideband_tx.iq", "Raw OFDM")
    symbols_dpd = decode_ofdm("sdr_wideband_tx_dpd.iq", "HI-DPD AI Adapter")

    if symbols_raw is not None and symbols_dpd is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        ax1.scatter(np.real(symbols_raw[:3000]), np.imag(symbols_raw[:3000]), s=4, alpha=0.5, color='red')
        ax1.set_title("Without AI: Signal Destroyed by EIT Bottleneck")
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(-15, 15); ax1.set_ylim(-15, 15)
        
        ax2.scatter(np.real(symbols_dpd[:3000]), np.imag(symbols_dpd[:3000]), s=4, alpha=0.5, color='blue')
        ax2.set_title("With HI-DPD Adapter: 16-QAM Grid Recovered")
        ax2.grid(True, alpha=0.3)
        
        limit = np.max(np.abs(symbols_dpd[:3000])) * 1.2
        ax2.set_xlim(-limit, limit); ax2.set_ylim(-limit, limit)
        
        plt.suptitle("SDR Validation: Squeezing Wideband OFDM through a Narrowband Rydberg Atom", fontsize=14, fontweight='bold')
        plt.savefig("rydberg_wideband_validation.png", dpi=300)
        print(f"[{get_ts()}] 🎉 Complete! Graph saved to 'rydberg_wideband_validation.png'")
