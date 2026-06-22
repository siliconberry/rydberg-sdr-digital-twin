import numpy as np
import os
import matplotlib.pyplot as plt
import datetime

def get_ts(): return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

# --- SIMULATED ATOMIC CHANNEL (Matches the DPD script physics) ---
def atomic_channel(x_complex, alpha=0.3, beta=0.8, snr_db=25):
    """Simulates the physical vapor cell environment + thermal noise"""
    intensity = np.abs(x_complex)**2
    # Apply AC Stark Shift & Saturation
    warped = (x_complex / (1.0 + alpha * intensity)) * np.exp(1j * beta * intensity)
    
    # Add Gaussian white noise (Shot Noise / Thermal Noise)
    sig_power = np.mean(intensity)
    noise_power = sig_power / (10**(snr_db / 10.0))
    noise = np.sqrt(noise_power/2) * (np.random.randn(len(x_complex)) + 1j * np.random.randn(len(x_complex)))
    
    return warped + noise

def decode_rydberg_ofdm(filename, label="Signal"):
    if not os.path.exists(filename):
        print(f"[{get_ts()}] ⚠️ File {filename} not found.")
        return None

    # 1. Load Int8 binary file
    raw_data = np.fromfile(filename, dtype=np.int8)
    i_data = raw_data[0::2] / 127.0
    q_data = raw_data[1::2] / 127.0
    received_baseband = i_data + 1j * q_data

    # 2. Pass through the simulated atomic vapor cell
    print(f"[{get_ts()}] ⚛️ Passing {label} through simulated Rubidium Vapor Cell...")
    cell_output = atomic_channel(received_baseband)

    # 3. OFDM Demodulation Loop
    num_subcarriers = 64
    cp_length = 16
    frame_length = num_subcarriers + cp_length
    num_frames = len(cell_output) // frame_length
    
    extracted_symbols = []

    for f in range(num_frames):
        frame = cell_output[f*frame_length : (f+1)*frame_length]
        # Remove Cyclic Prefix
        time_domain_symbol = frame[cp_length:]
        # Perform FFT to get back to Frequency Domain QAM symbols
        freq_domain_symbols = np.fft.fft(time_domain_symbol)
        extracted_symbols.extend(freq_domain_symbols)

    return np.array(extracted_symbols)

if __name__ == "__main__":
    print(f"[{get_ts()}] 🔬 Starting Local Rydberg Simulation Loop...")
    
    # Decode raw OFDM vs Pre-distorted OFDM
    symbols_raw = decode_rydberg_ofdm("ni_ofdm_tx.iq", "Raw OFDM")
    symbols_dpd = decode_rydberg_ofdm("ni_ofdm_tx_dpd.iq", "AI-DPD OFDM")

    # Plot the results side-by-side to verify locally
    if symbols_raw is not None and symbols_dpd is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Limit plotting points for visual clarity
        ax1.scatter(np.real(symbols_raw[:2000]), np.imag(symbols_raw[:2000]), s=5, alpha=0.5)
        ax1.set_title("Without AI-DPD: Distorted by Atom")
        ax1.grid(True, alpha=0.3)
        
        ax2.scatter(np.real(symbols_dpd[:2000]), np.imag(symbols_dpd[:2000]), s=5, alpha=0.5)
        ax2.set_title("With AI-DPD: Corrected Constellation")
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle("Local Verification: 100 Mbps Rydberg OFDM Constellation", fontsize=14)
        plt.savefig("local_simulation_results.png", dpi=300)
        print(f"[{get_ts()}] 🎉 Complete! Local verification plot saved to 'local_simulation_results.png'")
        plt.show()
