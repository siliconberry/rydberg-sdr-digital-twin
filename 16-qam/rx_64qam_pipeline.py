import numpy as np
import scipy.signal as signal

# --- CONFIGURATION ---
SIMULATE_HARDWARE = False 
N_SUBCARRIERS = 64
CP_LENGTH = 16
PAYLOAD_SYMBOLS = 10
BARKER_13 = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1])

def generate_64qam_mapping():
    mapping = {}
    levels = [-7, -5, -3, -1, 1, 3, 5, 7]
    bit_combos = [format(i, '06b') for i in range(64)]
    idx = 0
    for real in levels:
        for imag in levels:
            mapping[bit_combos[idx]] = complex(real, imag)
            idx += 1
    scale_factor = 1 / np.sqrt(np.mean([abs(c)**2 for c in mapping.values()]))
    return {bits: symbol * scale_factor for bits, symbol in mapping.items()}, scale_factor

def rx_pipeline():
    print("[RX] Listening for 64-QAM Baseband...")
    
    # 1. Hardware Routing & Capture
    if SIMULATE_HARDWARE:
        print("[RX] Loading simulated baseband from 'tx_64qam_baseband.npy'")
        try:
            rx_wave = np.load('tx_64qam_baseband.npy')
            # Add synthetic noise to simulate OTA channel
            noise = (np.random.randn(len(rx_wave)) + 1j * np.random.randn(len(rx_wave))) * 0.02
            rx_wave = rx_wave + noise
        except FileNotFoundError:
            print("Run tx_64qam_pipeline.py first!")
            return
    else:
        print("[RX] Reading from RTL-SDR V4 (INSERT HARDWARE API HERE)")
        # Example: rx_wave = sdr.read_samples(1024 * 10)
        rx_wave = np.zeros(1000) # Placeholder

    # 2. Barker-13 Synchronization Lock
    barker_upsampled = np.repeat(BARKER_13, 4) + 0j
    correlation = np.abs(signal.correlate(rx_wave, barker_upsampled, mode='valid'))
    sync_index = np.argmax(correlation) + len(barker_upsampled)
    print(f"[RX] Sync Lock Achieved at sample index: {sync_index}")
    
    # Extract payload
    expected_length = PAYLOAD_SYMBOLS * (N_SUBCARRIERS + CP_LENGTH)
    if sync_index + expected_length > len(rx_wave):
        print("[RX] Error: Truncated frame.")
        return
    payload_wave = rx_wave[sync_index : sync_index + expected_length]
    
    # 3. OFDM CP Removal & FFT
    mapping, _ = generate_64qam_mapping()
    constellation_points = np.array(list(mapping.values()))
    bit_strings = list(mapping.keys())
    
    rx_bits = []
    pilot_indices = [7, 21, 43, 57]
    data_indices = list(range(1, 30)) + list(range(34, 63))
    known_pilot = complex(1, 1) * 0.707
    
    symbol_chunks = np.split(payload_wave, PAYLOAD_SYMBOLS)
    
    for chunk in symbol_chunks:
        # Strip CP
        time_domain = chunk[CP_LENGTH:]
        # FFT to Frequency Domain
        ofdm_frame = np.fft.fft(time_domain)
        
        # 4. Zero-Forcing Equalizer (Calculate Channel H via Pilots)
        H_estimate = np.zeros(N_SUBCARRIERS, dtype=complex)
        for p_idx in pilot_indices:
            H_estimate[p_idx] = ofdm_frame[p_idx] / known_pilot
            
        # Linear Interpolation of H across the subcarriers
        xp = pilot_indices
        fp = [H_estimate[i] for i in pilot_indices]
        H_interp = np.interp(range(N_SUBCARRIERS), xp, np.abs(fp)) * np.exp(1j * np.interp(range(N_SUBCARRIERS), xp, np.angle(fp)))
        
        # 5. Apply Equalizer & Demap 64-QAM
        for i in data_indices:
            if i not in pilot_indices:
                equalized_symbol = ofdm_frame[i] / H_interp[i] # Zero-Forcing Math
                
                # Slicer (Minimum Distance to 64-QAM grid)
                distances = np.abs(constellation_points - equalized_symbol)
                closest_idx = np.argmin(distances)
                rx_bits.extend([int(b) for b in bit_strings[closest_idx]])

    # 6. Bit Error Rate (BER) Verification
    rx_bits = np.array(rx_bits)
    
    # Generate the same deterministic payload the TX used
    np.random.seed(42)
    expected_bits = np.random.randint(0, 2, len(rx_bits))
    
    errors = np.sum(rx_bits != expected_bits)
    ber = errors / len(rx_bits)
    
    print("-" * 30)
    print(f"[RX] Total Bits Decoded: {len(rx_bits)}")
    print(f"[RX] Errors Detected:    {errors}")
    print(f"[RX] Final BER:          {ber:.6f} ({ber * 100}%)")
    if ber == 0.0:
        print("[RX] SUCCESS: Flawless 64-QAM DSP Execution!")

if __name__ == "__main__":
    rx_pipeline()
