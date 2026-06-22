import numpy as np

# --- CONFIGURATION ---
SIMULATE_HARDWARE = False  # Set to False when connecting actual HackRF
N_SUBCARRIERS = 64
CP_LENGTH = 16
PAYLOAD_SYMBOLS = 10  # Number of OFDM symbols per frame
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
    # Normalize power to 1.0 (Crucial for 8-bit SDR DAC)
    scale_factor = 1 / np.sqrt(np.mean([abs(c)**2 for c in mapping.values()]))
    return {bits: symbol * scale_factor for bits, symbol in mapping.items()}, scale_factor

def generate_payload():
    """Generates a deterministic PRBS payload for 64-QAM testing."""
    np.random.seed(42) # Known seed for RX validation
    total_bits = PAYLOAD_SYMBOLS * (N_SUBCARRIERS - 4) * 6 # 4 pilot subcarriers reserved
    return np.random.randint(0, 2, total_bits)

def tx_pipeline():
    print("[TX] Starting 64-QAM Baseband Generation...")
    
    # 1. Generate Bits
    bits = generate_payload()
    
    # 2. Map to 64-QAM Constellation
    mapping, _ = generate_64qam_mapping()
    qam_symbols = []
    for i in range(0, len(bits), 6):
        chunk = "".join(map(str, bits[i:i+6]))
        qam_symbols.append(mapping[chunk])
    qam_symbols = np.array(qam_symbols)
    
    # 3. OFDM Framing & IFFT
    tx_baseband = []
    symbol_chunks = np.split(qam_symbols, PAYLOAD_SYMBOLS)
    
    for chunk in symbol_chunks:
        ofdm_frame = np.zeros(N_SUBCARRIERS, dtype=complex)
        # Insert Data (Skip DC at index 0, and outer guard bands)
        data_indices = list(range(1, 30)) + list(range(34, 63))
        # Insert Pilots at specific indices for Zero-Forcing Equalizer
        pilot_indices = [7, 21, 43, 57]
        pilot_value = complex(1, 1) * 0.707 # Known BPSK pilot
        
        # Populate frame
        data_ptr = 0
        for i in range(1, 64):
            if i in pilot_indices:
                ofdm_frame[i] = pilot_value
            elif i in data_indices and data_ptr < len(chunk):
                ofdm_frame[i] = chunk[data_ptr]
                data_ptr += 1
                
        # IFFT to Time Domain
        time_domain = np.fft.ifft(ofdm_frame)
        
        # Add Cyclic Prefix
        cp = time_domain[-CP_LENGTH:]
        ofdm_tx_symbol = np.concatenate((cp, time_domain))
        tx_baseband.extend(ofdm_tx_symbol)
        
    tx_baseband = np.array(tx_baseband)
    
    # 4. Prepend Barker-13 Synchronization Preamble
    # Upsample Barker to match HackRF sample rate characteristics
    barker_upsampled = np.repeat(BARKER_13, 4) + 0j
    final_tx_wave = np.concatenate((barker_upsampled, tx_baseband))
    
    # 5. Hardware Routing
    if SIMULATE_HARDWARE:
        print("[TX] Saving simulated baseband to 'tx_64qam_baseband.npy'")
        np.save('tx_64qam_baseband.npy', final_tx_wave)
    else:
        print("[TX] Routing to HackRF (INSERT HARDWARE API HERE)")
        # Example: sdr.transmit(final_tx_wave)

if __name__ == "__main__":
    tx_pipeline()
