import numpy as np
import subprocess
import time

# --- 1. System Configuration ---
NUM_SUBCARRIERS = 64
CYCLIC_PREFIX_LEN = 16
NUM_DATA_SYMBOLS = 20
HARDWARE_RATE = "2000000"  # FIXED 2.0 MHz
FREQ = "433920000"
TX_VGA = "30"

qam16_alphabet = np.array([
    -3-3j, -3-1j, -3+3j, -3+1j,
    -1-3j, -1-1j, -1+3j, -1+1j,
     3-3j,  3-1j,  3+3j,  3+1j,
     1-3j,  1-1j,  1+3j,  1+1j
]) / np.sqrt(10)

def generate_fec_tables():
    """Generates Hamming(7,4) lookup table for lightning-fast encoding"""
    G = np.array([[1,1,0,1], [1,0,1,1], [1,0,0,0], [0,1,1,1], [0,1,0,0], [0,0,1,0], [0,0,0,1]])
    encode_map = {}
    for i in range(16):
        data = np.array([int(x) for x in format(i, '04b')])
        cw = (G @ data) % 2
        encode_map[i] = [int(x) for x in cw]
    return encode_map

FEC_ENCODE_MAP = generate_fec_tables()

def generate_ofdm_burst():
    np.random.seed(42)  
    
    # 2. Forward Error Correction Dimensioning
    # 48 subcarriers * 20 symbols * 4 bits = 3840 total bits per frame
    # 3840 / 7 = 548 full Hamming blocks. 548 * 4 = 2192 raw payload bits.
    total_payload_bits = 548 * 4
    raw_payload_bits = np.random.randint(0, 2, total_payload_bits)
    
    encoded_bits = []
    bit_reshaped = raw_payload_bits.reshape(-1, 4)
    for chunk in bit_reshaped:
        val = chunk[0]*8 + chunk[1]*4 + chunk[2]*2 + chunk[3]
        encoded_bits.extend(FEC_ENCODE_MAP[val])
        
    # Pad the remaining 4 bits with zeros so it perfectly matches the 3840 OFDM grid
    encoded_bits.extend([0] * (3840 - len(encoded_bits)))
    encoded_bits = np.array(encoded_bits)
    
    # Map to 16-QAM
    tx_reshaped = encoded_bits.reshape(-1, 4)
    qam_indices = tx_reshaped[:,0]*8 + tx_reshaped[:,1]*4 + tx_reshaped[:,2]*2 + tx_reshaped[:,3]
    qam_symbols = qam16_alphabet[qam_indices]
    
    # 3. Structural Assembly
    barker13 = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1]) + 0j
    sync_preamble = np.repeat(barker13, 8) * (3.0 / np.sqrt(10))
    
    time_domain_signals = [sync_preamble]  
    symbol_ptr = 0
    
    for _ in range(NUM_DATA_SYMBOLS):
        freq_grid = np.zeros(NUM_SUBCARRIERS, dtype=complex)
        
        data_indices = np.concatenate([np.arange(8, 32), np.arange(33, 57)])
        freq_grid[data_indices] = qam_symbols[symbol_ptr:symbol_ptr+48]
        symbol_ptr += 48
        
        freq_grid[7] = 1.0 + 0j
        freq_grid[57] = 1.0 + 0j
        
        time_signal = np.fft.ifft(np.fft.ifftshift(freq_grid))
        cyclic_prefix = time_signal[-CYCLIC_PREFIX_LEN:]
        time_domain_signals.append(np.concatenate([cyclic_prefix, time_signal]))
    
    # 4. Silence Squelch Padding
    core_tx_signal = np.concatenate(time_domain_signals)
    silence_gap = np.zeros(100000, dtype=complex)
    tx_signal = np.concatenate([core_tx_signal, silence_gap])
    
    hackrf_iq = np.empty((tx_signal.size * 2,), dtype=np.int8)
    hackrf_iq[0::2] = (np.real(tx_signal) * 127).astype(np.int8)
    hackrf_iq[1::2] = (np.imag(tx_signal) * 127).astype(np.int8)
    
    with open("ofdm_burst.iq", 'wb') as f:
        f.write(hackrf_iq.tobytes())

if __name__ == "__main__":
    print("🛠️  Generating FEC-Protected OFDM Payload...")
    generate_ofdm_burst()
    
    cmd = ["hackrf_transfer", "-t", "ofdm_burst.iq", "-f", FREQ, "-s", HARDWARE_RATE, "-x", TX_VGA, "-R"]
    
    print("🔴 Transmitting. Press Ctrl+C to stop.")
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        while True: time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping transmitter...")
        proc.terminate()
        proc.wait()
        subprocess.run(["hackrf_info"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
