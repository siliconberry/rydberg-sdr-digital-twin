import numpy as np
import datetime
import sys

def get_ts(): return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

# --- MIMO OFDM CONFIGURATION ---
NUM_ANTENNAS = 4         # 4 Spatial Streams (400 Mbps Total)
NUM_SUBCARRIERS = 64     # OFDM Subcarriers per stream
CP_LENGTH = 16           # Cyclic Prefix to absorb Rydberg EIT delay
NUM_SYMBOLS = 2000       # Number of frames to generate

def generate_mimo_ofdm():
    print(f"[{get_ts()}] 🌊 Initializing 4x4 Rydberg-MIMO Transmitter...")
    print(f"[{get_ts()}] ⚙️ Streams: {NUM_ANTENNAS} | Subcarriers: {NUM_SUBCARRIERS} | CP: {CP_LENGTH}")
    
    # Create empty lists for the 4 parallel streams
    mimo_tx_signals = [[] for _ in range(NUM_ANTENNAS)]
    
    for frame_idx in range(NUM_SYMBOLS):
        for ant_idx in range(NUM_ANTENNAS):
            # 1. Generate independent 16-QAM payload for this specific antenna
            qam_symbols = np.random.choice([-3, -1, 1, 3], NUM_SUBCARRIERS) + \
                          1j * np.random.choice([-3, -1, 1, 3], NUM_SUBCARRIERS)
            
            # 2. OFDM Multiplexing (IFFT)
            time_domain_symbol = np.fft.ifft(qam_symbols)
            
            # 3. Add Cyclic Prefix (Quantum transient buffer)
            cyclic_prefix = time_domain_symbol[-CP_LENGTH:]
            ofdm_frame = np.concatenate((cyclic_prefix, time_domain_symbol))
            
            mimo_tx_signals[ant_idx].extend(ofdm_frame)
            
        if frame_idx % 400 == 0:
            sys.stdout.write(f"\r[{get_ts()}] 🔄 Multiplexing Frames: {frame_idx}/{NUM_SYMBOLS}")
            sys.stdout.flush()

    print(f"\n[{get_ts()}] ✅ Waveform Generation Complete.")
    return mimo_tx_signals

if __name__ == "__main__":
    tx_signals = generate_mimo_ofdm()
    
    print(f"[{get_ts()}] 💾 Quantizing and Splitting for NI Hardware (4 Ports)...")
    
    # Save a separate binary file for each NI AWG channel
    for ant_idx in range(NUM_ANTENNAS):
        sig = np.array(tx_signals[ant_idx])
        
        # Normalize to prevent DAC clipping
        sig = sig / np.max(np.abs(sig))
        
        # Convert to Int8 IQ format
        iq_int8 = np.empty((sig.size * 2,), dtype=np.int8)
        iq_int8[0::2] = (np.real(sig) * 127).astype(np.int8)
        iq_int8[1::2] = (np.imag(sig) * 127).astype(np.int8)
        
        filename = f"ni_mimo_tx_ant{ant_idx+1}.iq"
        with open(filename, "wb") as f: 
            f.write(iq_int8.tobytes())
            
        print(f"   -> 🚀 Saved Stream {ant_idx+1} to {filename}")

    print(f"[{get_ts()}] 🎉 SUCCESS: 400 Mbps Payload ready for hardware broadcast.")
