import numpy as np
import datetime
import sys

def get_ts(): return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

# --- OFDM CONFIGURATION ---
NUM_SUBCARRIERS = 64
CP_LENGTH = 16           # Cyclic Prefix: Absorbs Rydberg EIT transient ringing
PILOT_SUBCARRIERS = [7, 21, 43, 57] # Known tones to track laser phase noise
NUM_SYMBOLS = 1000       # Number of OFDM frames to generate

def generate_rydberg_ofdm():
    print(f"[{get_ts()}] 🌊 Initializing Software-Defined Rydberg OFDM Multiplexer...")
    print(f"[{get_ts()}] ⚙️ Subcarriers: {NUM_SUBCARRIERS} | CP Length: {CP_LENGTH}")
    
    ofdm_tx_signal = []
    
    for frame_idx in range(NUM_SYMBOLS):
        # 1. Generate random data bits mapped to 16-QAM symbols
        # (For 100 Mbps over 64 subcarriers, we need dense data packing)
        qam_symbols = np.random.choice([-3, -1, 1, 3], NUM_SUBCARRIERS) + \
                      1j * np.random.choice([-3, -1, 1, 3], NUM_SUBCARRIERS)
        
        # 2. Insert Pilot Tones (The receiver uses these to lock onto the atomic drift)
        for p_idx in PILOT_SUBCARRIERS:
            qam_symbols[p_idx] = 3 + 3j 
            
        # 3. Force Hermitian symmetry if we wanted a purely real baseband, 
        # but for NI AWG IQ transmission, complex baseband is optimal.
        
        # 4. Apply Inverse FFT to transition from Frequency to Time Domain
        time_domain_symbol = np.fft.ifft(qam_symbols)
        
        # 5. Add Cyclic Prefix (CP) 
        # This is the secret to Rydberg OFDM. The CP acts as a "buffer" that 
        # absorbs the 1-microsecond EIT transition delay of the Rubidium atom.
        cyclic_prefix = time_domain_symbol[-CP_LENGTH:]
        ofdm_frame = np.concatenate((cyclic_prefix, time_domain_symbol))
        
        ofdm_tx_signal.extend(ofdm_frame)
        
        if frame_idx % 200 == 0:
            sys.stdout.write(f"\r[{get_ts()}] 🔄 Generating Frames: {frame_idx}/{NUM_SYMBOLS}")
            sys.stdout.flush()

    print(f"\n[{get_ts()}] ✅ Waveform Generation Complete.")
    
    # Normalize for hardware DAC (Digital-to-Analog Converter)
    ofdm_tx_signal = np.array(ofdm_tx_signal)
    ofdm_tx_signal = ofdm_tx_signal / np.max(np.abs(ofdm_tx_signal))
    
    return ofdm_tx_signal

if __name__ == "__main__":
    # Generate the waveform
    tx_signal = generate_rydberg_ofdm()
    
    # Convert to Int8/Int16 for hardware transmission 
    # (NI AWGs usually prefer Int16, but we'll stick to Int8 to match your HackRF workflow for now)
    print(f"[{get_ts()}] 💾 Quantizing for Hardware (Int8)...")
    iq_int8 = np.empty((tx_signal.size * 2,), dtype=np.int8)
    iq_int8[0::2] = (np.real(tx_signal) * 127).astype(np.int8)
    iq_int8[1::2] = (np.imag(tx_signal) * 127).astype(np.int8)
    
    # Save the file
    filename = "ni_ofdm_tx.iq"
    with open(filename, "wb") as f: 
        f.write(iq_int8.tobytes())
        
    print(f"[{get_ts()}] 🚀 SUCCESS: Saved to {filename}. Ready for NI AWG Broadcast.")
