import numpy as np
import datetime
import os

def get_ts(): 
    """
    FLOW EXPLANATION:
    1. Fetch the current system time.
    2. Format it into a standard timestamp string down to the millisecond.
    3. Return the string for precise terminal logging.
    """
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

# --- WIDEBAND OFDM CONFIGURATION ---
NUM_SUBCARRIERS = 256    # Large FFT size for wideband SDR integration
CP_LENGTH = 64           # Extended Cyclic Prefix to combat severe atomic memory/ISI
NUM_SYMBOLS = 1000       # Total frames per transmission block

def generate_wideband_ofdm():
    """
    FLOW EXPLANATION:
    1. Initialize an empty list to aggregate the time-domain OFDM frames.
    2. Loop through the desired number of symbol frames.
    3. For each frame, generate an array of random complex numbers mapped to a 16-QAM constellation.
    4. Normalize the QAM symbols to unit power.
    5. Perform an Inverse Fast Fourier Transform (IFFT) to multiplex the 256 subcarriers into the time domain.
    6. Extract the last 'CP_LENGTH' samples of the time-domain symbol and prepend them to the front (Cyclic Prefix) to act as an atomic transient buffer.
    7. Concatenate all frames into a single continuous wideband array.
    8. Normalize the final global array to a maximum amplitude of 1.0 to prevent Digital-to-Analog Converter (DAC) clipping.
    """
    print(f"[{get_ts()}] 🌊 Initializing SDR Wideband OFDM Transmitter...")
    print(f"[{get_ts()}] ⚙️ Subcarriers: {NUM_SUBCARRIERS} | CP Length: {CP_LENGTH}")
    
    ofdm_tx_signal = []
    
    for frame in range(NUM_SYMBOLS):
        # Generate 16-QAM payload
        qam_symbols = np.random.choice([-3, -1, 1, 3], NUM_SUBCARRIERS) + \
                      1j * np.random.choice([-3, -1, 1, 3], NUM_SUBCARRIERS)
                      
        qam_symbols = qam_symbols / np.max(np.abs(qam_symbols))
        
        # OFDM Multiplexing (IFFT)
        time_domain = np.fft.ifft(qam_symbols)
        
        # Add Cyclic Prefix
        ofdm_frame = np.concatenate((time_domain[-CP_LENGTH:], time_domain))
        ofdm_tx_signal.extend(ofdm_frame)
        
    tx_array = np.array(ofdm_tx_signal)
    tx_array = tx_array / np.max(np.abs(tx_array))
    
    print(f"[{get_ts()}] ✅ Wideband Waveform Generation Complete.")
    return tx_array

if __name__ == "__main__":
    """
    FLOW EXPLANATION:
    1. Call the generation function to get the raw complex floating-point baseband signal.
    2. Scale the complex floats (ranging from -1.0 to 1.0) by 127.
    3. Interleave the Real (I) and Imaginary (Q) components into a single 1D array.
    4. Cast the array to 8-bit integers (Int8), the standard hardware format for high-speed SDRs.
    5. Write the raw binary bytes to a standard '.iq' file.
    """
    tx_complex = generate_wideband_ofdm()
    
    iq_int8 = np.empty((tx_complex.size * 2,), dtype=np.int8)
    iq_int8[0::2] = (np.real(tx_complex) * 127).astype(np.int8)
    iq_int8[1::2] = (np.imag(tx_complex) * 127).astype(np.int8)
    
    filename = "sdr_wideband_tx.iq"
    with open(filename, "wb") as f: 
        f.write(iq_int8.tobytes())
        
    print(f"[{get_ts()}] 🚀 SUCCESS: Raw Payload saved to {filename}")
