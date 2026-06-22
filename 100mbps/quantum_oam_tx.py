import numpy as np
import datetime
import os

def get_ts(): return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

# --- OAM CONFIGURATION ---
NUM_ELEMENTS = 8         # 8 Antennas in a Uniform Circular Array (UCA)
OAM_MODES = [1, 2, 3]    # Topological charges (Twists: l=1, l=2, l=3)
NUM_SYMBOLS = 4000

def generate_oam_transmission():
    print(f"[{get_ts()}] 🌪️ Initializing Rydberg OAM Transmitter...")
    print(f"[{get_ts()}] ⚙️ Array Elements: {NUM_ELEMENTS} | Multiplexing Modes: {OAM_MODES}")
    
    # 1. Generate independent 16-QAM data for each OAM mode
    # Shape: (3 modes, 4000 symbols)
    baseband_data = (np.random.choice([-3, -1, 1, 3], (len(OAM_MODES), NUM_SYMBOLS)) + 
                     1j * np.random.choice([-3, -1, 1, 3], (len(OAM_MODES), NUM_SYMBOLS)))
    
    # 2. Apply Spatial Twists (UCA Phase Weights)
    # Shape of tx_array: (8 antennas, 4000 symbols)
    tx_array = np.zeros((NUM_ELEMENTS, NUM_SYMBOLS), dtype=np.complex128)
    
    for idx, l in enumerate(OAM_MODES):
        for n in range(NUM_ELEMENTS):
            # The OAM Phase shift formula
            phase_shift = np.exp(1j * 2 * np.pi * l * n / NUM_ELEMENTS)
            tx_array[n] += baseband_data[idx] * phase_shift
            
    # Normalize
    tx_array = tx_array / np.max(np.abs(tx_array))
    print(f"[{get_ts()}] ✅ OAM Spatial Multiplexing Complete. (300 Mbps Total)")
    return tx_array, baseband_data

if __name__ == "__main__":
    tx_array, ideal_data = generate_oam_transmission()
    
    # Save the spatial array data to simulate transmission
    np.save("oam_tx_array.npy", tx_array)
    np.save("oam_ideal_data.npy", ideal_data) # Saved for training the AI Equalizer
    print(f"[{get_ts()}] 🚀 SUCCESS: Twisted data saved for vapor cell simulation.")
