import numpy as np
import subprocess
import time
import os

# --- 1. QAM-16 Constellation Setup ---
qam16_alphabet = np.array([
    -3-3j, -3-1j, -3+3j, -3+1j,
    -1-3j, -1-1j, -1+3j, -1+1j,
     3-3j,  3-1j,  3+3j,  3+1j,
     1-3j,  1-1j,  1+3j,  1+1j
]) / np.sqrt(10)

preamble_bits = np.array([1, 1, -1, 1, -1, -1, 1, 1, -1, 1])
preamble_iq = (preamble_bits + 0j) * (3.0 / np.sqrt(10))

def generate_swept_file(filename, num_symbols, sps):
    """Generates an IQ file with a specific Samples Per Symbol (SPS) factor"""
    data_indices = np.random.randint(0, 16, num_symbols)
    payload_iq = qam16_alphabet[data_indices]
    packet = np.concatenate((preamble_iq, payload_iq))
    
    # Dynamic pulse shaping based on the active sweep gear
    baseband = np.repeat(packet, sps)
    
    hackrf_iq = np.empty((baseband.size * 2,), dtype=np.int8)
    hackrf_iq[0::2] = (np.real(baseband) * 127).astype(np.int8)
    hackrf_iq[1::2] = (np.imag(baseband) * 127).astype(np.int8)
    
    with open(filename, 'wb') as f:
        f.write(hackrf_iq.tobytes())

if __name__ == "__main__":
    FREQ = "433920000" 
    TX_VGA = "30"       
    HARDWARE_RATE = "2000000"  # FIXED AT 2.0 MHz: Keeping the HackRF hardware happy!
    
    # SWEEP VIA SOFTWARE: Changing Samples Per Symbol (SPS)
    # This creates real bandwidth tiers: 62.5 kHz, 125 kHz, 250 kHz, and 500 kHz
    sweep_sps_tiers = [32, 16, 8, 4]
    
    print("🚀 Starting Smart Software-Defined Bandwidth Sweep...")
    
    for sps in sweep_sps_tiers:
        calculated_bandwidth_khz = (2000 / sps)
        print(f"\n📡 Generating payload with SPS={sps} (~{calculated_bandwidth_khz:.1f} kHz Modulation Bandwidth)...")
        
        filename = f"sweep_sps_{sps}.iq"
        generate_swept_file(filename, num_symbols=2000, sps=sps)
        
        # Command now uses the stable, legal 2.0 MHz hardware sample rate continuously
        cmd = [
            "hackrf_transfer", "-t", filename, 
            "-f", FREQ, "-s", HARDWARE_RATE, "-x", TX_VGA, "-R"
        ]
        
        print("🔴 HackRF Red TX LED should engage now...")
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(10) 
        proc.kill()
        
        os.remove(filename)
        print("⏸️ Pausing for atomic relaxation...")
        time.sleep(2)
        
    print("✅ Sweep Complete.")
