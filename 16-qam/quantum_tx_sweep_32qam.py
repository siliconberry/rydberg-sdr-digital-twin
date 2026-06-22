import numpy as np
import time
import datetime
import subprocess
import os

# --- Mathematical Setup ---
levels = [-5, -3, -1, 1, 3, 5]
qam32_alphabet = []
for r in levels:
    for i in levels:
        if abs(r) == 5 and abs(i) == 5:
            continue
        qam32_alphabet.append(complex(r, i))

qam32_alphabet = np.array(qam32_alphabet) / np.sqrt(20.0)
preamble_bits = np.array([1, 1, -1, 1, -1, -1, 1, 1, -1, 1])
preamble_iq = (preamble_bits + 0j) * (3.0 / np.sqrt(20.0))

def generate_swept_file(filename, num_symbols, sps):
    """Generates a seamless, unpadded IQ file for continuous -R looping"""
    data_indices = np.random.randint(0, 32, num_symbols) 
    payload_iq = qam32_alphabet[data_indices]
    packet = np.concatenate((preamble_iq, payload_iq))

    baseband = np.repeat(packet, sps)
    
    hackrf_iq = np.empty((baseband.size * 2,), dtype=np.int8)
    hackrf_iq[0::2] = (np.real(baseband) * 85).astype(np.int8)
    hackrf_iq[1::2] = (np.imag(baseband) * 85).astype(np.int8)

    with open(filename, 'wb') as f:
        f.write(hackrf_iq.tobytes())

if __name__ == "__main__":
    print("🚀 Starting Production Software-Defined Bandwidth Sweep...")
    
    # Dropped SPS 32. Sweeping 16, 8, 4.
    sweep_sps_tiers = [16, 8, 4]
    
    # TX_VGA 5 keeps the power in the safe -15dB linear zone to prevent clipping
    TX_VGA = "5" 
    
    for sps in sweep_sps_tiers:
        bandwidth_khz = 2000.0 / sps
        filename = f"tx_payload_{sps}sps.iq"
        
        print(f"\n📡 Generating payload with SPS={sps} (~{bandwidth_khz:.1f} kHz BW)...")
        generate_swept_file(filename, num_symbols=2000, sps=sps)
        
        cmd = [
            "hackrf_transfer",
            "-t", filename,
            "-f", "433920000",
            "-s", "2000000",
            "-x", TX_VGA,
            "-a", "1",
            "-R" # Seamless loop
        ]
        
        now = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"[{now}] 🔴 HackRF TX LED Engaged (Broadcasting for 10s)...")
        
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(10)
        
        proc.terminate()
        proc.wait() 
        os.remove(filename)
        
        now_end = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"[{now_end}] ⏸️ Pausing for atomic relaxation...")
        time.sleep(2)
        
    print("✅ 32-QAM Sweep Complete.")
