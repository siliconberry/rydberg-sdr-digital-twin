import numpy as np
import time
import datetime
import subprocess
import os
from scipy import signal

# Updated to 14 bits so they pair perfectly into 7 symbols
preamble_bits = [1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1]

def generate_4cpm_baseband(bits, sps, bt=0.3):
    if len(bits) % 2 != 0:
        bits.append(0)
        
    symbols = []
    for i in range(0, len(bits), 2):
        pair = (bits[i], bits[i+1])
        if pair == (0, 0): symbols.append(-3)
        elif pair == (0, 1): symbols.append(-1)
        elif pair == (1, 0): symbols.append(1)
        elif pair == (1, 1): symbols.append(3)
        
    symbols = np.array(symbols)
    
    upsampled = np.zeros(len(symbols) * sps)
    upsampled[::sps] = symbols
    
    t = np.arange(-4 * sps, 4 * sps + 1) / sps
    alpha = np.sqrt(np.log(2) / 2) / bt
    h = (np.sqrt(np.pi) / alpha) * np.exp(-(np.pi * t / alpha)**2)
    h /= np.sum(h)
    filtered = signal.convolve(upsampled, h, mode='same')
    
    h_mod = 0.25 
    phase = np.cumsum(filtered) * (h_mod * np.pi / sps)
    
    return np.exp(1j * phase)

if __name__ == "__main__":
    print("🚀 Starting Dual-Channel 4-ary CPM Generator (2.0 Mbps Target)...")
    
    sps = 4 
    num_bits = 8000 
    
    payload_A = np.random.randint(0, 2, num_bits).tolist()
    payload_B = np.random.randint(0, 2, num_bits).tolist()
    
    iq_A = generate_4cpm_baseband(preamble_bits + payload_A, sps)
    iq_B = generate_4cpm_baseband(preamble_bits + payload_B, sps)
    
    sample_rate = 2.0e6
    t = np.arange(len(iq_A)) / sample_rate
    
    iq_A_shifted = iq_A * np.exp(1j * 2 * np.pi * -400e3 * t)
    iq_B_shifted = iq_B * np.exp(1j * 2 * np.pi * 400e3 * t)
    
    combined_iq = iq_A_shifted + iq_B_shifted
    combined_iq /= np.max(np.abs(combined_iq))
    
    hackrf_iq = np.empty((combined_iq.size * 2,), dtype=np.int8)
    hackrf_iq[0::2] = (np.real(combined_iq) * 50).astype(np.int8)
    hackrf_iq[1::2] = (np.imag(combined_iq) * 50).astype(np.int8)

    filename = "tx_4cpm.iq"
    with open(filename, 'wb') as f:
        f.write(hackrf_iq.tobytes())

    cmd = [
        "hackrf_transfer",
        "-t", filename,
        "-f", "433920000",
        "-s", "2000000",
        "-x", "5", 
        "-a", "0",
        "-R" 
    ]
    
    now = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{now}] 🔴 HackRF TX Engaged: Broadcasting 2.0 Mbps for 10s...")
    
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(10)
    proc.terminate()
    proc.wait() 
    os.remove(filename)
    print("✅ 4-CPM Sweep Complete.")
