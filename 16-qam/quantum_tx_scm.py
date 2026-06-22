import numpy as np
import time
import datetime
import subprocess
import os
from scipy import signal

def generate_gmsk_baseband(bits, sps, bt=0.3):
    nrz = np.array(bits) * 2.0 - 1.0
    upsampled = np.zeros(len(nrz) * sps)
    upsampled[::sps] = nrz
    t = np.arange(-4 * sps, 4 * sps + 1) / sps
    alpha = np.sqrt(np.log(2) / 2) / bt
    h = (np.sqrt(np.pi) / alpha) * np.exp(-(np.pi * t / alpha)**2)
    h /= np.sum(h)
    filtered = signal.convolve(upsampled, h, mode='same')
    phase = np.cumsum(filtered) * (np.pi / (2 * sps))
    return np.exp(1j * phase)


def generate_4cpm_baseband(bits, sps, bt=0.3):
    """Generates a 4-ary Constant-Envelope CPM Waveform"""

    # 1. Ensure we have an even number of bits
    if len(bits) % 2 != 0:
        bits.append(0)

    # 2. Group bits into pairs and map to 4-ary symbols (-3, -1, +1, +3)
    symbols = []
    for i in range(0, len(bits), 2):
        pair = (bits[i], bits[i+1])
        if pair == (0, 0): symbols.append(-3)
        elif pair == (0, 1): symbols.append(-1)
        elif pair == (1, 0): symbols.append(1)
        elif pair == (1, 1): symbols.append(3)

    symbols = np.array(symbols)

    # 3. Upsample by SPS
    upsampled = np.zeros(len(symbols) * sps)
    upsampled[::sps] = symbols

    # 4. Gaussian Low-Pass Filter
    t = np.arange(-4 * sps, 4 * sps + 1) / sps
    alpha = np.sqrt(np.log(2) / 2) / bt
    h = (np.sqrt(np.pi) / alpha) * np.exp(-(np.pi * t / alpha)**2)
    h /= np.sum(h)
    filtered = signal.convolve(upsampled, h, mode='same')

    # 5. Integrate frequency to Continuous Phase
    # We use a modulation index (h_mod) to control how wide the phase swings.
    # For 4-ary, a modulation index of 0.25 keeps the spectrum tight.
    h_mod = 0.25
    phase = np.cumsum(filtered) * (h_mod * np.pi / sps)

    # 6. Convert to Complex IQ (Amplitude is still perfectly constant at 1.0!)
    iq = np.exp(1j * phase)
    return iq

preamble_bits = [1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1]

if __name__ == "__main__":
    print("🚀 Starting Dual-Channel SCM-GMSK Generator (1.0 Mbps Target)...")
    
    sps = 4 # 500 kHz bandwidth per channel
    num_bits = 8000
    
    # Generate two independent data streams
    payload_A = np.random.randint(0, 2, num_bits).tolist()
    payload_B = np.random.randint(0, 2, num_bits).tolist()
    
    #iq_A = generate_4cpm_baseband(preamble_bits + payload_A, sps)
    iq_A = generate_gmsk_baseband(preamble_bits + payload_A, sps)
    #iq_B = generate_4cpm_baseband(preamble_bits + payload_B, sps)
    iq_B = generate_gmsk_baseband(preamble_bits + payload_B, sps)
    
    # --- DIGITAL UP-CONVERSION (DUC) ---
    # Shift Channel A down to -400 kHz
    # Shift Channel B up to +400 kHz
    sample_rate = 2.0e6
    t = np.arange(len(iq_A)) / sample_rate
    
    iq_A_shifted = iq_A * np.exp(1j * 2 * np.pi * -400e3 * t)
    iq_B_shifted = iq_B * np.exp(1j * 2 * np.pi * 400e3 * t)
    
    # Combine the streams
    combined_iq = iq_A_shifted + iq_B_shifted
    
    # Normalize to prevent DAC clipping (adding two waves creates peaks)
    combined_iq /= np.max(np.abs(combined_iq))
    
    # Scale to 8-bit for HackRF (Keep it around 50 to prevent amplifier saturation)
    hackrf_iq = np.empty((combined_iq.size * 2,), dtype=np.int8)
    hackrf_iq[0::2] = (np.real(combined_iq) * 50).astype(np.int8)
    hackrf_iq[1::2] = (np.imag(combined_iq) * 50).astype(np.int8)

    filename = "tx_scm_gmsk.iq"
    with open(filename, 'wb') as f:
        f.write(hackrf_iq.tobytes())

    # Turn off hardware amp (-a 0), keep VGA safe (-x 5)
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
    print(f"[{now}] 🔴 HackRF TX Engaged: Broadcasting Dual-Carrier at 1.0 Mbps for 10s...")
    
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(10)
    
    proc.terminate()
    proc.wait() 
    os.remove(filename)
    
    print("✅ SCM Sweep Complete.")
