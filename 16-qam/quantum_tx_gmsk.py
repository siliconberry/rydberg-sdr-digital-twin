import numpy as np
import time
import datetime
import subprocess
import os
from scipy import signal

# --- 1. GMSK Mathematical Setup ---
def generate_gmsk_baseband(bits, sps, bt=0.3):
    """Generates a Constant-Envelope GMSK Waveform"""
    # 1. Convert binary (0, 1) to NRZ (-1, +1)
    nrz = np.array(bits) * 2.0 - 1.0
    
    # 2. Upsample by SPS
    upsampled = np.zeros(len(nrz) * sps)
    upsampled[::sps] = nrz
    
    # 3. Create the Gaussian Low-Pass Filter
    t = np.arange(-4 * sps, 4 * sps + 1) / sps
    alpha = np.sqrt(np.log(2) / 2) / bt
    h = (np.sqrt(np.pi) / alpha) * np.exp(-(np.pi * t / alpha)**2)
    h /= np.sum(h) # Normalize
    
    # 4. Filter the upsampled pulses (Smooths the transitions)
    filtered = signal.convolve(upsampled, h, mode='same')
    
    # 5. Integrate the frequency to get Continuous Phase
    # For MSK, the phase changes by exactly +/- pi/2 over one symbol
    phase = np.cumsum(filtered) * (np.pi / (2 * sps))
    
    # 6. Convert Phase to Complex IQ (Amplitude is always 1.0!)
    iq = np.exp(1j * phase)
    return iq

# Barker 13 sequence for razor-sharp correlation
preamble_bits = [1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1]

def generate_swept_file(filename, num_bits, sps):
    # Generate random payload
    payload_bits = np.random.randint(0, 2, num_bits).tolist()
    packet_bits = preamble_bits + payload_bits

    # Generate the GMSK baseband
    baseband = generate_gmsk_baseband(packet_bits, sps=sps, bt=0.3)
    
    # Scale to 8-bit integers for HackRF. 
    # Because amplitude is constant 1.0, we can safely max out the DAC at 100 without clipping!
    hackrf_iq = np.empty((baseband.size * 2,), dtype=np.int8)
    hackrf_iq[0::2] = (np.real(baseband) * 40).astype(np.int8)
    hackrf_iq[1::2] = (np.imag(baseband) * 40).astype(np.int8)

    with open(filename, 'wb') as f:
        f.write(hackrf_iq.tobytes())

if __name__ == "__main__":
    print("🚀 Starting GMSK Constant-Envelope Sweep...")
    
    sweep_sps_tiers = [16, 8, 4]
    
    # Notice we can safely turn the VGA up now because GMSK has NO amplitude spikes!
    TX_VGA = "2" 
    
    for sps in sweep_sps_tiers:
        bandwidth_khz = 2000.0 / sps
        filename = f"tx_gmsk_{sps}sps.iq"
        
        print(f"\n📡 Generating GMSK payload with SPS={sps} (~{bandwidth_khz:.1f} kHz BW)...")
        # 5000 bits ensures a solid continuous burst
        generate_swept_file(filename, num_bits=5000, sps=sps)
        
        cmd = [
            "hackrf_transfer",
            "-t", filename,
            "-f", "433920000",
            "-s", "2000000",
            "-x", TX_VGA,
            "-a", "0",
            "-R" 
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
        
    print("✅ GMSK Sweep Complete.")
