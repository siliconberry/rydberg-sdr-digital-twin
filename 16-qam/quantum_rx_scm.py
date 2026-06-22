import numpy as np
import time
import datetime
import sys
from rtlsdr import RtlSdr
from scipy import signal

# --- 1. Hardware Setup ---
sdr = RtlSdr()
sdr.sample_rate = 2.0e6  
sdr.center_freq = 433.92e6  

# --- 2. Math Engine ---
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

preamble_bits = [1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1]
sps = 4 # Fixed at 500 kHz per channel

def decode_fm_channel(raw_payload):
    fm_payload = np.angle(raw_payload[1:] * np.conjugate(raw_payload[:-1]))
    fm_payload -= np.median(fm_payload) 
    
    best_evm = 999.0
    for phase_offset in range(sps):
        center_samples = fm_payload[phase_offset :: sps][:1990] 
        scale_factor = np.std(center_samples) 
        if scale_factor == 0: scale_factor = 1.0
            
        for test_symbols in [center_samples / scale_factor, -center_samples / scale_factor]:
            ideal = np.sign(test_symbols)
            test_evm = np.sqrt(np.mean((test_symbols - ideal)**2)) * 100.0
            if test_evm < best_evm:
                best_evm = test_evm
    return best_evm

if __name__ == "__main__":
    print("⏳ Flushing initial hardware transients...")
    for _ in range(5): sdr.read_samples(1024 * 64)
    print("👍 Hardware settled at 2.0 MSPS.")
    print("🎧 DUAL-CORE RADAR ONLINE. Hunting for multiplexed SCM targets...")
    print("-" * 70)

    # UPGRADE 1 & 2: 8th-Order Filter for strict channel isolation
    sos_filter = signal.butter(8, 300e3, 'low', fs=2.0e6, output='sos')
    
    ideal_ref = generate_gmsk_baseband(preamble_bits, sps)
    ref_fm = np.angle(ideal_ref[1:] * np.conjugate(ideal_ref[:-1]))
    ref_fm -= np.median(ref_fm)
    
    # UPGRADE 3: Corrected Threshold for dense Dual-Carrier environments
    LOCK_THRESHOLD = 4.5 

    try:
        while True:
            sdr.read_samples(1024 * 64)
            samples = sdr.read_samples(1024 * 256)
            samples -= np.mean(samples)

            # --- DIGITAL DOWN CONVERSION (DDC) ---
            t = np.arange(len(samples)) / 2.0e6
            mixed_A = samples * np.exp(1j * 2 * np.pi * 400e3 * t)
            
            # ZERO-PHASE FILTERING (sosfiltfilt stops the phase from smearing!)
            channel_A_clean = signal.sosfiltfilt(sos_filter, mixed_A)

            fm_demod_A = np.angle(channel_A_clean[1:] * np.conjugate(channel_A_clean[:-1]))
            
            corr = signal.correlate(fm_demod_A, ref_fm, mode='valid', method='fft')
            corr_abs = np.abs(corr)
            corr_abs[:50] = 0; corr_abs[-50:] = 0
            
            peak_idx = np.argmax(corr_abs)
            mean_noise = np.mean(corr_abs)
            snr_ratio = corr_abs[peak_idx] / mean_noise if mean_noise > 0 else 0

            sys.stdout.write(f"\r📡 SCM SCANNING -> SNR: {snr_ratio:.1f}x       ")
            sys.stdout.flush()

            if snr_ratio > LOCK_THRESHOLD:
                print("\n")
                now = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
                start_idx = peak_idx + len(ideal_ref)
                end_idx = start_idx + (2000 * sps)

                if end_idx < len(samples):
                    # 1. Process Channel A
                    payload_A = channel_A_clean[start_idx:end_idx]
                    power_A = 10 * np.log10(np.mean(np.abs(payload_A)**2) + 1e-12)
                    evm_A = decode_fm_channel(payload_A)
                    
                    # 2. Process Channel B (Zero-Phase filtered as well!)
                    mixed_B = samples * np.exp(1j * 2 * np.pi * -400e3 * t)
                    channel_B_clean = signal.sosfiltfilt(sos_filter, mixed_B)
                    payload_B = channel_B_clean[start_idx:end_idx]
                    power_B = 10 * np.log10(np.mean(np.abs(payload_B)**2) + 1e-12)
                    evm_B = decode_fm_channel(payload_B)

                    print(f"[{now}] 🎯 DUAL-CARRIER LOCKED! (Total Rate: 1.0 Mbps)")
                    print(f"   ├─ Channel A (-400 kHz) | Power: {power_A:.1f} dB | EVM: {evm_A:.2f}%")
                    print(f"   └─ Channel B (+400 kHz) | Power: {power_B:.1f} dB | EVM: {evm_B:.2f}%")
                    
                    print(f"[{now}] 🛑 Waiting for TX to clear...")
                    time.sleep(12) 
                    print(f"[{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}] 🤫 Channel clear. Resuming radar...")
                    sdr.center_freq = 433.92e6
                    
    except KeyboardInterrupt:
        print("\n🛑 Shutting down.")
        sdr.close()
        sys.exit(0)
