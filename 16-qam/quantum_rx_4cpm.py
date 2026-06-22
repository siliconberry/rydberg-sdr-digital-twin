import numpy as np
import time
import datetime
import sys
from rtlsdr import RtlSdr
from scipy import signal

sdr = RtlSdr()
sdr.sample_rate = 2.0e6  
sdr.center_freq = 433.92e6  

preamble_bits = [1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1]
sps = 4 

def generate_4cpm_baseband(bits, sps, bt=0.3):
    if len(bits) % 2 != 0: bits.append(0)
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

def decode_4cpm_channel(raw_payload):
    fm_payload = np.angle(raw_payload[1:] * np.conjugate(raw_payload[:-1]))
    fm_payload -= np.median(fm_payload) 
    
    best_evm = 999.0
    
    for phase_offset in range(sps):
        center_samples = fm_payload[phase_offset :: sps][:1990] 
        
        # Standard deviation of uniform states [-3, -1, 1, 3] is approx 2.236
        # This scales the waveform so the peaks sit nicely around the 4 slicer levels
        scale_factor = np.std(center_samples) / 2.236
        if scale_factor == 0: scale_factor = 1.0
            
        for test_symbols in [center_samples / scale_factor, -center_samples / scale_factor]:
            
            # --- THE 4-ARY SLICER ---
            ideal = np.zeros_like(test_symbols)
            ideal[test_symbols >= 2.0] = 3.0
            ideal[(test_symbols >= 0.0) & (test_symbols < 2.0)] = 1.0
            ideal[(test_symbols >= -2.0) & (test_symbols < 0.0)] = -1.0
            ideal[test_symbols < -2.0] = -3.0
            
            # EVM normalized by the max amplitude (3.0)
            test_evm = np.sqrt(np.mean((test_symbols - ideal)**2)) * 100.0 / 3.0
            if test_evm < best_evm:
                best_evm = test_evm
    return best_evm

if __name__ == "__main__":
    print("⏳ Flushing initial hardware transients...")
    for _ in range(5): sdr.read_samples(1024 * 64)
    print("👍 Hardware settled at 2.0 MSPS.")
    print("🎧 4-CPM DUAL-CORE RADAR ONLINE. Hunting for 2.0 Mbps targets...")
    print("-" * 70)

    sos_filter = signal.butter(8, 300e3, 'low', fs=2.0e6, output='sos')
    
    ideal_ref = generate_4cpm_baseband(preamble_bits, sps)
    ref_fm = np.angle(ideal_ref[1:] * np.conjugate(ideal_ref[:-1]))
    ref_fm -= np.median(ref_fm)
    
    LOCK_THRESHOLD = 4.5 

    try:
        while True:
            sdr.read_samples(1024 * 64)
            samples = sdr.read_samples(1024 * 256)
            samples -= np.mean(samples)

            t = np.arange(len(samples)) / 2.0e6
            mixed_A = samples * np.exp(1j * 2 * np.pi * 400e3 * t)
            channel_A_clean = signal.sosfiltfilt(sos_filter, mixed_A)

            fm_demod_A = np.angle(channel_A_clean[1:] * np.conjugate(channel_A_clean[:-1]))
            
            corr = signal.correlate(fm_demod_A, ref_fm, mode='valid', method='fft')
            corr_abs = np.abs(corr)
            corr_abs[:50] = 0; corr_abs[-50:] = 0
            
            peak_idx = np.argmax(corr_abs)
            mean_noise = np.mean(corr_abs)
            snr_ratio = corr_abs[peak_idx] / mean_noise if mean_noise > 0 else 0

            sys.stdout.write(f"\r📡 4-CPM SCANNING -> SNR: {snr_ratio:.1f}x       ")
            sys.stdout.flush()

            if snr_ratio > LOCK_THRESHOLD:
                print("\n")
                now = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
                start_idx = peak_idx + len(ideal_ref)
                end_idx = start_idx + (1000 * sps) # 1000 symbols = 2000 bits!

                if end_idx < len(samples):
                    payload_A = channel_A_clean[start_idx:end_idx]
                    power_A = 10 * np.log10(np.mean(np.abs(payload_A)**2) + 1e-12)
                    evm_A = decode_4cpm_channel(payload_A)
                    
                    mixed_B = samples * np.exp(1j * 2 * np.pi * -400e3 * t)
                    channel_B_clean = signal.sosfiltfilt(sos_filter, mixed_B)
                    payload_B = channel_B_clean[start_idx:end_idx]
                    power_B = 10 * np.log10(np.mean(np.abs(payload_B)**2) + 1e-12)
                    evm_B = decode_4cpm_channel(payload_B)

                    print(f"[{now}] 🎯 4-CPM DUAL-CARRIER LOCKED! (Total Rate: 2.0 Mbps)")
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
