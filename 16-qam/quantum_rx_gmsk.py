import numpy as np
import time
import datetime
import sys
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from rtlsdr import RtlSdr
from scipy import signal
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS
import config

# --- 1. Hardware Setup ---
sdr = RtlSdr()
sdr.sample_rate = 2.0e6  
sdr.center_freq = 433.92e6  

influx_client = InfluxDBClient(url=config.INFLUX_URL, token=config.INFLUX_TOKEN)
write_api = influx_client.write_api(write_options=SYNCHRONOUS)

# --- 2. GMSK Math Engine ---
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

def save_gmsk_plot(soft_symbols, evm_val, sps_val):
    plt.figure(figsize=(8, 4))
    jitter = np.random.normal(0, 0.05, len(soft_symbols))
    plt.scatter(soft_symbols, jitter, color='blue', s=8, alpha=0.4)
    plt.axvline(x=1.0, color='green', linestyle='--', linewidth=2, label='Ideal +1')
    plt.axvline(x=-1.0, color='red', linestyle='--', linewidth=2, label='Ideal -1')
    
    bw_khz = 2000 / sps_val
    plt.title(f"Rydberg GMSK | BW: {bw_khz:.1f} kHz | Phase Error: {evm_val:.2f}%", fontsize=12, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.xlim([-2.0, 2.0])
    plt.ylim([-0.5, 0.5])
    plt.yticks([]) 
    plt.legend()
    filename = f"rydberg_gmsk_{int(bw_khz)}khz.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    print("⏳ Flushing initial hardware transients...")
    for _ in range(5):
        sdr.read_samples(1024 * 64)
    print("👍 Hardware settled at 2.0 MSPS.")
    print("🎧 GMSK RADAR ONLINE. Hunting for Constant-Envelope targets...")
    print("-" * 70)

    target_tiers = [16, 8, 4]
    found_tiers = set()
    LOCK_THRESHOLD = 8.0 

    try:
        while len(found_tiers) < len(target_tiers):
            sdr.read_samples(1024 * 128)
            samples = sdr.read_samples(1024 * 512)
            samples_normalized = samples - np.mean(samples)

            # Safer FM Demodulation (Prevents boundary wrapping artifacts)
            fm_demod = np.angle(samples_normalized[1:] * np.conjugate(samples_normalized[:-1]))

            best_snr = 0.0
            active_sps = 0
            sync_index = 0
            radar_pings = []

            for test_sps in target_tiers:
                if test_sps in found_tiers:
                    continue 

                ref_iq = generate_gmsk_baseband(preamble_bits, test_sps)
                ref_fm = np.angle(ref_iq[1:] * np.conjugate(ref_iq[:-1]))
                ref_fm -= np.mean(ref_fm)
                
                corr = signal.correlate(fm_demod, ref_fm, mode='valid', method='fft')
                corr_abs = np.abs(corr)
                corr_abs[:50] = 0; corr_abs[-50:] = 0
                
                peak_idx = np.argmax(corr_abs)
                mean_noise = np.mean(corr_abs)
                snr_ratio = corr_abs[peak_idx] / mean_noise if mean_noise > 0 else 0
                radar_pings.append(f"SPS {test_sps}: {snr_ratio:.1f}x")
                
                if snr_ratio > best_snr and snr_ratio > LOCK_THRESHOLD:
                    best_snr = snr_ratio
                    active_sps = test_sps
                    sync_index = peak_idx

            sys.stdout.write(f"\r📡 GMSK SCANNING -> {' | '.join(radar_pings)}       ")
            sys.stdout.flush()

            if best_snr > LOCK_THRESHOLD:
                print("\n") 
                now = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
                ref_len = len(generate_gmsk_baseband(preamble_bits, active_sps))
                
                start_data = sync_index + ref_len
                end_data = start_data + (2000 * active_sps)

                if end_data < len(samples_normalized):
                    raw_payload = samples_normalized[start_data:end_data]
                    power = 10 * np.log10(np.mean(np.abs(raw_payload)**2))
                    
                    if power > -1.0:
                        print(f"[{now}] ⚠️ REJECTED: Signal clipped at {power:.1f} dB")
                        time.sleep(1)
                        continue
                    

                    # --- DIRECT FM DEMODULATION (ISI-HARDENED) ---
                    fm_payload = np.angle(raw_payload[1:] * np.conjugate(raw_payload[:-1]))
                    
                    # CFO Removal: Median is immune to data-dependent skewing
                    fm_payload -= np.median(fm_payload) 
                    
                    best_evm = 999.0
                    best_soft_symbols = None
                    
                    # --- THE AUTO-SYNC SWEEP ---
                    for phase_offset in range(active_sps):
                        center_samples = fm_payload[phase_offset :: active_sps][:1990] 
                        
                        # Scale using standard deviation to account for Gaussian blurring (ISI)
                        scale_factor = np.std(center_samples) 
                        if scale_factor == 0: 
                            scale_factor = 1.0
                            
                        soft_symbols_normal = center_samples / scale_factor
                        soft_symbols_inverted = -center_samples / scale_factor
                        
                        for test_symbols in [soft_symbols_normal, soft_symbols_inverted]:
                            ideal_symbols = np.sign(test_symbols)
                            test_evm = np.sqrt(np.mean((test_symbols - ideal_symbols)**2)) * 100.0
                            
                            if test_evm < best_evm:
                                best_evm = test_evm
                                best_soft_symbols = test_symbols

                    # --- EVM 2FA GHOST REJECTOR ---
                    # Because we lack a Viterbi Equalizer, GMSK EVM will naturally read high.
                    # If the EVM is completely destroyed (>85%) AND the SNR is borderline, reject it.
                    if best_evm > 85.0 and best_snr < 15.0:
                        print(f"[{now}] 👻 REJECTED: Harmonic Ghost Detected (SNR: {best_snr:.1f}x, EVM: {best_evm:.1f}%)")
                        time.sleep(1)
                        continue

                    print(f"[{now}] 🎯 TARGET LOCKED! SPS: {active_sps} | SNR: {best_snr:.1f}x")
                    print(f"[{now}] 📊 LIVE METRICS (SPS {active_sps}) -> Power: {power:.1f} dB | Demod: Direct FM | Phase Error: {best_evm:.2f}%")
                    
                    save_gmsk_plot(best_soft_symbols, best_evm, active_sps)
                    
                    found_tiers.add(active_sps)


                    print(f"[{now}] 🛑 Waiting for HackRF transmission to finish...")
                    while True:
                        flush = sdr.read_samples(1024 * 256) # Keep the hardware buffer empty
                        flush_normalized = flush - np.mean(flush)
                        current_power = 10 * np.log10(np.mean(np.abs(flush_normalized)**2) + 1e-12)

                        # If the power drops by more than 6 dB, the TX has turned off
                        if current_power < (power - 6.0):
                            break

                    quiet_time = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    print(f"[{quiet_time}] 🤫 Channel clear. Resuming radar...")

                    sdr.center_freq = 433.92e6
                    time.sleep(0.5)

        print("\n✅ All 3 Target Tiers Successfully Captured and Processed.")
        sdr.close()




    except KeyboardInterrupt:
        now = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"\n\n[{now}] 🛑 Intercepted Ctrl+C! Shutting down hardware gracefully...")
        sdr.close()
        print("Done.")
        sys.exit(0)
