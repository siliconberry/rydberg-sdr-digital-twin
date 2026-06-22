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

# --- 2. Mathematical Setup ---
levels = [-5, -3, -1, 1, 3, 5]
qam32_ideal = []
for r in levels:
    for i in levels:
        if abs(r) == 5 and abs(i) == 5:
            continue
        qam32_ideal.append(complex(r, i))

qam32_ideal = np.array(qam32_ideal) / np.sqrt(20.0)
preamble_bits = np.array([1, 1, -1, 1, -1, -1, 1, 1, -1, 1])
preamble_base = (preamble_bits + 0j) * (3.0 / np.sqrt(20.0))

def calculate_evm(payload_samples):
    norm_samples = payload_samples / np.sqrt(np.mean(np.abs(payload_samples)**2))
    errors = []
    for s in norm_samples:
        distances = np.abs(qam32_ideal - s)
        errors.append(np.min(distances))
    evm_rms = np.sqrt(np.mean(np.square(errors))) / np.max(np.abs(qam32_ideal))
    return evm_rms * 100.0

def decision_directed_pll(symbols, alpha=0.06, beta=0.002):
    phase_out = np.zeros(len(symbols), dtype=complex)
    phase_est = 0.0
    freq_est = 0.0
    for i, sym in enumerate(symbols):
        sym_corrected = sym * np.exp(-1j * phase_est)
        phase_out[i] = sym_corrected
        distances = np.abs(qam32_ideal - sym_corrected)
        decision = qam32_ideal[np.argmin(distances)]
        error = np.angle(sym_corrected * np.conjugate(decision))
        freq_est += beta * error
        phase_est += alpha * error + freq_est
    return phase_out

def save_constellation_plot(iq_symbols, evm_val, sps_val):
    norm_symbols = iq_symbols / np.sqrt(np.mean(np.abs(iq_symbols)**2))
    plt.figure(figsize=(7, 7))
    plt.scatter(np.real(norm_symbols), np.imag(norm_symbols), color='blue', s=8, alpha=0.6)
    plt.scatter(np.real(qam32_ideal), np.imag(qam32_ideal), color='red', marker='x', s=40, linewidth=2)
    bw_khz = 2000 / sps_val
    plt.title(f"Rydberg 32-QAM | BW: {bw_khz:.1f} kHz | EVM: {evm_val:.2f}%", fontsize=12, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.xlim([-2.0, 2.0])
    plt.ylim([-2.0, 2.0])
    filename = f"rydberg_32qam_{int(bw_khz)}khz.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    print("⏳ Flushing initial hardware transients...")
    for _ in range(5):
        sdr.read_samples(1024 * 64)
    print("👍 Hardware settled at 2.0 MSPS.")
    print("🎧 EMI-HARDENED RADAR ONLINE. Hunting for [16, 8, 4]...")
    print("-" * 70)

    target_tiers = [16, 8, 4]
    found_tiers = set()
    LOCK_THRESHOLD = 12.0 

    try:
        while len(found_tiers) < len(target_tiers):
            sdr.read_samples(1024 * 128)
            samples = sdr.read_samples(1024 * 512)
            samples_normalized = samples - np.mean(samples)

            best_snr = 0.0
            active_sps = 0
            sync_index = 0
            radar_pings = []

            for test_sps in target_tiers:
                if test_sps in found_tiers:
                    continue 

                ref = np.repeat(preamble_base, test_sps)
                ref_norm = ref / np.linalg.norm(ref)
                
                corr = signal.correlate(samples_normalized, ref_norm, mode='valid', method='fft')
                corr_abs = np.abs(corr)
                
                corr_abs[:50] = 0
                corr_abs[-50:] = 0
                
                peak_idx = np.argmax(corr_abs)
                peak_val = corr_abs[peak_idx]
                mean_noise = np.mean(corr_abs)
                
                snr_ratio = peak_val / mean_noise if mean_noise > 0 else 0
                radar_pings.append(f"SPS {test_sps}: {snr_ratio:.1f}x")
                
                if snr_ratio > best_snr and snr_ratio > LOCK_THRESHOLD:
                    
                    # --- The EMI Rejector (PAPR Check) ---
                    ref_len = len(np.repeat(preamble_base, test_sps))
                    test_start = peak_idx + ref_len
                    test_end = test_start + 2000
                    
                    if test_end < len(samples_normalized):
                        test_window = np.abs(samples_normalized[test_start:test_end])
                        peak_power = np.max(test_window)
                        avg_power = np.mean(test_window)
                        
                        papr = peak_power / avg_power if avg_power > 0 else 999
                        
                        # Discard static pops (like chargers/switches)
                        if papr > 8.0:
                            continue 
                            
                    best_snr = snr_ratio
                    active_sps = test_sps
                    sync_index = peak_idx

            sys.stdout.write(f"\r📡 SCANNING -> {' | '.join(radar_pings)}       ")
            sys.stdout.flush()

            if best_snr > LOCK_THRESHOLD:
                print("\n") 
                now = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
                ref_len = len(np.repeat(preamble_base, active_sps))
                start_data = sync_index + ref_len
                end_data = start_data + (2000 * active_sps)

                if end_data < len(samples_normalized):
                    print(f"[{now}] 🎯 TARGET LOCKED! SPS: {active_sps} | SNR: {best_snr:.1f}x")
                    
                    raw_payload = samples_normalized[start_data:end_data]
                    best_evm = 999.0
                    best_symbols = None
                    
                    for phase in range(active_sps):
                        test_symbols = raw_payload[phase::active_sps][:2000] 
                        test_evm = calculate_evm(test_symbols)
                        if test_evm < best_evm:
                            best_evm = test_evm
                            best_symbols = test_symbols

                    coarse_symbols = best_symbols
                    best_coarse_evm = 999.0
                    for angle in np.linspace(0, 2 * np.pi, 72): 
                        rotated_symbols = best_symbols * np.exp(1j * angle)
                        rotated_evm = calculate_evm(rotated_symbols)
                        if rotated_evm < best_coarse_evm:
                            best_coarse_evm = rotated_evm
                            coarse_symbols = rotated_symbols

                    final_symbols = decision_directed_pll(coarse_symbols, alpha=0.06, beta=0.002)
                    best_evm = calculate_evm(final_symbols)
                    
                    pll_status = "Bypassed" if best_evm > best_coarse_evm else "Locked"
                    if best_evm > best_coarse_evm:
                        final_symbols = coarse_symbols
                        best_evm = best_coarse_evm

                    power = 10 * np.log10(np.mean(np.abs(final_symbols)**2))
                    print(f"[{now}] 📊 LIVE METRICS (SPS {active_sps}) -> Power: {power:.1f} dB | PLL: {pll_status} | EVM: {best_evm:.2f}%")
                    save_constellation_plot(final_symbols, best_evm, active_sps)

                    try:
                        pt = Point("quantum_link") \
                            .field("evm_percent", best_evm) \
                            .field("power_db", power) \
                            .field("active_sps", active_sps) \
                            .field("snr_ratio", float(best_snr))
                        write_api.write(bucket="sdr_data", org=config.INFLUX_ORG, record=pt)
                    except Exception:
                        pass 
                    
                    found_tiers.add(active_sps)
                    # Clear hardware buffers
                    sdr.center_freq = 433.92e6
                    time.sleep(1.5)

        print("\n✅ All 3 Target Tiers Successfully Captured and Processed.")
        sdr.close()
        influx_client.close()

    except KeyboardInterrupt:
        now = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"\n\n[{now}] 🛑 Intercepted Ctrl+C! Shutting down hardware gracefully...")
        sdr.close()
        influx_client.close()
        print("Done.")
        sys.exit(0)
