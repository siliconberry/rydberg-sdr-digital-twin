import numpy as np
import time
import matplotlib.pyplot as plt
from rtlsdr import RtlSdr
from scipy import signal
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS
import config

# --- 1. Hardware & Database Setup ---
sdr = RtlSdr()
sdr.sample_rate = 2.0e6  
sdr.center_freq = 433.92e6  
sdr.gain = 25               

influx_client = InfluxDBClient(url=config.INFLUX_URL, token=config.INFLUX_TOKEN)
write_api = influx_client.write_api(write_options=SYNCHRONOUS)

# --- 2. Mathematical Constellation & Reference Setup ---
levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7])
qam64_ideal = np.array([complex(r, i) for r in levels for i in levels])
qam64_ideal = qam64_ideal / np.sqrt(42.0)

preamble_bits = np.array([1, 1, -1, 1, -1, -1, 1, 1, -1, 1])
preamble_base = (preamble_bits + 0j) * (3.0 / np.sqrt(42.0))

def calculate_evm(payload_samples):
    norm_samples = payload_samples / np.sqrt(np.mean(np.abs(payload_samples)**2))
    errors = []
    for s in norm_samples:
        distances = np.abs(qam64_ideal - s)
        errors.append(np.min(distances))
    evm_rms = np.sqrt(np.mean(np.square(errors))) / np.max(np.abs(qam64_ideal))
    return evm_rms * 100.0

def decision_directed_pll(symbols, alpha=0.06, beta=0.002):
    """Phase-Locked Loop to untwist clock drift symbol-by-symbol."""
    phase_out = np.zeros(len(symbols), dtype=complex)
    phase_est = 0.0
    freq_est = 0.0
    
    for i, sym in enumerate(symbols):
        sym_corrected = sym * np.exp(-1j * phase_est)
        phase_out[i] = sym_corrected
        
        distances = np.abs(qam64_ideal - sym_corrected)
        decision = qam64_ideal[np.argmin(distances)]
        
        error = np.angle(sym_corrected * np.conjugate(decision))
        freq_est += beta * error
        phase_est += alpha * error + freq_est
        
    return phase_out

def save_constellation_plot(iq_symbols, evm_val, sps_val):
    norm_symbols = iq_symbols / np.sqrt(np.mean(np.abs(iq_symbols)**2))
    plt.figure(figsize=(7, 7))
    plt.scatter(np.real(norm_symbols), np.imag(norm_symbols), color='blue', s=4, alpha=0.5, label='Received')
    plt.scatter(np.real(qam64_ideal), np.imag(qam64_ideal), color='red', marker='x', s=30, linewidth=1.5, label='Ideal Grid')
    
    bw_khz = 2000 / sps_val
    plt.title(f"Rydberg 64-QAM Constellation\nBandwidth: {bw_khz:.1f} kHz (SPS={sps_val}) | EVM: {evm_val:.2f}%", fontsize=12, fontweight='bold')
    plt.xlabel("In-Phase (I)", fontsize=10)
    plt.ylabel("Quadrature (Q)", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='upper right')
    plt.xlim([-2.5, 2.5])
    plt.ylim([-2.5, 2.5])

    filename = f"rydberg_64qam_{int(bw_khz)}khz.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📸 Visual Artifact Saved: {filename}")

# --- 3. Hardware Warm-Up ---
print("⏳ Flushing initial hardware transients to settle AGC...")
for _ in range(5):
    sdr.read_samples(1024 * 64)
print("👍 Hardware settled at 2.0 MSPS.")
print("🎧 Smart Receiver Mode Online. Hunting for 64-QAM sweeps...")
print("-------------------------------------------------------------------------")

try:
    while True:
        samples = sdr.read_samples(1024 * 64)
        samples_normalized = (samples - np.mean(samples)) / np.std(samples)

        best_peak = 0
        active_sps = 0
        sync_index = 0
        mean_noise = 1

        for test_sps in [32, 16, 8, 4]:
            ref = np.repeat(preamble_base, test_sps)
            
            # --- THE FIX: ENERGY NORMALIZATION ---
            # This prevents longer filters (SPS=32) from bullying shorter filters (SPS=4)
            ref_normalized = ref / np.linalg.norm(ref)
            
            corr = signal.correlate(samples_normalized, ref_normalized, mode='valid')
            peak_idx = np.argmax(np.abs(corr))
            peak_val = np.abs(corr[peak_idx])
            
            if peak_val > best_peak:
                best_peak = peak_val
                active_sps = test_sps
                sync_index = peak_idx
                mean_noise = np.mean(np.abs(corr))

        # Adjusted threshold for normalized peaks
        if best_peak > (8.0 * mean_noise) and best_peak > 5.0:
            print(f"🎯 TARGET LOCKED! SPS: {active_sps} | Peak: {best_peak:.1f}")

            ref_len = len(np.repeat(preamble_base, active_sps))
            start_data = sync_index + ref_len
            end_data = start_data + (2000 * active_sps)

            if end_data < len(samples):
                raw_payload = samples[start_data:end_data]

                # --- 4. Symbol Clock Recovery ---
                best_evm = 999.0
                best_symbols = None
                best_phase = 0

                for phase in range(active_sps):
                    test_symbols = raw_payload[phase::active_sps]
                    test_symbols = test_symbols[:2000]
                    test_evm = calculate_evm(test_symbols)

                    if test_evm < best_evm:
                        best_evm = test_evm
                        best_symbols = test_symbols
                        best_phase = phase

                # --- 5. Phase Synchronization Engine ---
                coarse_symbols = best_symbols
                best_coarse_evm = 999.0
                for angle in np.linspace(0, 2 * np.pi, 72): 
                    rotated_symbols = best_symbols * np.exp(1j * angle)
                    rotated_evm = calculate_evm(rotated_symbols)
                    if rotated_evm < best_coarse_evm:
                        best_coarse_evm = rotated_evm
                        coarse_symbols = rotated_symbols

                # PLL Fine Phase Tracking
                final_symbols = decision_directed_pll(coarse_symbols, alpha=0.06, beta=0.002)
                best_evm = calculate_evm(final_symbols)
                
                if best_evm > best_coarse_evm:
                    final_symbols = coarse_symbols
                    best_evm = best_coarse_evm
                    pll_status = "Bypassed"
                else:
                    pll_status = "Locked"

                power = 10 * np.log10(np.mean(np.abs(final_symbols)**2))

                print(f"📊 LIVE METRICS (SPS {active_sps}) -> Power: {power:.1f} dB | PLL: {pll_status} | EVM: {best_evm:.2f}%")
                save_constellation_plot(final_symbols, best_evm, active_sps)

                # --- 6. InfluxDB Ingestion ---
                pt = Point("quantum_link") \
                    .field("evm_percent", best_evm) \
                    .field("power_db", power) \
                    .field("active_sps", active_sps)
                write_api.write(bucket="sdr_data", org=config.INFLUX_ORG, record=pt)

        time.sleep(0.1)

except KeyboardInterrupt:
    print("\nShutting down hardware gracefully...")
    sdr.close()
    influx_client.close()
    print("Done.")
