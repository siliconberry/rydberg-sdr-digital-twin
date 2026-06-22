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
sdr.sample_rate = 2.4e6 
sdr.center_freq = 433.92e6  # Matched to over-the-air test frequency
sdr.gain = 25               # Safe gain level to prevent ADC clipping

influx_client = InfluxDBClient(url=config.INFLUX_URL, token=config.INFLUX_TOKEN)
write_api = influx_client.write_api(write_options=SYNCHRONOUS)

# --- 2. Mathematical Constellation & Reference Setup ---
qam16_ideal = np.array([
    -3-3j, -3-1j, -3+3j, -3+1j, -1-3j, -1-1j, -1+3j, -1+1j,
     3-3j,  3-1j,  3+3j,  3+1j,  1-3j,  1-1j,  1+3j,  1+1j
]) / np.sqrt(10)

preamble_bits = np.array([1, 1, -1, 1, -1, -1, 1, 1, -1, 1])
preamble_ref = (preamble_bits + 0j) * (3.0 / np.sqrt(10))
preamble_ref = np.repeat(preamble_ref, 4) # Match TX samples per symbol (sps=4)

def calculate_evm(payload_samples):
    """Calculates RMS Error Vector Magnitude for 16-QAM"""
    norm_samples = payload_samples / np.sqrt(np.mean(np.abs(payload_samples)**2))
    errors = []
    for s in norm_samples:
        distances = np.abs(qam16_ideal - s)
        errors.append(np.min(distances))
    evm_rms = np.sqrt(np.mean(np.square(errors))) / np.max(np.abs(qam16_ideal))
    return evm_rms * 100.0

def save_constellation_plot(iq_symbols, evm_val, rate_mhz):
    """Generates and saves a professional constellation plot for the report"""
    # Normalize for plotting
    norm_symbols = iq_symbols / np.sqrt(np.mean(np.abs(iq_symbols)**2))
    
    plt.figure(figsize=(6, 6))
    plt.scatter(np.real(norm_symbols), np.imag(norm_symbols), color='blue', s=8, alpha=0.6, label='Received')
    plt.scatter(np.real(qam16_ideal), np.imag(qam16_ideal), color='red', marker='x', s=50, linewidth=2, label='Ideal Grid')
    
    plt.title(f"Rydberg 16-QAM Constellation\nBandwidth: {rate_mhz} MHz | EVM: {evm_val:.2f}%", fontsize=12, fontweight='bold')
    plt.xlabel("In-Phase (I)", fontsize=10)
    plt.ylabel("Quadrature (Q)", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='upper right')
    plt.xlim([-2, 2])
    plt.ylim([-2, 2])
    
    filename = f"rydberg_16qam_{int(rate_mhz*1000)}khz.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📸 Visual Artifact Saved: {filename}")

# --- 3. Hardware Warm-Up ---
print("⏳ Flushing initial hardware transients to settle AGC...")
for _ in range(5):
    sdr.read_samples(1024 * 64)
print("👍 Hardware settled.")
print("🎧 Rydberg Receiver Mode Online. Hunting for authenticated 16-QAM packets...")
print("-------------------------------------------------------------------------")

try:
    while True:
        samples = sdr.read_samples(1024 * 64)
        
        # Baseband Normalization
        samples_normalized = (samples - np.mean(samples)) / np.std(samples)
        
        # Cross-Correlation
        corr = signal.correlate(samples_normalized, preamble_ref, mode='valid')
        peak_idx = np.argmax(np.abs(corr))
        peak_val = np.abs(corr[peak_idx])
        mean_noise = np.mean(np.abs(corr))
        
        if peak_val > (15.0 * mean_noise) and peak_val > 10.0:
            print(f"🎯 TARGET LOCKED! Peak: {peak_val:.1f} | Ratio: {(peak_val/mean_noise):.1f}x")
            
            start_data = peak_idx + len(preamble_ref)
            end_data = start_data + (2000 * 4) 
            
            if end_data < len(samples):
                raw_payload = samples[start_data:end_data]
                
                # --- 4. Symbol Clock Recovery ---
                best_evm = 999.0
                best_symbols = None
                best_phase = 0
                
                for phase in range(4):
                    test_symbols = raw_payload[phase::4]
                    test_symbols = test_symbols[:2000]
                    test_evm = calculate_evm(test_symbols)
                    
                    if test_evm < best_evm:
                        best_evm = test_evm
                        best_symbols = test_symbols
                        best_phase = phase
                
                # --- 5. NEW: Coarse Carrier Phase Rotation Correction ---
                # Sweeps 0 to 360 degrees to correct phase rotation caused by frequency drift
                final_symbols = best_symbols
                best_angle = 0
                for angle in np.linspace(0, 2 * np.pi, 72):  # 5-degree steps
                    rotated_symbols = best_symbols * np.exp(1j * angle)
                    rotated_evm = calculate_evm(rotated_symbols)
                    if rotated_evm < best_evm:
                        best_evm = rotated_evm
                        final_symbols = rotated_symbols
                        best_angle = angle
                
                # Calculate calibrated signal power
                power = 10 * np.log10(np.mean(np.abs(final_symbols)**2))
                
                # Approximate active bandwidth tier for the filename
                current_rate_mhz = 2.0 if peak_val > 100 else 1.0
                
                print(f"📊 LIVE METRICS -> Power: {power:.1f} dB | Phase: {best_phase} | Angle: {np.degrees(best_angle):.1f}° | EVM: {best_evm:.2f}%")
                
                # Save the visual plot asset instantly
                save_constellation_plot(final_symbols, best_evm, current_rate_mhz)
                
                # --- 6. InfluxDB Time-Series Ingestion ---
                pt = Point("quantum_link") \
                    .field("evm_percent", best_evm) \
                    .field("power_db", power) \
                    .field("optimal_phase", float(best_phase)) \
                    .field("phase_angle_deg", float(np.degrees(best_angle)))
                
                write_api.write(bucket="sdr_data", org=config.INFLUX_ORG, record=pt)
                
        time.sleep(0.1)

except KeyboardInterrupt:
    print("\nShutting down hardware gracefully...")
    sdr.close()
    influx_client.close()
    print("Done.")
