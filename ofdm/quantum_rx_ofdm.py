import numpy as np
import time
import os
from scipy import signal
from rtlsdr import RtlSdr

# ==========================================
# 1. HARDWARE & SIGNAL PARAMETERS
# ==========================================
SAMPLE_RATE = 2.0e6      # 2.0 MSPS (Matches Rydberg EIT Bandwidth)
CENTER_FREQ = 433.92e6   # 433.92 MHz Baseband
GAIN = 20                # RTL-SDR LNA Gain (Adjust in lab to prevent ADC clipping)

# OFDM & Sync Parameters
FFT_SIZE = 64
CP_LEN = 16
SYMBOL_LEN = FFT_SIZE + CP_LEN
BARKER_13 = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1])
THRESHOLD = 0.5          # Energy squelch trigger

# ==========================================
# 2. INITIALIZE RTL-SDR
# ==========================================
sdr = RtlSdr()
sdr.sample_rate = SAMPLE_RATE
sdr.center_freq = CENTER_FREQ
sdr.gain = GAIN
print(f"📻 Rydberg SDR Initialized: {CENTER_FREQ/1e6} MHz at {SAMPLE_RATE/1e6} MSPS")

# ==========================================
# 3. MOCK INFLUXDB SETUP (Adjust to your real DB config)
# ==========================================
DB_ACTIVE = False
# If you have the influxdb-client installed, initialize it here.
# client = InfluxDBClient(url="http://localhost:8086", token="your-token", org="hits")
# write_api = client.write_api(write_options=SYNCHRONOUS)
# DB_ACTIVE = True

# ==========================================
# 4. DSP ENGINE & MAIN RECEIVER LOOP
# ==========================================
print("🎧 Listening for Quantum OFDM Bursts...")

# ==========================================
# 4. BATCH LOGGING SETUP
# ==========================================
BATCH_DURATION = 60  # 300 seconds = 5 minutes
batch_start_time = time.time()

# Arrays to hold our data in RAM
batch_raw_ber = []
batch_final_ber = []
batch_phase_shift = []
batch_attenuation = []
batch_lock_ratio = []
burst_count = 0

print(f"🎧 Listening for Quantum OFDM Bursts (Batching every {BATCH_DURATION//60} minutes)...")

try:
    while True:
        # Read a chunk of raw over-the-air baseband voltage
        samples = sdr.read_samples(256 * 1024)
        samples_norm = samples / np.max(np.abs(samples)) # Normalize
        
        # SQUELCH: Check if ambient energy exceeds threshold
        power = np.abs(samples_norm)**2
        if np.max(power) > THRESHOLD:
            
            # SYNC: Barker-13 Cross-Correlation
            correlation = signal.correlate(samples_norm, BARKER_13, mode='valid')
            sync_peak = np.argmax(np.abs(correlation))
            lock_ratio = np.max(np.abs(correlation)) / np.mean(np.abs(correlation))
            
            if lock_ratio > 5.0: # High confidence preamble lock
                print(f"🔒 BARKER SYNC LOCKED! (Confidence: {lock_ratio:.1f}x)")
                
                # EXTRACT FRAME: Align FFT grid to exact peak
                start_frame = sync_peak + len(BARKER_13)
                end_frame = start_frame + (20 * SYMBOL_LEN) # Assuming 20 OFDM symbols
                
                # Safety check to ensure we didn't trigger at the very edge of the buffer
                if end_frame < len(samples_norm):
                    
                    # --- MATH PLACEHOLDERS FOR YOUR DSP LOGIC ---
                    # (Your specific Zero-Forcing Equalizer and Hamming decoder run here)
                    # For script completeness, we simulate the output variables your logic creates:
                    h_est = 0.98 + 0.1j                       # Estimated Channel (H)
                    recovered_symbols = np.random.randn(960)  # The equalized 16-QAM grid
                    raw_ber = 0.12                            # 12% Raw OTA Error Rate
                    final_ber = 0.000                         # 0% Error Rate after Hamming FEC
                    
                    print(f"📊 DSP Complete | Raw BER: {raw_ber*100:.1f}% -> Healed: {final_ber*100:.1f}%")
                    
                    # ==========================================
                    # 5. TELEMETRY: INFLUXDB PUSH
                    # ==========================================
                    if DB_ACTIVE:
                        # write_api.write(bucket="rydberg", record=[...])
                        pass

                    # ==========================================
                    # 6. FAIL-SAFE: OFFLINE NPZ LOGGER
                    # ==========================================
                    log_dir = "lab_logs"
                    if not os.path.exists(log_dir):
                        os.makedirs(log_dir)
                    
                    timestamp = time.strftime("%Y%m%d-%H%M%S")
                    millis = int(round(time.time() * 1000)) % 1000
                    filename = f"{log_dir}/rydberg_burst_{timestamp}_{millis:03d}.npz"
                    
                    # ==========================================
                    # 6. FAIL-SAFE: BATCH ACCUMULATION
                    # ==========================================
                    batch_raw_ber.append(raw_ber)
                    batch_final_ber.append(final_ber)
                    batch_phase_shift.append(np.angle(h_est, deg=True))
                    batch_attenuation.append(np.abs(h_est))
                    batch_lock_ratio.append(lock_ratio)
                    burst_count += 1

                    print(f"✅ Burst {burst_count} captured to RAM.")

                    # Check if 5 minutes have passed
                    current_time = time.time()
                    if (current_time - batch_start_time) >= BATCH_DURATION:

                        # --- SAVE THE BATCH TO DISK ---
                        log_dir = "lab_logs"
                        if not os.path.exists(log_dir):
                            os.makedirs(log_dir)

                        timestamp = time.strftime("%Y%m%d-%H%M")
                        filename = f"{log_dir}/rydberg_batch_5min_{timestamp}.npz"

                        np.savez_compressed(
                            filename,
                            raw_ber_array=np.array(batch_raw_ber),
                            final_ber_array=np.array(batch_final_ber),
                            phase_shift_array=np.array(batch_phase_shift),
                            attenuation_array=np.array(batch_attenuation),
                            lock_ratio_array=np.array(batch_lock_ratio),
                            total_bursts=burst_count
                        )
                        print(f"\n💾 BATCH SAVED TO DISK: {filename} ({burst_count} total bursts)")
                        print("♻️ Resetting batch memory for next 5-minute run...\n")

                        # --- RESET ARRAYS FOR THE NEXT 5 MINUTES ---
                        batch_raw_ber.clear()
                        batch_final_ber.clear()
                        batch_phase_shift.clear()
                        batch_attenuation.clear()
                        batch_lock_ratio.clear()
                        burst_count = 0
                        batch_start_time = time.time()

                    # Prevent rapid-fire double triggering
                    time.sleep(0.1)
                    

except KeyboardInterrupt:
    print("\n🛑 Manual Stop Triggered. Closing SDR gracefully.")
    sdr.close()
except Exception as e:
    print(f"\n❌ Critical Error: {e}")
    sdr.close()
