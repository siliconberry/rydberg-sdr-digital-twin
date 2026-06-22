import numpy as np
import time
import os
from rtlsdr import RtlSdr
from scipy import signal

# --- 1. Database Configuration (Error-Safe) ---
try:
    from influxdb_client import InfluxDBClient, Point
    from influxdb_client.client.write_api import SYNCHRONOUS
    import config
    influx_client = InfluxDBClient(url=config.INFLUX_URL, token=config.INFLUX_TOKEN)
    write_api = influx_client.write_api(write_options=SYNCHRONOUS)
    DB_ACTIVE = True
except ImportError:
    print("⚠️  InfluxDB config missing or unreachable. Running in Console-Only mode.")
    DB_ACTIVE = False

# --- 2. System Configuration ---
NUM_SUBCARRIERS = 64
CYCLIC_PREFIX_LEN = 16
SYMBOL_TOTAL_LEN = NUM_SUBCARRIERS + CYCLIC_PREFIX_LEN
NUM_DATA_SYMBOLS = 20

sdr = RtlSdr()
sdr.sample_rate = 2.0e6  # PERFECT HARDWARE SYNC
sdr.center_freq = 433.92e6
sdr.gain = 25

qam16_alphabet = np.array([
    -3-3j, -3-1j, -3+3j, -3+1j,
    -1-3j, -1-1j, -1+3j, -1+1j,
     3-3j,  3-1j,  3+3j,  3+1j,
     1-3j,  1-1j,  1+3j,  1+1j
]) / np.sqrt(10)

barker13 = np.array([1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1]) + 0j
sync_preamble = np.repeat(barker13, 8) * (3.0 / np.sqrt(10))

# --- 3. FEC Decoders and Reference Generation ---
def generate_fec_decode_table():
    G = np.array([[1,1,0,1], [1,0,1,1], [1,0,0,0], [0,1,1,1], [0,1,0,0], [0,0,1,0], [0,0,0,1]])
    valid_cw = []
    for i in range(16):
        data = np.array([int(x) for x in format(i, '04b')])
        cw = (G @ data) % 2
        valid_cw.append((i, int("".join(str(x) for x in cw), 2)))
        
    decode_map = {}
    for i in range(128):
        min_dist = 8
        best_val = 0
        for data_val, cw_int in valid_cw:
            dist = bin(i ^ cw_int).count('1')
            if dist < min_dist:
                min_dist = dist
                best_val = data_val
        decode_map[i] = [int(x) for x in format(best_val, '04b')]
    return decode_map

FEC_DECODE_MAP = generate_fec_decode_table()

# Replicate the exact Tx payload for mathematically perfect comparison
np.random.seed(42)
total_payload_bits = 548 * 4
reference_payload = np.random.randint(0, 2, total_payload_bits)

# We need the 3840-bit raw structure to calculate Raw BER
def generate_fec_encode_table():
    G = np.array([[1,1,0,1], [1,0,1,1], [1,0,0,0], [0,1,1,1], [0,1,0,0], [0,0,1,0], [0,0,0,1]])
    encode_map = {}
    for i in range(16):
        data = np.array([int(x) for x in format(i, '04b')])
        cw = (G @ data) % 2
        encode_map[i] = [int(x) for x in cw]
    return encode_map

ENC_MAP = generate_fec_encode_table()
raw_ref = []
for chunk in reference_payload.reshape(-1, 4):
    val = chunk[0]*8 + chunk[1]*4 + chunk[2]*2 + chunk[3]
    raw_ref.extend(ENC_MAP[val])
raw_ref.extend([0] * (3840 - len(raw_ref)))
raw_reference_bits = np.array(raw_ref)

def demap_qam16(received_iq):
    bits = []
    for sym in received_iq:
        distances = np.abs(qam16_alphabet - sym)
        closest_idx = np.argmin(distances)
        bits.extend([int(b) for b in format(closest_idx, '04b')])
    return np.array(bits)

print("⏳ Settle receiver AGC filters...")
for _ in range(5): sdr.read_samples(1024 * 128)
print("🎧 OFDM Quantum Receiver Engine Listening...")
print("-----------------------------------------------------------------")

try:
    while True:
        samples = sdr.read_samples(1024 * 128)
        
        # Absolute Power Gate
        max_power = np.max(np.abs(samples)**2)
        if max_power < 0.005: continue
            
        # Relative Energy Squelch
        samples_norm = (samples - np.mean(samples)) / np.std(samples)
        energy = np.abs(samples_norm)**2
        smoothed_energy = np.convolve(energy, np.ones(16)/16, mode='same')
        
        indices_above_threshold = np.where(smoothed_energy > 4.0)[0]
        
        if len(indices_above_threshold) > 0:
            search_start = max(0, indices_above_threshold[0] - 800)
            search_end = min(len(samples_norm), indices_above_threshold[0] + 800)
            search_window = samples_norm[search_start:search_end]
            
            # Precision Alignment
            corr = signal.correlate(search_window, sync_preamble, mode='valid')
            peak_idx = np.argmax(np.abs(corr))
            peak_val = np.abs(corr[peak_idx])
            mean_noise = np.mean(np.abs(corr))
            
            if peak_val > (6.0 * mean_noise):
                start_frame = search_start + peak_idx + len(sync_preamble)
                end_frame = start_frame + (SYMBOL_TOTAL_LEN * NUM_DATA_SYMBOLS)
                
                if end_frame < len(samples_norm):
                    payload_samples = samples_norm[start_frame:end_frame]
                    
                    recovered_symbols = []
                    for i in range(NUM_DATA_SYMBOLS):
                        symbol_block = payload_samples[i*SYMBOL_TOTAL_LEN : (i+1)*SYMBOL_TOTAL_LEN]
                        core_signal = symbol_block[CYCLIC_PREFIX_LEN:]
                        freq_domain = np.fft.fftshift(np.fft.fft(core_signal))
                        
                        # Zero-Forcing Equalizer
                        h_est = (freq_domain[7] + freq_domain[57]) / 2.0
                        if np.abs(h_est) < 0.001: h_est = 1.0 + 0j
                        equalized_frame = freq_domain / h_est
                        
                        data_indices = np.concatenate([np.arange(8, 32), np.arange(33, 57)])
                        recovered_symbols.extend(equalized_frame[data_indices])
                    
                    recovered_symbols = np.array(recovered_symbols)
                    recovered_symbols /= np.sqrt(np.mean(np.abs(recovered_symbols)**2))
                    
                    # Demap to 3840 bits
                    raw_received_bits = demap_qam16(recovered_symbols)
                    
                    # 1. Raw Over-The-Air BER
                    raw_errors = np.sum(raw_received_bits != raw_reference_bits)
                    raw_ber = raw_errors / len(raw_reference_bits)
                    
                    # 2. Hamming(7,4) Decoder Healing
                    healed_bits = []
                    for idx in range(0, 548 * 7, 7):
                        chunk = raw_received_bits[idx:idx+7]
                        chunk_int = int("".join(str(x) for x in chunk), 2)
                        healed_bits.extend(FEC_DECODE_MAP[chunk_int])
                    healed_bits = np.array(healed_bits)
                    
                    # 3. Final Corrected BER
                    final_errors = np.sum(healed_bits != reference_payload)
                    final_ber = final_errors / len(reference_payload)
                    
                    lock_ratio = peak_val / mean_noise
                    print(f"🎯 LOCK: {lock_ratio:.1f}x | 📡 RAW BER: {raw_ber*100:05.2f}% | 🛡️ HEALED BER: {final_ber*100:06.4f}%")
                    
                    if DB_ACTIVE:
                        pt = Point("quantum_ofdm") \
                            .field("raw_ber", float(raw_ber * 100)) \
                            .field("corrected_ber", float(final_ber * 100)) \
                            .field("lock_ratio", float(lock_ratio)) \
                            .field("max_power", float(max_power))
                        write_api.write(bucket="sdr_data", org=config.INFLUX_ORG, record=pt)
                    

					# ==========================================
				    # --- OFFLINE FAIL-SAFE LOGGER (NPZ) ---
					# ==========================================

					# 1. Create the log directory automatically if it doesn't exist
					log_dir = "lab_logs"
					if not os.path.exists(log_dir):
					    os.makedirs(log_dir)

					# 2. Generate a unique timestamp for the file name (down to the millisecond)
					timestamp = time.strftime("%Y%m%d-%H%M%S")
					millis = int(round(time.time() * 1000)) % 1000
					filename = f"{log_dir}/rydberg_burst_{timestamp}_{millis:03d}.npz"

					# 3. Serialize and compress the physical and digital data
					# NOTE: Ensure the variable names below (samples_norm, start_frame, recovered_symbols, etc.) 
					# match the exact variable names used earlier in your script!
					np.savez_compressed(
					    filename,
					    raw_samples=samples_norm[start_frame:end_frame], # The physical IQ waveforms
					    equalized_symbols=recovered_symbols,             # The 16-QAM constellation after untwisting
					    h_estimate=h_est,                                # The calculated atomic channel dispersion (H)
					    raw_ber=raw_ber,                                 # Raw Over-the-Air Error Rate
					    final_ber=final_ber,                             # Error Rate after Hamming(7,4) FEC healing
					    lock_ratio=lock_ratio                            # Barker-13 sync confidence metric
					)

					print(f"💾 Captured to disk: {filename}")

					# ==========================================

                    time.sleep(0.1)



except KeyboardInterrupt:
    print("\nShutting down receiver hardware cleanly...")
    sdr.close()
