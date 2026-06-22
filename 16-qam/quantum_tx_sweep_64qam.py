import numpy as np
import subprocess
import time
import os

# --- 1. QAM-64 Constellation Setup ---
# 64-QAM uses levels -7, -5, -3, -1, 1, 3, 5, 7
levels = np.array([-7, -5, -3, -1, 1, 3, 5, 7])
qam64_alphabet = np.array([complex(r, i) for r in levels for i in levels])

# Normalize to unit average power. For 64-QAM, average power is 42.
qam64_alphabet = qam64_alphabet / np.sqrt(42.0)

# Preamble (BPSK)
preamble_bits = np.array([1, 1, -1, 1, -1, -1, 1, 1, -1, 1])
preamble_iq = (preamble_bits + 0j) * (3.0 / np.sqrt(42.0))

def generate_swept_file(filename, num_symbols, sps):
    """Generates an IQ file with a specific Samples Per Symbol (SPS) factor"""
    data_indices = np.random.randint(0, 64, num_symbols) # Pick from 64 points
    payload_iq = qam64_alphabet[data_indices]
    packet = np.concatenate((preamble_iq, payload_iq))

    # Dynamic pulse shaping based on the active sweep gear
    baseband = np.repeat(packet, sps)

    # CRITICAL: 64-QAM has higher peaks. Scaled to 80 instead of 127 to prevent int8 overflow
    hackrf_iq = np.empty((baseband.size * 2,), dtype=np.int8)
    hackrf_iq[0::2] = (np.real(baseband) * 80).astype(np.int8)
    hackrf_iq[1::2] = (np.imag(baseband) * 80).astype(np.int8)

    with open(filename, 'wb') as f:
        f.write(hackrf_iq.tobytes())

if __name__ == "__main__":
    FREQ = "433920000"
    TX_VGA = "14"
    HARDWARE_RATE = "2000000"  # FIXED AT 2.0 MHz

    sweep_sps_tiers = [32, 16, 8, 4]

    print("🚀 Starting Smart Software-Defined Bandwidth Sweep (64-QAM)...")

    for sps in sweep_sps_tiers:
        calculated_bandwidth_khz = (2000 / sps)
        print(f"\n📡 Generating payload with SPS={sps} (~{calculated_bandwidth_khz:.1f} kHz Modulation Bandwidth)...")

        filename = f"sweep_sps_{sps}.iq"
        generate_swept_file(filename, num_symbols=2000, sps=sps)

        cmd = [
            "hackrf_transfer", "-t", filename,
            "-f", FREQ, "-s", HARDWARE_RATE, "-x", TX_VGA, "-R"
        ]

        print("🔴 HackRF Red TX LED should engage now...")
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(10)
        proc.kill()

        os.remove(filename)
        print("⏸️ Pausing for atomic relaxation...")
        time.sleep(2)

    print("✅ 64-QAM Sweep Complete.")
