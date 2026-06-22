import numpy as np
import subprocess
import datetime
import time

def get_ts(): return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

# Configuration
SPS = 2
NUM_SYMBOLS = 40000 
# ... (same generation logic as before) ...
# (Generating symbols...)
symbols = np.tile([-3, -1, 1, 3], NUM_SYMBOLS // 4)
filtered = np.repeat(symbols, SPS)
phase = np.cumsum(filtered) * (0.25 * np.pi / SPS)
iq = np.exp(1j * phase)

# Save
iq_int8 = np.empty((iq.size * 2,), dtype=np.int8)
iq_int8[0::2] = (np.real(iq) * 50).astype(np.int8)
iq_int8[1::2] = (np.imag(iq) * 50).astype(np.int8)
with open("tx_data.iq", "wb") as f: f.write(iq_int8.tobytes())

print(f"[{get_ts()}] 🔴 TX Engaged: Broadcasting loop...")
while True:
    # Increased gain to -x 40 to ensure the signal is loud
    subprocess.run(["hackrf_transfer", "-t", "tx_data.iq", "-f", "433920000", "-s", "2000000", "-x", "40", "-a", "0", "-R"])
