import torch
import torch.nn as nn
import numpy as np
from rtlsdr import RtlSdr
from scipy import signal
import datetime
import sys

def get_ts(): return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

# --- TUNING PARAMETER ---
# If you don't see the Correlation jump when TX is on, 
# try changing this to 5000, 10000, -5000, etc.
FREQ_OFFSET = 0 

class QuantumDemodulatorCNN(nn.Module):
    # ... (same architecture) ...
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv1d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 10, 64)
        self.fc2 = nn.Linear(64, 4)
    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

model = QuantumDemodulatorCNN()
model.load_state_dict(torch.load("quantum_demodulator_v2.pth"))
model.eval()

sdr = RtlSdr()
sdr.sample_rate = 2.0e6
sdr.center_freq = 433.92e6 + FREQ_OFFSET # Apply offset here
sos = signal.butter(8, 300e3, 'low', fs=2.0e6, output='sos')
preamble = np.array([1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1])

print(f"[{get_ts()}] 🚀 AI Receiver Online.")

try:
    while True:
        samples = sdr.read_samples(1024 * 256)
        samples -= np.mean(samples)
        t = np.arange(len(samples)) / 2.0e6
        
        # Isolate signal
        mixed = samples * np.exp(1j * 2 * np.pi * 400e3 * t)
        clean = signal.sosfiltfilt(sos, mixed)
        fm = np.angle(clean[1:] * np.conjugate(clean[:-1]))
        fm = (fm - np.mean(fm)) / (np.std(fm) + 1e-6) * 1.5 
        
        corr = signal.correlate(fm, preamble, mode='valid')
        max_corr = np.max(np.abs(corr))
        
        # Diagnostic print with Date/Time
        sys.stdout.write(f"\r[{get_ts()}] 📡 Searching... Current Correlation Peak: {max_corr:.1f}")
        sys.stdout.flush()
        
        if max_corr > 30.0:
            print(f"\n[{get_ts()}] ⚡ SIGNAL DETECTED! Peak: {max_corr:.1f}")
            # ... (Proceed to AI inference) ...
except KeyboardInterrupt:
    sdr.close()
