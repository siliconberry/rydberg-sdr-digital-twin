import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.signal import butter, lfilter
import os
import datetime

def get_ts(): return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

# --- 1. THE PHYSICS: EIT LOW-PASS BOTTLENECK ---
def atomic_eit_filter(x_complex):
    """
    FLOW EXPLANATION:
    1. Define a 3rd-order Butterworth low-pass filter to mathematically simulate the narrow EIT atomic transparency window.
    2. Apply this filter independently to the Real (In-Phase) and Imaginary (Quadrature) components of the incident RF wave.
    3. Recombine the filtered signals into a complex array.
    4. Calculate the instantaneous power (intensity) of the filtered wave.
    5. Apply a non-linear algebraic warp to simulate the AC Stark Shift and optical saturation of the Rydberg state.
    6. Return the severely distorted and band-limited waveform.
    """
    b, a = butter(3, 0.1, btype='low')
    
    i_filtered = lfilter(b, a, np.real(x_complex))
    q_filtered = lfilter(b, a, np.imag(x_complex))
    filtered_complex = i_filtered + 1j * q_filtered
    
    intensity = np.abs(filtered_complex)**2
    warped = filtered_complex / (1.0 + 0.3 * intensity)
    
    return warped

# --- 2. THE AI: TEMPORAL CONVOLUTIONAL NETWORK ---
class WidebandHIDPD(nn.Module):
    """
    FLOW EXPLANATION (Architecture):
    1. Defines a 1D Convolutional Neural Network (CNN).
    2. Unlike basic feed-forward layers, Conv1d utilizes sliding kernels (size=15). This allows the network to process the current time-sample alongside its immediate past and future neighbors.
    3. This temporal awareness is strictly required to mathematically invert the memory-effects (Inter-Symbol Interference) caused by the atomic EIT decay lag.
    4. LeakyReLU activation handles high-amplitude peaks without hard-clipping saturation.
    """
    def __init__(self):
        super(WidebandHIDPD, self).__init__()
        self.conv_net = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=15, padding=7),
            nn.LeakyReLU(0.1),
            nn.Conv1d(64, 64, kernel_size=15, padding=7),
            nn.LeakyReLU(0.1),
            nn.Conv1d(64, 2, kernel_size=15, padding=7)
        )

    def forward(self, x):
        return self.conv_net(x)

def prep_tensor(complex_arr):
    """
    FLOW EXPLANATION:
    1. Split the 1D complex array into a 2D matrix (Row 0: Real, Row 1: Imaginary).
    2. Convert to a 32-bit PyTorch FloatTensor.
    3. Inject a batch dimension at index 0 (required by PyTorch Conv1d layers).
    """
    tensor = torch.tensor(np.array([np.real(complex_arr), np.imag(complex_arr)]), dtype=torch.float32)
    return tensor.unsqueeze(0)

# --- 3. HAMILTONIAN-INFORMED LOSS ---
def hamiltonian_loss(pred, target, lambda_power=0.1):
    """
    FLOW EXPLANATION:
    1. Calculate standard Mean Squared Error (MSE) to measure standard telecom deviation from the ideal waveform.
    2. Calculate the instantaneous power/intensity of the AI's predicted pre-distortion waveform.
    3. Define a physical ionization/saturation threshold (e.g., 1.5). Apply a ReLU function to isolate only the peaks that exceed this safe atomic threshold.
    4. Compute the mean of these violations to create a 'Quantum Penalty'.
    5. Sum the MSE and the weighted Quantum Penalty to force the network to optimize for both data accuracy and physical atomic stability.
    """
    mse = nn.MSELoss()(pred, target)
    intensity = pred[:, 0, :]**2 + pred[:, 1, :]**2
    power_penalty = torch.relu(intensity - 1.5).mean()
    
    return mse + (lambda_power * power_penalty), mse

# --- 4. EXECUTION & TRAINING ---
if __name__ == "__main__":
    """
    FLOW EXPLANATION:
    1. Generate a synthetic ideal training block of complex Gaussian noise.
    2. Pass the ideal block through the `atomic_eit_filter` to generate the distorted baseline.
    3. Initialize the 1D-CNN and the Adam optimizer.
    4. Execute the training loop (400 epochs): feed distorted data in, evaluate against ideal targets using the Hamiltonian Loss, and backpropagate gradients.
    5. Load the previously generated raw SDR payload ('sdr_wideband_tx.iq').
    6. Pass the raw payload through the fully trained AI to generate the anti-warped, pre-distorted waveform.
    7. Quantize and save the AI-corrected waveform back to Int8 binary for hardware transmission.
    """
    print(f"[{get_ts()}] 🧠 Initializing Wideband HI-DPD Adapter...")
    
    np.random.seed(42)
    ideal_train = (np.random.randn(20000) + 1j * np.random.randn(20000)) * 0.5
    distorted_train = atomic_eit_filter(ideal_train)
    
    x_train = prep_tensor(distorted_train)
    y_target = prep_tensor(ideal_train)
    
    model = WidebandHIDPD()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    
    print(f"[{get_ts()}] 🚀 Training Temporal AI to invert the EIT Bottleneck...")
    for epoch in range(400):
        optimizer.zero_grad()
        predictions = model(x_train)
        loss, mse = hamiltonian_loss(predictions, y_target)
        loss.backward()
        optimizer.step()
        
        if epoch % 50 == 0:
            print(f"   -> Epoch {epoch:03d} | Total Loss: {loss.item():.5f} | EVM (MSE): {mse.item():.5f}")
            
    print(f"[{get_ts()}] ✅ HI-DPD Training Complete.")
    
    filename_in = "sdr_wideband_tx.iq"
    filename_out = "sdr_wideband_tx_dpd.iq"
    
    if os.path.exists(filename_in):
        raw_data = np.fromfile(filename_in, dtype=np.int8)
        ofdm_complex = (raw_data[0::2] / 127.0) + 1j * (raw_data[1::2] / 127.0)
        
        print(f"[{get_ts()}] ⚡ Applying Time-Domain Predistortion Warp...")
        with torch.no_grad():
            ofdm_tensor = prep_tensor(ofdm_complex)
            anti_warped_tensor = model(ofdm_tensor)
            anti_warped_np = anti_warped_tensor.squeeze(0).numpy()
            anti_warped_complex = anti_warped_np[0] + 1j * anti_warped_np[1]
        
        iq_int8 = np.empty((anti_warped_complex.size * 2,), dtype=np.int8)
        scale = 127.0 / np.max(np.abs(anti_warped_complex))
        iq_int8[0::2] = (np.real(anti_warped_complex) * scale).astype(np.int8)
        iq_int8[1::2] = (np.imag(anti_warped_complex) * scale).astype(np.int8)
        
        with open(filename_out, "wb") as f: f.write(iq_int8.tobytes())
        print(f"[{get_ts()}] 🎉 SUCCESS: HI-DPD payload saved to {filename_out}.")
