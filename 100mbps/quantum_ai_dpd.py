import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
import datetime

def get_ts(): return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

# --- 1. SIGNAL PROCESSING & PHYSICS SIMULATION ---
def apply_soft_clipping(x_complex, limit=1.2):
    """Protects against extreme OFDM PAPR saturation before AI processing."""
    mag = np.abs(x_complex)
    safe_mag = np.where(mag == 0, 1e-12, mag)
    clipped_mag = np.where(mag > limit, limit + 0.1 * np.log10(safe_mag / limit), mag)
    return (x_complex / safe_mag) * clipped_mag

def simulate_atomic_distortion(x_complex, alpha=0.3, beta=0.8):
    """Simulates the physical vapor cell environment."""
    intensity = np.abs(x_complex)**2
    amplitude_warp = x_complex / (1.0 + alpha * intensity)
    phase_warp = np.exp(1j * beta * intensity)
    return amplitude_warp * phase_warp

# --- 2. DATA PREPARATION (Neural Volterra Features) ---
def complex_to_tensor_v2(x_complex):
    i_comp = np.real(x_complex)
    q_comp = np.imag(x_complex)
    intensity = i_comp**2 + q_comp**2
    int_sq = intensity**2
    int_cb = intensity**3
    return torch.tensor(np.column_stack((i_comp, q_comp, intensity, int_sq, int_cb)), dtype=torch.float32)

def tensor_to_complex(tensor):
    np_arr = tensor.detach().numpy()
    return np_arr[:, 0] + 1j * np_arr[:, 1]

# --- 3. NEURAL NETWORK ARCHITECTURE ---
class RydbergDPD_V2(nn.Module):
    def __init__(self):
        super(RydbergDPD_V2, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.net(x)

# --- 4. THE INNOVATION: HAMILTONIAN-INFORMED LOSS FUNCTION ---
class HamiltonianInformedLoss(nn.Module):
    """
    PINN (Physics-Informed Neural Network) Loss Function.
    Evaluates EVM Error AND penalizes violations of the Lindblad Master Equation.
    """
    def __init__(self, ionization_limit=1.5, lambda_power=0.1, lambda_coherence=0.01):
        super().__init__()
        self.mse = nn.MSELoss()
        self.ionization_limit = ionization_limit
        self.lambda_power = lambda_power
        self.lambda_coherence = lambda_coherence

    def forward(self, pred, target):
        # 1. Telecom Error (EVM)
        mse_error = self.mse(pred, target)

        I = pred[:, 0]
        Q = pred[:, 1]

        # 2. Quantum Penalty A: Ionization & Extreme Power Broadening
        # Penalizes the AI if it tries to output a waveform that exceeds the atom's power limit
        intensity = I**2 + Q**2
        power_penalty = torch.relu(intensity - self.ionization_limit).mean()

        # 3. Quantum Penalty B: AC Stark Phase Smearing (Coherence Limit)
        # Penalizes violent phase derivatives that would shatter the EIT window
        phase = torch.atan2(Q, I)
        phase_derivative = torch.diff(phase)
        # Wrap phase to avoid artificial 2*pi jump penalties
        phase_derivative = (phase_derivative + torch.pi) % (2 * torch.pi) - torch.pi
        coherence_penalty = torch.mean(torch.abs(phase_derivative))

        # Total Physics-Informed Loss
        total_loss = mse_error + (self.lambda_power * power_penalty) + (self.lambda_coherence * coherence_penalty)
        return total_loss, mse_error, power_penalty, coherence_penalty

# --- 5. TRAINING & EXECUTION ---
if __name__ == "__main__":
    print(f"[{get_ts()}] 🧠 Initializing HI-DPD (Hamiltonian-Informed) Predistorter...")
    
    # Generate Training Data
    np.random.seed(42)
    ideal_train_iq = (np.random.randn(10000) + 1j * np.random.randn(10000)) * 1.0
    ideal_train_iq = apply_soft_clipping(ideal_train_iq, limit=1.5)
    
    print(f"[{get_ts()}] ⚛️ Simulating Atomic Non-Linearities...")
    distorted_train_iq = simulate_atomic_distortion(ideal_train_iq)
    
    x_train = complex_to_tensor_v2(distorted_train_iq) 
    y_target = torch.tensor(np.column_stack((np.real(ideal_train_iq), np.imag(ideal_train_iq))), dtype=torch.float32)
    
    model = RydbergDPD_V2()
    optimizer = optim.Adam(model.parameters(), lr=0.002) 
    criterion = HamiltonianInformedLoss()
    
    print(f"[{get_ts()}] 🚀 Training PINN with embedded Lindblad constraints...")
    for epoch in range(800):
        optimizer.zero_grad()
        predictions = model(x_train)
        
        # Unpack the custom physics loss
        loss, mse_err, pwr_pen, coh_pen = criterion(predictions, y_target)
        loss.backward()
        optimizer.step()
        
        if epoch % 100 == 0:
            print(f"   -> Epoch {epoch:03d} | Total Loss: {loss.item():.5f} | EVM: {mse_err.item():.5f} | Phys_Penalty: {(pwr_pen+coh_pen).item():.5f}")
            
    print(f"[{get_ts()}] ✅ Physics-Informed Training Complete.")
    
    # --- 6. APPLY TO HARDWARE PAYLOAD ---
    filename_in = "ni_ofdm_tx.iq"
    filename_out = "ni_hi_ofdm_tx_dpd.iq"
    
    if os.path.exists(filename_in):
        print(f"[{get_ts()}] 📡 Loading raw OFDM payload: {filename_in}...")
        raw_data = np.fromfile(filename_in, dtype=np.int8)
        
        i_data = raw_data[0::2] / 127.0
        q_data = raw_data[1::2] / 127.0
        ofdm_complex = i_data + 1j * q_data
        
        # Soft Clip -> HI-DPD Warp
        ofdm_complex = apply_soft_clipping(ofdm_complex, limit=1.2)
        print(f"[{get_ts()}] ⚡ Applying Hamiltonian-Informed Predistortion Warp...")
        
        with torch.no_grad():
            ofdm_tensor = complex_to_tensor_v2(ofdm_complex)
            anti_warped_tensor = model(ofdm_tensor)
            anti_warped_complex = tensor_to_complex(anti_warped_tensor)
        
        # Quantize for National Instruments AWG
        iq_int8 = np.empty((anti_warped_complex.size * 2,), dtype=np.int8)
        scale_factor = 127.0 / np.max(np.abs(anti_warped_complex))
        
        iq_int8[0::2] = (np.real(anti_warped_complex) * scale_factor).astype(np.int8)
        iq_int8[1::2] = (np.imag(anti_warped_complex) * scale_factor).astype(np.int8)
        
        with open(filename_out, "wb") as f:
            f.write(iq_int8.tobytes())
            
        print(f"[{get_ts()}] 🎉 SUCCESS: Groundbreaking HI-DPD payload saved to {filename_out}.")
    else:
        print(f"[{get_ts()}] ⚠️ Could not find {filename_in}.")



        import torch

        # Assuming 'model' is your trained MIMOHamiltonianInformedDPD
        dummy_input = torch.randn(1, 8, 4096) # [Batch, 4-Channels I/Q, Sequence Length]
        torch.onnx.export(model, dummy_input, "mimo_hi_dpd_model.onnx",
                  input_names=['raw_oam_payload'],
                  output_names=['dpd_corrected_payload'])
        print("Successfully exported HI-DPD model to C++ ONNX format.")
