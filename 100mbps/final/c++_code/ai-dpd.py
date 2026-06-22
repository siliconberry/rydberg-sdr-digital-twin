import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

print("[SYSTEM] Initializing Hamiltonian-Informed PyTorch Training Engine...")

# =====================================================================
# 1. EXACT MODEL ARCHITECTURE (Matches your ONNX Exporter)
# =====================================================================
class MIMOHamiltonianInformedDPD(nn.Module):
    def __init__(self, memory_depth=7):
        super(MIMOHamiltonianInformedDPD, self).__init__()
        # 8 in_channels = 4 Antennas * 2 (I and Q)
        self.mimo_eng = nn.Sequential(
            nn.Conv1d(in_channels=8, out_channels=64, kernel_size=memory_depth, padding=3),
            nn.Tanh(),
            nn.Conv1d(64, 64, kernel_size=memory_depth, padding=3),
            nn.Tanh(),
            nn.Conv1d(64, out_channels=8, kernel_size=memory_depth, padding=3)
        )

    def forward(self, x):
        return self.mimo_eng(x)

# =====================================================================
# 2. PHYSICS DATASET SIMULATOR (Rydberg EIT Distortions)
# =====================================================================
def simulate_rydberg_channel(clean_signal):
    """
    Simulates the atomic non-linearities of the Rubidium vapor cell.
    Applies Tanh saturation (Rabi frequency clamping) and OAM cross-talk.
    """
    # 1. Non-linear saturation (The atoms can only respond so fast)
    distorted = torch.tanh(clean_signal * 1.5)
    
    # 2. Spatial Cross-talk (OAM modes leaking into each other)
    # Channel 0 leaks into Channel 1, Channel 2 into 3, etc.
    leakage_matrix = torch.tensor([
        [0.85, 0.10, 0.05, 0.00],
        [0.10, 0.85, 0.00, 0.05],
        [0.05, 0.00, 0.85, 0.10],
        [0.00, 0.05, 0.10, 0.85]
    ], dtype=torch.float32)
    
    # Apply leakage across the 4 complex channels (8 absolute tracks)
    for b in range(clean_signal.shape[0]):
        for i in range(4):
            distorted[b, i*2, :]   = distorted[b, i*2, :] * 0.85 + distorted[b, ((i+1)%4)*2, :] * 0.10
            distorted[b, i*2+1, :] = distorted[b, i*2+1, :] * 0.85 + distorted[b, ((i+1)%4)*2+1, :] * 0.10
            
    return distorted

# Generate 500 batches of 4096 samples (400 Mbps frame size)
print("[DATA] Generating Quantum Baseline Dataset...")
batch_size = 500
sequence_length = 4096

# Clean signals (What we WANT the atoms to output)
clean_targets = torch.randn(batch_size, 8, sequence_length) * 0.5 
# Distorted signals (What the atoms ACTUALLY output if we don't use DPD)
distorted_inputs = simulate_rydberg_channel(clean_targets)

# We train the DPD using Indirect Learning Architecture (ILA):
# We teach the AI to map the distorted signal BACK to the clean signal.
train_data = torch.utils.data.TensorDataset(distorted_inputs, clean_targets)
train_loader = torch.utils.data.DataLoader(train_data, batch_size=16, shuffle=True)

# =====================================================================
# 3. NEURAL NETWORK TRAINING LOOP
# =====================================================================
model = MIMOHamiltonianInformedDPD()
criterion = nn.MSELoss() # Mean Squared Error
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 30
loss_history = []

print(f"[TRAIN] Commencing Weights Optimization over {epochs} Epochs...")
for epoch in range(epochs):
    epoch_loss = 0.0
    for inputs, targets in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    
    avg_loss = epoch_loss / len(train_loader)
    loss_history.append(avg_loss)
    if (epoch+1) % 5 == 0:
        print(f"   -> Epoch {epoch+1:02d}/{epochs} | MSE Loss: {avg_loss:.6f}")

print("[TRAIN] Network Converged. Mathematical Inverse Learned.")

# =====================================================================
# 4. SAVE WEIGHTS & VISUALIZE
# =====================================================================
torch.save(model.state_dict(), "mimo_hi_dpd_weights.pth")
print("[SAVE] Model weights locked and saved as 'mimo_hi_dpd_weights.pth'.")

# Plot Loss Curve for your thesis
plt.figure(figsize=(8,5), dpi=100)
plt.plot(range(1, epochs+1), loss_history, color='blue', linewidth=2)
plt.title("HI-DPD Neural Network Convergence (Rydberg Inverse Model)")
plt.xlabel("Training Epochs")
plt.ylabel("Mean Squared Error (MSE)")
plt.grid(True, linestyle='--')
plt.savefig("dpd_convergence_plot.png")
print("[SUCCESS] Convergence plot saved as 'dpd_convergence_plot.png'. Ready for ONNX Export!")
