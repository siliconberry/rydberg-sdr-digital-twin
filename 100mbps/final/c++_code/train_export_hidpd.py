import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# 1. 64-QAM Baseband Generator
def generate_64qam(num_symbols):
    values = np.array([-7, -5, -3, -1, 1, 3, 5, 7])
    I = np.random.choice(values, num_symbols)
    Q = np.random.choice(values, num_symbols)
    return (I + 1j * Q) / np.sqrt(42)

# 2. Simulated 50 MHz Rydberg Channel Physics
def rydberg_channel_50mhz(tx_symbols):
    # Apply severe amplitude saturation (Rabi Clamping) and phase noise
    amplitude = np.abs(tx_symbols)
    phase = np.angle(tx_symbols)
    clamped_amplitude = np.tanh(amplitude * 1.5) 
    noise = np.random.normal(0, 0.015, len(tx_symbols)) + 1j * np.random.normal(0, 0.015, len(tx_symbols))
    return (clamped_amplitude * np.exp(1j * phase)) + noise

# 3. HI-DPD Neural Network Architecture
class HIDPD_Net(nn.Module):
    def __init__(self):
        super(HIDPD_Net, self).__init__()
        self.conv1 = nn.Conv1d(2, 32, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(64, 2, kernel_size=3, padding=1)
        self.activation = nn.Tanh()

    def forward(self, x):
        x = self.activation(self.conv1(x))
        x = self.activation(self.conv2(x))
        x = self.conv3(x)
        return x

if __name__ == "__main__":
    print("[AI] Training 64-QAM HI-DPD Model for 1.2 Gbps...")
    tx_data = generate_64qam(100000)
    rx_distorted = rydberg_channel_50mhz(tx_data)

    X_train = torch.tensor(np.vstack((rx_distorted.real, rx_distorted.imag)), dtype=torch.float32).unsqueeze(0)
    Y_target = torch.tensor(np.vstack((tx_data.real, tx_data.imag)), dtype=torch.float32).unsqueeze(0)

    model = HIDPD_Net()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    criterion = nn.MSELoss()

    for epoch in range(251):
        optimizer.zero_grad()
        loss = criterion(model(X_train), Y_target)
        loss.backward()
        optimizer.step()
        if epoch % 50 == 0:
            print(f"Epoch {epoch} | Loss: {loss.item():.6f}")

    # 4. Export the Bridge to C++
    torch.save(model.state_dict(), "dpd_64qam.pth")
    model.eval()
    torch.onnx.export(model, X_train, "dpd_64qam_1200mbps.onnx",
                      input_names=['rx_distorted'],
                      output_names=['tx_prewarped'],
                      dynamic_axes={'rx_distorted': {2: 'buffer_size'},
                                    'tx_prewarped': {2: 'buffer_size'}})

    print("[AI] ONNX Model Generated Successfully. Ready for C++.")
