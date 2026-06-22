import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from scipy import signal

# --- 1. Synthetic SDR Environment ---
def generate_4cpm_simulated_data(num_symbols, sps=2, bt=0.3, noise_level=0.05):
    """Simulates the HackRF transmission, including Gaussian smearing and RTL-SDR noise"""
    # Generate random 4-ary symbols: 0, 1, 2, 3 mapped to -3, -1, 1, 3
    raw_classes = np.random.randint(0, 4, num_symbols)
    symbols = (raw_classes * 2) - 3 
    
    upsampled = np.zeros(num_symbols * sps)
    upsampled[::sps] = symbols
    
    t = np.arange(-4 * sps, 4 * sps + 1) / sps
    alpha = np.sqrt(np.log(2) / 2) / bt
    h = (np.sqrt(np.pi) / alpha) * np.exp(-(np.pi * t / alpha)**2)
    h /= np.sum(h)
    
    # This convolution causes the catastrophic ISI we want the AI to learn to fix
    filtered = signal.convolve(upsampled, h, mode='same')
    
    h_mod = 0.25 
    phase = np.cumsum(filtered) * (h_mod * np.pi / sps)
    
    # Convert to complex IQ and add simulated RTL-SDR thermal noise
    iq = np.exp(1j * phase)
    noise = (np.random.randn(len(iq)) + 1j * np.random.randn(len(iq))) * noise_level
    iq_noisy = iq + noise
    
    return iq_noisy, raw_classes

# --- 2. Data Preparation (The Sliding Window) ---
# We feed the CNN the FM-demodulated domain so it is immune to carrier drift.
SPS = 2
WINDOW_SIZE = 10 # Looks at 5 symbols at a time to predict the center symbol

print("🧬 Generating 100,000 synthetic SDR training samples...")
iq_data, labels = generate_4cpm_simulated_data(100000, sps=SPS)

# FM Demodulate the synthetic data
fm_payload = np.angle(iq_data[1:] * np.conjugate(iq_data[:-1]))
fm_payload -= np.median(fm_payload)

X = []
Y = []

# Slide a window across the data. 
# We want to predict the symbol at the exact center of the window.
for i in range(0, len(fm_payload) - WINDOW_SIZE, SPS):
    window = fm_payload[i : i + WINDOW_SIZE]
    symbol_idx = (i + (WINDOW_SIZE // 2)) // SPS
    
    if symbol_idx < len(labels):
        X.append(window)
        Y.append(labels[symbol_idx])

X = np.array(X, dtype=np.float32)
Y = np.array(Y, dtype=np.int64)

# PyTorch expects input shape: (Batch, Channels, Length)
# We have 1 channel (the FM phase diff)
X = X.reshape(-1, 1, WINDOW_SIZE)

# Split into Train and Test sets
split = int(0.8 * len(X))
X_train, y_train = torch.tensor(X[:split]), torch.tensor(Y[:split])
X_test, y_test = torch.tensor(X[split:]), torch.tensor(Y[split:])

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=64, shuffle=False)

# --- 3. The 1D CNN Architecture ---
class QuantumDemodulatorCNN(nn.Module):
    def __init__(self):
        super(QuantumDemodulatorCNN, self).__init__()
        # Conv Layer 1: Learns basic phase transition slopes
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        # Conv Layer 2: Learns complex ISI overlapping patterns
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.flatten = nn.Flatten()
        # Dense layers to output the final 4 symbol probabilities
        self.fc1 = nn.Linear(32 * WINDOW_SIZE, 64)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(64, 4) # 4 classes for 4-ary CPM

    def forward(self, x):
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        return x

model = QuantumDemodulatorCNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# --- 4. Training Loop ---
print("\n🧠 Training the Deep Learning Equalizer...")
epochs = 10

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    # Validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            outputs = model(batch_x)
            _, predicted = torch.max(outputs.data, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()
            
    accuracy = 100 * correct / total
    print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f} | Validation Accuracy: {accuracy:.2f}%")

print("\n💾 Training complete. Saving 'quantum_demodulator.pth'")
torch.save(model.state_dict(), "quantum_demodulator.pth")
