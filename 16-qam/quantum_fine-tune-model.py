import torch
import torch.nn as nn
import numpy as np
import torch.optim as optim

# 1. Define same architecture as before
class QuantumDemodulatorCNN(nn.Module):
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

# 2. Load Real Data and Labels
fm = np.load("real_world_data.npy")
# Create labels [0, 1, 2, 3] repeating
labels = np.tile([0, 1, 2, 3], len(fm) // 4 + 1)[:len(fm)]

# Create sliding windows for training
windows = np.array([fm[i:i+10] for i in range(len(fm)-10)])
labels_trimmed = labels[5:len(fm)-5] # Align labels with windows

# 3. Fine-Tuning
model = QuantumDemodulatorCNN()
model.load_state_dict(torch.load("quantum_demodulator.pth"))
optimizer = optim.Adam(model.parameters(), lr=0.0001) # Lower LR for fine-tuning
criterion = nn.CrossEntropyLoss()

X = torch.tensor(windows.reshape(-1, 1, 10), dtype=torch.float32)
Y = torch.tensor(labels_trimmed, dtype=torch.long)

print("🛠️ Fine-tuning model on real-world data...")
for epoch in range(5):
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, Y)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1} | Loss: {loss.item():.4f}")

torch.save(model.state_dict(), "quantum_demodulator_v2.pth")
print("✅ Saved as quantum_demodulator_v2.pth")
