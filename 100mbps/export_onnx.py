import torch
import torch.nn as nn

# 1. Redefine the exact 4-channel MIMO Neural Network structure from your script
class MIMOHamiltonianInformedDPD(nn.Module):
    def __init__(self, memory_depth=7):
        super(MIMOHamiltonianInformedDPD, self).__init__()
        self.mimo_eng = nn.Sequential(
            nn.Conv1d(in_channels=8, out_channels=64, kernel_size=memory_depth, padding=3),
            nn.Tanh(),
            nn.Conv1d(64, 64, kernel_size=memory_depth, padding=3),
            nn.Tanh(),
            nn.Conv1d(64, out_channels=8, kernel_size=memory_depth, padding=3)
        )

    def forward(self, x):
        return self.mimo_eng(x)

# 2. Instantiate the model
model = MIMOHamiltonianInformedDPD()
model.eval() # Put model in evaluation/inference mode

# 3. Create a dummy input tracking [Batch=1, Channels=8 (4 Antennas * I/Q), Samples=4096]
# This defines the execution matrix size that the C++ binary expects!
dummy_input = torch.randn(1, 8, 4096)

# 4. Export the weights to a static graph file
# 4. Export the weights to a static graph file using Opset 15 (IR Version 8)
torch.onnx.export(
    model,
    dummy_input,
    "mimo_hi_dpd_model.onnx",
    export_params=True,
    opset_version=15,  # <-- CHANGED FROM 11 TO 15
    input_names=['raw_oam_payload'],
    output_names=['dpd_corrected_payload']
)

print("[SUCCESS] Created 'mimo_hi_dpd_model.onnx' in your directory!")

