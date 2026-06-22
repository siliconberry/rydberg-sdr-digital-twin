import numpy as np
import torch
import torch.nn as nn
import zmq
import time
import datetime

def get_ts(): return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

# --- 1. AI MODEL ARCHITECTURE (Must match training script) ---
class WidebandHIDPD(nn.Module):
    def __init__(self):
        super(WidebandHIDPD, self).__init__()
        self.conv_net = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=15, padding=7),
            nn.LeakyReLU(0.1),
            nn.Conv1d(64, 64, kernel_size=15, padding=7),
            nn.LeakyReLU(0.1),
            nn.Conv1d(64, 2, kernel_size=15, padding=7)
        )
    def forward(self, x): return self.conv_net(x)

# --- 2. THE REAL-TIME STREAMING ENGINE ---
def run_live_modem():
    print(f"[{get_ts()}] 🚀 INITIALIZING ZERO-MQ REAL-TIME HI-DPD MODEM")
    
    # Initialize Neural Network (In a real deployment, load the trained .pth weights)
    model = WidebandHIDPD()
    model.eval() # CRITICAL: Sets PyTorch to high-speed inference mode
    
    # Initialize ZeroMQ Publisher Socket
    context = zmq.Context()
    sdr_socket = context.socket(zmq.PUSH)
    # Binds to local port. The NI SDR Driver will listen here.
    sdr_socket.bind("tcp://127.0.0.1:5555") 
    
    print(f"[{get_ts()}] 📡 ZMQ Socket Bound. Streaming live IQ data to Port 5555...")
    
    num_subcarriers = 256
    cp_length = 64
    

    try:
        frame_count = 0
        batch_size = 200  # Process 200 OFDM frames simultaneously for high throughput
        
        while True: # Continuous Real-Time Loop
            # 1. GENERATE BATCHED LIVE DATA (shape: 200 frames, 256 subcarriers)
            qam_symbols = np.random.choice([-3, -1, 1, 3], (batch_size, num_subcarriers)) + \
                          1j * np.random.choice([-3, -1, 1, 3], (batch_size, num_subcarriers))
            qam_symbols = qam_symbols / np.max(np.abs(qam_symbols))
            
            # 2. OFDM MODULATION (Vectorized across the batch)
            time_domain = np.fft.ifft(qam_symbols, axis=1, norm='ortho')
            ofdm_frames = np.concatenate((time_domain[:, -cp_length:], time_domain), axis=1)
            
            # 3. REAL-TIME AI PREDISTORTION (High-Speed Batch Inference)
            with torch.no_grad():
                # Shape: (Batch=200, Channels=2, Length=320)
                tensor_in = torch.tensor(np.stack([np.real(ofdm_frames), np.imag(ofdm_frames)], axis=1), dtype=torch.float32)
                
                # Pass all 200 frames through the AI simultaneously
                corrected_tensor = model(tensor_in)
                
                corrected_np = corrected_tensor.numpy()
                corrected_complex = corrected_np[:, 0, :] + 1j * corrected_np[:, 1, :]
                
            # 4. QUANTIZE AND STREAM BATCH TO NI HARDWARE
            iq_int8 = np.empty((batch_size, corrected_complex.shape[1] * 2), dtype=np.int8)
            iq_int8[:, 0::2] = (np.real(corrected_complex) * 127).astype(np.int8)
            iq_int8[:, 1::2] = (np.imag(corrected_complex) * 127).astype(np.int8)
            
            # Push the massive 128 KB buffer instantly to the socket
            sdr_socket.send(iq_int8.tobytes())
            
            frame_count += batch_size
            
            # Removed the time.sleep() entirely. Let the CPU rip at maximum speed.

    except KeyboardInterrupt:
        print(f"\n[{get_ts()}] 🛑 Real-Time Modem safely terminated by user.")


    finally:
        sdr_socket.close()
        context.term()

if __name__ == "__main__":
    run_live_modem()
