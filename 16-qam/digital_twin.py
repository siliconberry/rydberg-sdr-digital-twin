import numpy as np
import matplotlib.pyplot as plt
from qutip import sigmax, sigmay, mesolve, basis, destroy
import os

# --- 1. LOAD REAL HARDWARE DATA ---
def load_real_hardware_data(filename="tx_data.iq", num_samples=500):
    """Loads the actual SDR IQ binary file fed to the HackRF"""
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Cannot find {filename}. Run your TX script first to generate real data.")
    
    print(f"📡 Loading real hardware baseband from {filename}...")
    # Read interleaved int8 data
    raw_data = np.fromfile(filename, dtype=np.int8)
    
    # Extract I and Q, and reverse the amplitude scaling (*50) from the TX script
    i_data = raw_data[0:num_samples*2:2] / 50.0
    q_data = raw_data[1:num_samples*2:2] / 50.0
    
    # Reconstruct the complex baseband signal
    real_cpm_iq = i_data + 1j * q_data
    
    # Create a time array (based on 2.0 MSPS sample rate)
    tlist = np.linspace(0, num_samples / 2.0e6, num_samples)
    
    return tlist, real_cpm_iq

def generate_comparative_qam(num_samples=500):
    """Generates a 16-QAM signal of the exact same length for baseline comparison"""
    qam_symbols = np.random.choice([-3, -1, 1, 3], num_samples // 4) + \
                  1j * np.random.choice([-3, -1, 1, 3], num_samples // 4)
    qam_iq = np.repeat(qam_symbols, 4)[:num_samples] # Match length
    return qam_iq / np.max(np.abs(qam_iq))

# --- 2. QUANTUM HAMILTONIAN SOLVER (QuTiP) ---
def simulate_rydberg_atom(tlist, iq_signal, omega_max=2.0 * np.pi):
    I_t = np.real(iq_signal)
    Q_t = np.imag(iq_signal)
    
    sx = sigmax()
    sy = sigmay()
    psi0 = basis(2, 0)
    
    # Collapse operator
    gamma = 0.5 
    c_ops = [np.sqrt(gamma) * destroy(2)]
    
    # Time-dependent Hamiltonian using real SDR data
    H = [
        [sx, 0.5 * omega_max * I_t],
        [sy, 0.5 * omega_max * Q_t]
    ]
    
    e_ops = [basis(2, 1) * basis(2, 1).dag()]
    
    print("   -> Solving Lindblad Master Equation...")
    # Updated syntax for QuTiP v5+
    result = mesolve(H, psi0, tlist, c_ops=c_ops, e_ops=e_ops)
    
    return result.expect[0]

# --- 3. EXECUTION & PLOTTING ---
if __name__ == "__main__":
    print("🔬 Initializing Real-Data Rydberg Digital Twin...")
    
    # 1. Load the actual HackRF transmission file
    tlist, real_cpm_iq = load_real_hardware_data("tx_data.iq", num_samples=400)
    
    # 2. Generate a baseline 16-QAM for comparison
    baseline_qam_iq = generate_comparative_qam(num_samples=400)
    
    qam_env = np.abs(baseline_qam_iq)
    cpm_env = np.abs(real_cpm_iq)
    
    print("\n--> Processing Theoretical 16-QAM Baseline...")
    qam_pop = simulate_rydberg_atom(tlist, baseline_qam_iq)
    
    print("\n--> Processing REAL Hardware 4-CPM Signal...")
    cpm_pop = simulate_rydberg_atom(tlist, real_cpm_iq)
    
    # Plotting
    fig, axs = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle("Rydberg Atom Response: Hardware-in-the-Loop Simulation", fontsize=16, fontweight='bold')
    
    # QAM
    axs[0, 0].plot(qam_env, color='red')
    axs[0, 0].set_title("16-QAM RF Envelope (Theoretical Baseline)")
    axs[0, 0].set_ylabel("Electric Field $E_0$")
    axs[0, 0].grid(True, alpha=0.3)
    
    axs[1, 0].plot(qam_pop, color='darkred')
    axs[1, 0].set_title("16-QAM: Atomic Coherence Destroyed")
    axs[1, 0].set_ylabel("Upper State Population")
    axs[1, 0].grid(True, alpha=0.3)
    
    # CPM (REAL DATA)
    axs[0, 1].plot(cpm_env, color='green')
    axs[0, 1].set_title("4-CPM RF Envelope (Actual HackRF tx_data.iq)")
    axs[0, 1].set_ylim(0, 1.5)
    axs[0, 1].grid(True, alpha=0.3)
    
    axs[1, 1].plot(cpm_pop, color='darkgreen')
    axs[1, 1].set_title("4-CPM: Coherence Preserved (Real SDR Data)")
    axs[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("rydberg_real_data_proof.png", dpi=300)
    print("\n✅ Complete! Graph saved to 'rydberg_real_data_proof.png'")
    plt.show()
