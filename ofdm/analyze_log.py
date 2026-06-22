import numpy as np
import matplotlib.pyplot as plt
import sys
import os

def analyze_capture(filepath):
    if not os.path.exists(filepath):
        print(f"❌ Error: File '{filepath}' not found.")
        return

    # 1. Load the binary archive
    print(f"📂 Loading: {filepath}")
    data = np.load(filepath)
    


# 2. Extract Arrays from the Batch File
    raw_ber_arr = data['raw_ber_array']
    final_ber_arr = data['final_ber_array']
    phase_arr = data['phase_shift_array']
    att_arr = data['attenuation_array']
    lock_arr = data['lock_ratio_array']
    total_bursts = data['total_bursts']

    # 3. Print the 5-Minute Averages
    print("\n" + "="*50)
    print(f"📡 5-MINUTE BATCH TELEMETRY ({total_bursts} Bursts Analyzed)")
    print("="*50)
    print(f"Average Sync Lock:    {np.mean(lock_arr):.1f}x (Confidence)")
    print(f"Average Phase Shift:  {np.mean(phase_arr):.2f}°")
    print(f"Average Attenuation:  {np.mean(att_arr):.4f} (Magnitude)")
    print("-" * 50)
    print(f"AVERAGE RAW BER:      {np.mean(raw_ber_arr)*100:.2f}%")
    print(f"AVERAGE HEALED BER:   {np.mean(final_ber_arr)*100:.4f}%")
    print("="*50)

    # 4. Generate the Trend Line Graph
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(raw_ber_arr * 100, color='red', label='Raw Over-the-Air BER', alpha=0.8)
    ax.plot(final_ber_arr * 100, color='cyan', label='FEC-Healed BER', linewidth=2)

    ax.set_title("5-Minute Rydberg Channel Stability", fontsize=14)
    ax.set_xlabel("Burst Number (Time)", fontsize=12)
    ax.set_ylabel("Bit Error Rate (%)", fontsize=12)
    ax.grid(color='gray', linestyle=':', alpha=0.5)
    ax.legend(loc='upper right')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Allow passing the filename via command line
    if len(sys.argv) > 1:
        target_file = sys.argv[1]
        analyze_capture(target_file)
    else:
        print("Usage: python analyze_log.py lab_logs/rydberg_burst_XXXXX.npz")
