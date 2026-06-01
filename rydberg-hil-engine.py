"""
================================================================================
Rydberg Digital Twin: Hardware-in-the-Loop (HIL) DSP Engine
================================================================================
Author: Rajesh Thulasi, Dept of CSE
Institution: Hindustan Institute of Technology and Science (HITS), Chennai, India
License: MIT

Description:
This script acts as the bridge between the physical RF hardware and the digital 
twin architecture. It ingests live, raw binary IQ data from Software-Defined 
Radios (SDRs) or oscilloscopes, extracts the amplitude envelope via custom DSP, 
and dynamically toggles to a QuTiP simulation fallback if physical hardware 
is disconnected.

Quick Execution:
    python3 rydberg-hil-engine.py --help

QUICK REFERENCE LAB COMMANDS:

1. Transmit Classical Test Tone (HackRF at 433 MHz, 2 MSps, IF Gain 20):
   hackrf_transfer -t classical_test_tone.iq -f 433000000 -s 2000000 -x 20 -R

2. Capture Live Over-the-Air or Photodiode Data (RTL-SDR, 3 seconds, Fixed Gain 10):
   rtl_sdr -f 433000000 -s 2000000 -g 10 -n 6000000 live_photodiode_stream.iq

3. Run this DSP Engine (Defaults to uint8 for RTL-SDR captures):
   python3 rydberg-hil-engine.py --input_file live_photodiode_stream.iq --data_type uint8 --sample_rate 2000000
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import qutip as qt
import logging
import os
import argparse

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')

class RydbergHILEngine:
    """
    Hardware-in-the-Loop (HIL) execution layer for Rydberg Quantum Receivers.
    """
    def __init__(self, sample_rate_hz: float = 2e6):
        self.sample_rate = sample_rate_hz
        logging.info(f"HIL Engine Initialized at Sample Rate: {self.sample_rate / 1e6:.2f} MSps")
        
    def ingest_physical_sdr_data(self, file_path: str, data_type: str = 'complex32') -> np.ndarray:
        if not os.path.exists(file_path):
            logging.error(f"Hardware source file '{file_path}' not found! Falling back to simulation.")
            return None
            
        logging.info(f"Ingesting physical data stream from: {file_path} (Format: {data_type})")
        
        if data_type == 'complex32':
            raw_data = np.fromfile(file_path, dtype=np.complex64)
            
        elif data_type == 'int8':
            # Used for HackRF native captures
            raw_bytes = np.fromfile(file_path, dtype=np.int8)
            float_data = raw_bytes.astype(np.float32) / 128.0
            raw_data = float_data[::2] + 1j * float_data[1::2]
            
        elif data_type == 'uint8':
            # Used for RTL-SDR native captures
            raw_bytes = np.fromfile(file_path, dtype=np.uint8)
            float_data = (raw_bytes.astype(np.float32) - 127.5) / 128.0
            raw_data = float_data[::2] + 1j * float_data[1::2]
        else:
            raise ValueError(f"Unsupported data_type: {data_type}")
            
        return raw_data

    def run_dsp_demodulator(self, raw_signal: np.ndarray) -> np.ndarray:
        logging.info("Executing DSP pipeline on active signal channel...")
        envelope = np.abs(raw_signal)
        demodulated_signal = envelope - np.mean(envelope)
        if np.max(np.abs(demodulated_signal)) > 0:
            demodulated_signal /= np.max(np.abs(demodulated_signal))
        return demodulated_signal

    def generate_simulated_backup(self, duration_secs: float, message_freq_hz: float) -> np.ndarray:
        logging.warning("Booting QuTiP simulation engine fallback...")
        tlist = np.linspace(0, duration_secs * 1e6, int(self.sample_rate * duration_secs))
        
        g, e, r1, r2 = qt.basis(4,0), qt.basis(4,1), qt.basis(4,2), qt.basis(4,3)
        sigma_eg, sigma_r1e, sigma_r2r1 = e*g.dag(), r1*e.dag(), r2*r1.dag()
        
        H_static = 0.5 * 0.5 * (sigma_eg + sigma_eg.dag()) + 0.5 * 4.0 * (sigma_r1e + sigma_r1e.dag())
        c_ops = [np.sqrt(3.0) * g * e.dag(), np.sqrt(0.05) * e * r1.dag()]
        
        rf_envelope = 2.0 * (1.0 + 0.8 * np.sin(2 * np.pi * (message_freq_hz / 1e6) * tlist))
        H_total = [H_static, [0.5 * (sigma_r2r1 + sigma_r2r1.dag()), rf_envelope]]
        
        result = qt.mesolve(H_total, g, tlist, c_ops=c_ops, e_ops=[e * e.dag()])
        return result.expect[0]


if __name__ == "__main__":
    # 1. Setup Command Line Arguments
    parser = argparse.ArgumentParser(description="Rydberg HIL Baseband Demodulator")
    parser.add_argument('-i', '--input_file', type=str, default='live_photodiode_stream.iq', 
                        help='Path to the physical SDR IQ data file')
    parser.add_argument('-t', '--data_type', type=str, choices=['uint8', 'int8', 'complex32'], default='uint8', 
                        help='Data format (uint8 for RTL-SDR, int8 for HackRF, complex32 for GNU Radio)')
    parser.add_argument('-s', '--sample_rate', type=float, default=2000000.0, 
                        help='Sampling rate in Hz (Default: 2000000)')
    
    args = parser.parse_args()

    # 2. Initialize Engine with CLI parameters
    engine = RydbergHILEngine(sample_rate_hz=args.sample_rate)
    
    # 3. Attempt physical ingestion
    raw_voltage_stream = engine.ingest_physical_sdr_data(args.input_file, data_type=args.data_type)
    
    # 4. Simulation fallback if file is missing
    if raw_voltage_stream is None:
        raw_voltage_stream = engine.generate_simulated_backup(duration_secs=0.0005, message_freq_hz=10000)
        
    # 5. Process and Extract Baseband
    clean_output = engine.run_dsp_demodulator(raw_voltage_stream)
    
    # 6. Output to PNG
    plt.figure(figsize=(10, 4))
    plt.plot(clean_output[:1000], label='Demodulated Stream')
    plt.title('HIL Demodulator Output Channel')
    plt.xlabel('Sample Index')
    plt.ylabel('Normalized Voltage')
    plt.grid(True)
    plt.savefig('hil_demod_output.png', dpi=300)
    logging.info("HIL validation complete. Plot saved as 'hil_demod_output.png'.")
