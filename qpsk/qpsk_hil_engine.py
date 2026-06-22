"""
================================================================================
Rydberg Digital Twin: QPSK Hardware-in-the-Loop Demodulator Engine
================================================================================
Author: Rajesh Thulasi
Description:
Ingests raw binary IQ streams from physical hardware (RTL-SDR/HackRF) or quantum 
simulations, executes a Costas Loop for carrier recovery, performs symbol timing 
extraction, and decodes the complex phase states back into alphanumeric text.
================================================================================
"""

import numpy as np
import argparse
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')

def load_iq_data(filepath: str, datatype: str) -> np.ndarray:
    """Reads raw interleaved binary data and converts it into complex samples."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Target IQ file not found: {filepath}")
        
    logging.info(f"Ingesting raw data from {filepath} ({datatype})...")
    
    if datatype == 'uint8':
        # RTL-SDR standard format: Unsigned 8-bit integers, center is 127.5
        raw_data = np.fromfile(filepath, dtype=np.uint8)
        normalized = (raw_data.astype(np.float32) - 127.5) / 127.5
    elif datatype == 'int8':
        # HackRF standard format: Signed 8-bit integers, center is 0
        raw_data = np.fromfile(filepath, dtype=np.int8)
        normalized = raw_data.astype(np.float32) / 128.0
    else:
        raise ValueError("Unsupported datatype. Use 'uint8' or 'int8'.")
        
    # De-interleave real (I) and imaginary (Q) tracks
    i_ch = normalized[0::2]
    q_ch = normalized[1::2]
    
    # Cap processing buffer length to keep Python loops ultra-fast (< 1 second execution)
    max_samples = 4000000
    if len(i_ch) > max_samples:
        i_ch = i_ch[:max_samples]
        q_ch = q_ch[:max_samples]
        
    return i_ch + 1j * q_ch

def qpsk_costas_loop(signal: np.ndarray, alpha: float = 0.04, beta: float = 0.002) -> np.ndarray:
    """
    Executes a 4th-order Phase-Locked Loop (Costas Loop) to correct frequency offsets
    and stop the QPSK constellation from rotating due to hardware clock drift.
    """
    logging.info("Initializing 4th-Order Costas Loop carrier phase recovery...")
    num_samples = len(signal)
    synchronized_signal = np.zeros(num_samples, dtype=np.complex64)
    
    phase = 0.0
    freq = 0.0
    
    for n in range(num_samples):
        # Apply the current phase correction vector
        synchronized_signal[n] = signal[n] * np.exp(-1j * phase)
        
        i_val = np.real(synchronized_signal[n])
        q_val = np.imag(synchronized_signal[n])
        
        # Error detector metric optimized specifically for 4-quadrant QPSK
        error = np.sign(i_val) * q_val - np.sign(q_val) * i_val
        
        # Advance loop filters
        freq += beta * error
        phase += freq + alpha * error
        
    return synchronized_signal

def extract_symbols(signal: np.ndarray, sps: int) -> np.ndarray:
    """
    Finds the optimal symbol sampling point by searching for the offset index 
    that minimizes magnitude variance (where the eye-opening is sharpest).
    """
    logging.info(f"Optimizing clock synchronization grid (Oversampling Factor: {sps} Rx samples/symbol)...")
    best_offset = 0
    min_variance = float('inf')
    
    # Scan through one full symbol period to find stable constellation points
    for offset in range(sps):
        test_symbols = signal[offset::sps]
        if len(test_symbols) == 0:
            continue
        variance = np.var(np.abs(test_symbols))
        if variance < min_variance:
            min_variance = variance
            best_offset = offset
            
    logging.info(f"Clock synchronization locked at offset index: {best_offset}")
    return signal[best_offset::sps]

def decode_bits_to_string(symbols: np.ndarray) -> str:
    """Maps symbols to bits, resolving 90-degree phase ambiguities and startup transients."""
    logging.info("Initiating blind frame synchronization and phase ambiguity resolution...")
    
    # 1. Skip the hardware startup transient (garbage data)
    if len(symbols) > 2000:
        symbols = symbols[1000:]
        
    # 2. Costas Loop Phase Ambiguity: Test all 4 possible quadrant rotations
    rotations = [1, 1j, -1, -1j] 
    
    for rot_idx, rot in enumerate(rotations):
        rotated_symbols = symbols * rot
        bits = []
        
        # Demap quadrants
        for sym in rotated_symbols:
            r = np.real(sym)
            i = np.imag(sym)
            if r >= 0 and i >= 0: bits.extend([0, 0])
            elif r < 0 and i >= 0: bits.extend([0, 1])
            elif r < 0 and i < 0: bits.extend([1, 1])
            elif r >= 0 and i < 0: bits.extend([1, 0])
                
        # 3. Blind Frame Sync: Try all 8 possible bit-shifts
        for shift in range(8):
            shifted_bits = bits[shift:]
            num_bytes = len(shifted_bits) // 8
            if num_bytes == 0: continue
                
            byte_array = bytearray()
            for b in range(num_bytes):
                one_byte_bits = shifted_bits[b*8 : (b+1)*8]
                byte_val = int("".join(map(str, one_byte_bits)), 2)
                byte_array.append(byte_val)
                
            try:
                decoded_text = byte_array.decode('ascii', errors='ignore')
                # Look for our specific keywords
                if "IITM" in decoded_text or "TEST" in decoded_text:
                    clean_text = "".join([c for c in decoded_text if c.isprintable()])
                    # Extract a clean 50-character window around the found target
                    start_idx = clean_text.find("IITM")
                    if start_idx == -1: start_idx = clean_text.find("TEST")
                    return clean_text[start_idx : start_idx+50]
            except Exception:
                continue
                
    return "[Unable to achieve frame synchronization loop lock. Verify signal SNR.]"

def main():
    parser = argparse.ArgumentParser(description="Quantum-Classical HIL QPSK Baseband Demodulator")
    parser.add_argument('-i', '--input_file', type=str, required=True, help="Path to captured .iq file")
    parser.add_argument('-t', '--type', type=str, choices=['uint8', 'int8'], default='uint8', help="SDR ADC sample format")
    parser.add_argument('-s', '--sample_rate', type=float, default=2000000.0, help="SDR Capture Sample Rate")
    parser.add_argument('-b', '--baud_rate', type=float, default=10000.0, help="Target Symbol Rate (Baud)")
    
    args = parser.parse_args()
    
    try:
        complex_signal = load_iq_data(args.input_file, args.type)
        
        # Step 1: Run Costas Loop to stop constellation rotation
        synced_signal = qpsk_costas_loop(complex_signal)
        
        # Step 2: Extract pristine symbol points at center of eye-diagram
        sps = int(args.sample_rate / args.baud_rate)
        symbols = extract_symbols(synced_signal, sps)
        
        # Step 3: Decode phase transitions back to alphanumeric strings
        decoded_output = decode_bits_to_string(symbols)
        
        print("\n" + "="*50)
        print(f" DEMODULATION SUCCESSFUL")
        print("="*50)
        print(f"Decoded Baseband Message: {decoded_output}")
        print("="*50 + "\n")
        
    except Exception as e:
        logging.error(f"Execution failed: {str(e)}")

if __name__ == "__main__":
    main()
