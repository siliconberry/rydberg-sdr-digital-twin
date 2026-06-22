"""
================================================================================
Rydberg Digital Twin: Digital QPSK Baseband Generator
================================================================================
Author: Rajesh Thulasi
Description:
Translates a human-readable text string into binary, maps the binary to 
QPSK phase constellations, oversamples for SDR transmission, and exports a 
raw 8-bit interleaved IQ file for HackRF Pro digital broadcasting.
================================================================================
"""

import numpy as np
import argparse
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')

def text_to_bits(text: str) -> list:
    """Converts a string to a list of binary bits."""
    bits = []
    for char in text:
        # Convert char to 8-bit binary string, then append each bit as an integer
        bin_val = bin(ord(char))[2:].zfill(8)
        bits.extend([int(b) for b in bin_val])
    return bits

def generate_qpsk_iq(text: str, filename: str, sample_rate: float, baud_rate: float):
    logging.info(f"Encoding digital message: '{text}'")
    bits = text_to_bits(text)
    
    # QPSK requires an even number of bits (2 bits per symbol)
    if len(bits) % 2 != 0:
        bits.append(0)
        
    # Calculate how many SDR samples represent a single digital symbol
    samples_per_symbol = int(sample_rate / baud_rate)
    logging.info(f"Generated {len(bits)} bits. Mapping to QPSK constellation...")
    
    # Standard QPSK Constellation Mapping
    mapping = {
        (0,0): 1.0 + 1.0j,   # Quadrant 1 (45 deg)
        (0,1): -1.0 + 1.0j,  # Quadrant 2 (135 deg)
        (1,1): -1.0 - 1.0j,  # Quadrant 3 (225 deg)
        (1,0): 1.0 - 1.0j    # Quadrant 4 (315 deg)
    }
    
    symbols = []
    for i in range(0, len(bits), 2):
        bit_pair = (bits[i], bits[i+1])
        symbols.append(mapping[bit_pair])
        
    # Oversampling: Hold each symbol's voltage flat for the duration of the clock cycle
    baseband = np.repeat(symbols, samples_per_symbol)
    
    # Scale amplitude to 100 (safely under the 127 limit of 8-bit integers) to prevent clipping
    i_channel = np.real(baseband) * 100.0
    q_channel = np.imag(baseband) * 100.0
    
    # Interleave I and Q channels for HackRF hardware
    iq_interleaved = np.empty((i_channel.size * 2,), dtype=np.float32)
    iq_interleaved[0::2] = i_channel
    iq_interleaved[1::2] = q_channel
    
    # Cast to int8 and save to disk
    iq_int8 = iq_interleaved.astype(np.int8)
    iq_int8.tofile(filename)
    
    duration = len(baseband) / sample_rate
    logging.info(f"Success! Saved {duration*1000:.2f} ms of digital RF to {filename}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QPSK Baseband Digital TX")
    parser.add_argument('-m', '--message', type=str, default="IITM-RYDBERG-TEST", help="Text to encode")
    parser.add_argument('-f', '--filename', type=str, default='qpsk_test.iq')
    parser.add_argument('-s', '--sample_rate', type=float, default=2000000.0)
    parser.add_argument('-b', '--baud_rate', type=float, default=10000.0, help="Symbols per second (Baud)")
    
    args = parser.parse_args()
    generate_qpsk_iq(args.message, args.filename, args.sample_rate, args.baud_rate)
