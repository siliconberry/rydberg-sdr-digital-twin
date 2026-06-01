"""
================================================================================
Rydberg Digital Twin: Classical RF Baseband Generator
================================================================================
Author: Rajesh Thulasi, Dept of CSE, 
Institution: Hindustan Institute of Technology and Science (HITS), Chennai, India
License: MIT

Description:
A software-defined radio utility for synthesizing raw 8-bit interleaved IQ 
baseband files. This script generates Amplitude Modulated (AM) audio test tones 
designed to be broadcasted over-the-air via a HackRF Pro (or similar SDR) for 
classical baseline validation prior to quantum laboratory deployment.

Quick Execution:
    python3 generate_classical_tx.py --message_freq 10000 --duration 10
================================================================================
"""

import numpy as np
import logging
import argparse

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')

def generate_am_iq_file(filename: str, sample_rate: float, duration: float, message_freq: float, mod_index: float):
    logging.info(f"Generating {duration}s AM Baseband (Tone: {message_freq/1e3} kHz) at {sample_rate/1e6} MSps...")
    
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    message = np.sin(2 * np.pi * message_freq * t)
    
    i_channel = 1.0 + (mod_index * message)
    q_channel = np.zeros_like(i_channel)
    
    max_val = np.max(np.abs(i_channel))
    i_scaled = (i_channel / max_val) * 120.0
    
    iq_interleaved = np.empty((i_channel.size * 2,), dtype=np.float32)
    iq_interleaved[0::2] = i_scaled
    iq_interleaved[1::2] = q_channel
    
    iq_int8 = iq_interleaved.astype(np.int8)
    iq_int8.tofile(filename)
    logging.info(f"Success! Saved as {filename}. Size: {len(iq_int8) / 1e6:.2f} MB")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HackRF AM Baseband IQ Generator")
    parser.add_argument('-f', '--filename', type=str, default='classical_test_tone.iq')
    parser.add_argument('-s', '--sample_rate', type=float, default=2000000.0)
    parser.add_argument('-d', '--duration', type=float, default=10.0, help="Duration in seconds")
    parser.add_argument('-m', '--message_freq', type=float, default=10000.0, help="Audio tone frequency in Hz")
    parser.add_argument('-i', '--mod_index', type=float, default=0.8, help="AM Modulation depth (0.1 to 1.0)")
    
    args = parser.parse_args()
    
    generate_am_iq_file(args.filename, args.sample_rate, args.duration, args.message_freq, args.mod_index)
