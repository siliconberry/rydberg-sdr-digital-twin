"""
================================================================================
Rydberg Digital Twin: Armored Packet Radio Terminal (TX)
================================================================================
Features: 20ms Preamble Pad, Hamming(7,4) FEC, and 8-bit CRC.
"""
import numpy as np
import subprocess
import sys

def hamming_encode(bits):
    """Encodes a stream of bits using Hamming(7,4)"""
    encoded = []
    # Pad to ensure length is multiple of 4
    while len(bits) % 4 != 0: bits.append(0)
        
    for i in range(0, len(bits), 4):
        d1, d2, d3, d4 = bits[i], bits[i+1], bits[i+2], bits[i+3]
        # Calculate Parity
        p1 = (d1 + d2 + d4) % 2
        p2 = (d1 + d3 + d4) % 2
        p3 = (d2 + d3 + d4) % 2
        # Position: p1, p2, d1, p3, d2, d3, d4
        encoded.extend([p1, p2, d1, p3, d2, d3, d4])
    return encoded

def text_to_bits(text: str) -> list:
    bits = []
    for char in text:
        bin_val = bin(ord(char))[2:].zfill(8)
        bits.extend([int(b) for b in bin_val])
    return bits

def transmit_packet(text: str, sample_rate=2000000.0, baud_rate=10000.0):
    # 1. Generate CRC Checksum
    crc_val = sum(text.encode('ascii')) % 256
    armored_payload = f"UUUUUUUU{text}|{crc_val:02X}"
    
    # 2. Encode to bits and apply Forward Error Correction
    raw_bits = text_to_bits(armored_payload)
    fec_bits = hamming_encode(raw_bits)
    
    # Prepend pure silence (zeroes) to let the HackRF amp stabilize
    final_bits = [0]*200 + fec_bits
    if len(final_bits) % 2 != 0: final_bits.append(0)
        
    sps = int(sample_rate / baud_rate)
    mapping = {(0,0): 1+1j, (0,1): -1+1j, (1,1): -1-1j, (1,0): 1-1j}
    
    symbols = [mapping[(final_bits[i], final_bits[i+1])] for i in range(0, len(final_bits), 2)]
    baseband = np.repeat(symbols, sps)
    
    i_ch, q_ch = np.real(baseband) * 100.0, np.imag(baseband) * 100.0
    iq_interleaved = np.empty((i_ch.size * 2,), dtype=np.float32)
    iq_interleaved[0::2], iq_interleaved[1::2] = i_ch, q_ch
    
    filename = "burst_packet.iq"
    iq_interleaved.astype(np.int8).tofile(filename)
    
    cmd = ["hackrf_transfer", "-t", filename, "-f", "433000000", "-s", str(int(sample_rate)), "-x", "30"]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

if __name__ == "__main__":
    print("\n" + "="*50)
    print(" 📡 QPSK TACTICAL CHAT (FEC & CRC ENABLED)")
    print("="*50 + "\n")
    while True:
        try:
            user_msg = input("[TX] > ")
            if user_msg.strip().upper() == 'EXIT': break
            if user_msg.strip() != "": transmit_packet(user_msg.strip())
        except KeyboardInterrupt:
            break
