"""
================================================================================
Rydberg Digital Twin: Real-Time Streaming QPSK DSP Receiver (with Squelch)
================================================================================
"""

import sys
import numpy as np
import argparse

def process_stream(sample_rate: float, baud_rate: float, squelch: float):
    sps = int(sample_rate / baud_rate)
    
    # Process in 100ms chunks
    block_samples = int(sample_rate * 0.1) 
    byte_chunk_size = block_samples * 2 
    
    phase, freq = 0.0, 0.0
    alpha, beta = 0.04, 0.002 
    
    sys.stderr.write(f"[INFO] Streaming engine active. Squelch Threshold: {squelch}\n")
    sys.stderr.write(f"[INFO] Waiting for HackRF transmission...\n\n")
    sys.stderr.flush()
    
    try:
        while True:
            raw_bytes = sys.stdin.buffer.read(byte_chunk_size)
            if not raw_bytes or len(raw_bytes) < byte_chunk_size:
                break 
                
            raw_array = np.frombuffer(raw_bytes, dtype=np.uint8)
            normalized = (raw_array.astype(np.float32) - 127.5) / 127.5
            signal = normalized[0::2] + 1j * normalized[1::2]
            
            # --- GATE 1: RF POWER SQUELCH ---
            # Calculate the average amplitude of the radio wave in this block
            rf_power = np.mean(np.abs(signal))


            # Print the live power level to the terminal, overwriting the same line
            sys.stderr.write(f"Live RF Power: {rf_power:.4f} | Squelch Target: {squelch}\r")
            sys.stderr.flush()


            if rf_power < squelch:
                continue # The channel is quiet. Ignore the static.
                
            # --- CARRIER RECOVERY ---
            synced_signal = np.zeros(len(signal), dtype=np.complex64)
            for n in range(len(signal)):
                synced_signal[n] = signal[n] * np.exp(-1j * phase)
                i_val = np.real(synced_signal[n])
                q_val = np.imag(synced_signal[n])
                error = np.sign(i_val) * q_val - np.sign(q_val) * i_val
                freq += beta * error
                phase += freq + alpha * error
                
            symbols = synced_signal[::sps]
            
            # --- GATE 2: FEC DECODER & CRC FIREWALL ---
            rotations = [1, 1j, -1, -1j]
            packet_found = False
            
            for rot in rotations:
                if packet_found: break
                
                rotated_symbols = symbols * rot
                bits = []
                for sym in rotated_symbols:
                    r, i = np.real(sym), np.imag(sym)
                    if r >= 0 and i >= 0: bits.extend([0, 0])
                    elif r < 0 and i >= 0: bits.extend([0, 1])
                    elif r < 0 and i < 0: bits.extend([1, 1])
                    elif r >= 0 and i < 0: bits.extend([1, 0])
                
                # Because 4 bits became 7, we must check 14 possible shift alignments
                for shift in range(14):
                    shifted = bits[shift:]
                    num_blocks = len(shifted) // 7
                    if num_blocks == 0: continue
                    
                    decoded_bits = []
                    healed_errors = 0
                    
                    # Hamming(7,4) Decoding & Error Healing
                    for b in range(num_blocks):
                        block = shifted[b*7 : (b+1)*7]
                        # Calculate Syndrome
                        s1 = (block[0] + block[2] + block[4] + block[6]) % 2
                        s2 = (block[1] + block[2] + block[5] + block[6]) % 2
                        s3 = (block[3] + block[4] + block[5] + block[6]) % 2
                        syndrome = s1*1 + s2*2 + s3*4
                        
                        # Heal the flipped bit
                        if syndrome > 0:
                            idx = syndrome - 1
                            if idx < 7:
                                block[idx] ^= 1 
                                healed_errors += 1
                                
                        # Extract the repaired data bits
                        decoded_bits.extend([block[2], block[4], block[5], block[6]])
                        
                    # Reconstruct Bytes
                    num_bytes = len(decoded_bits) // 8
                    byte_array = bytearray()
                    for b in range(num_bytes):
                        one_byte_bits = decoded_bits[b*8 : (b+1)*8]
                        byte_array.append(int("".join(map(str, one_byte_bits)), 2))
                        
                    try:
                        text = byte_array.decode('ascii', errors='ignore')
                        
                        # Find the Sync Preamble and the CRC tag
                        if "UUUU" in text and "|" in text:
                            parts = text.split("UUUUUUUU")[-1].split("|")
                            if len(parts) >= 2:
                                message = parts[0]
                                crc_tag = parts[1][:2]
                                
                                # CRC Check: Re-calculate hash on the repaired message
                                expected_crc = sum(message.encode('ascii')) % 256
                                if crc_tag == f"{expected_crc:02X}":
                                    sys.stdout.write(f"\n[RX] {message}  (Healed Bits: {healed_errors})\n")
                                    sys.stdout.flush()
                                    packet_found = True
                                    break
                    except Exception:
                        continue

            # Output the clean string to the terminal
            #if best_text:
            #    sys.stdout.write(best_text + " ")
            #    sys.stdout.flush()

    except KeyboardInterrupt:
        sys.stderr.write("\n[INFO] Engine stopped.\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-s', '--sample_rate', type=float, default=200000.0)
    parser.add_argument('-b', '--baud_rate', type=float, default=10000.0)
    parser.add_argument('-sq', '--squelch', type=float, default=0.08, help="RF Power threshold to ignore noise")
    args = parser.parse_args()
    
    process_stream(args.sample_rate, args.baud_rate, args.squelch)
