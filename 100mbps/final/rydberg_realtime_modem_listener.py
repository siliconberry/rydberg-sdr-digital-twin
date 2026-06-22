import zmq
import time
import datetime
import sys

def get_ts(): 
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

def run_hardware_listener():
    print(f"[{get_ts()}] 🎧 INITIALIZING ZERO-MQ HARDWARE LISTENER (DUMMY SDR)")
    
    context = zmq.Context()
    
    # The Modem 'binds' and 'PUSHES'. The Receiver 'connects' and 'PULLS'.
    receiver = context.socket(zmq.PULL)
    receiver.connect("tcp://127.0.0.1:5555")
    
    print(f"[{get_ts()}] 🔗 Connected to Modem on Port 5555.")
    print(f"[{get_ts()}] ⏳ Waiting for AI-corrected data stream...\n")
    
    total_bytes = 0
    last_print_time = time.time()
    
    try:
        while True:
            # 1. Catch the live data chunk from the modem
            data = receiver.recv()
            total_bytes += len(data)
            
            current_time = time.time()
            elapsed = current_time - last_print_time
            
            # 2. Calculate and print throughput every 1.0 seconds
            if elapsed >= 1.0:
                # Math: (Bytes * 8 bits) / (time * 1,000,000) = Mbps
                mbps = (total_bytes * 8) / (elapsed * 1_000_000)
                
                # Use sys.stdout to overwrite the same line (prevents terminal spam)
                sys.stdout.write(f"\r[{get_ts()}] ⚡ LIVE ZMQ THROUGHPUT: {mbps:.2f} Mbps | Link Status: STABLE")
                sys.stdout.flush()
                
                # Reset counters for the next second
                total_bytes = 0
                last_print_time = current_time
                
    except KeyboardInterrupt:
        print(f"\n\n[{get_ts()}] 🛑 Hardware listener safely terminated by user.")
    finally:
        receiver.close()
        context.term()

if __name__ == "__main__":
    run_hardware_listener()
