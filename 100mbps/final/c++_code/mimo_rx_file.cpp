#include <iostream>
#include <vector>
#include <fstream>
#include <cmath>

using namespace std;

int main() {
    cout << "[RX] Initializing 400 Mbps MIMO C++ Receiver Listener..." << endl;
    size_t max_samps = 4096;

    ifstream infile("mimo_channel.bin", ios::binary);
    if (!infile.is_open()) {
        cerr << "[ERROR] Channel empty. Run the Transmitter first!" << endl;
        return 1;
    }

    ofstream outfile("perfect_output.txt", ios::binary);
    vector<float> rx_buffer(max_samps * 8);

    int block_count = 0;

    // Read blocks from the virtual channel file
    while (infile.read(reinterpret_cast<char*>(rx_buffer.data()), max_samps * 8 * sizeof(float))) {
        
        // Reverse mapping: Convert the 4 complex parallel channels back into bytes
        for (size_t samp = 0; samp < max_samps; samp++) {
            for (int ch = 0; ch < 4; ch++) {
                float real_val = rx_buffer[samp * 8 + (ch * 2)];
                float imag_val = rx_buffer[samp * 8 + (ch * 2) + 1];

                // Reconstruct the 8-bit character from I and Q amplitudes
                int low_nibble  = round(real_val * 15.0f);
                int high_nibble = round(imag_val * 15.0f);

                // Sanity bounds clipping
                low_nibble  = max(0, min(15, low_nibble));
                high_nibble = max(0, min(15, high_nibble));

                char decoded_byte = (high_nibble << 4) | low_nibble;

                // Stop writing if we hit empty padding
                if (decoded_byte != '\0') {
                    outfile.write(&decoded_byte, 1);
                }
            }
        }
        block_count++;
    }

    infile.close();
    outfile.close();
    cout << "[RX] Decoding Complete. Reconstructed file saved as 'perfect_output.txt' across " << block_count << " blocks." << endl;
    return 0;
}
