#include <iostream>
#include <vector>
#include <fstream>
#include <cmath>

using namespace std;

int main() {
    cout << "[RX] Listening on Live 400 Mbps Virtual Channel..." << endl;
    size_t max_samps = 4096;

    // Connect to the LIVE LINUX PIPE
    ifstream infile("mimo_live_pipe", ios::binary);
    
    // Output files: One for the text, one for the PNG plotting data
    ofstream text_out("live_output.txt", ios::binary);
    ofstream iq_out("rx_iq_log.bin", ios::binary);

    vector<float> rx_buffer(max_samps * 8);
    int block_count = 0;

    // This loop BLOCKS and waits for the TX terminal to send data!
    while (infile.read(reinterpret_cast<char*>(rx_buffer.data()), max_samps * 8 * sizeof(float))) {
        
        // Save raw IQ wave data for Python PNG generation
        iq_out.write(reinterpret_cast<char*>(rx_buffer.data()), max_samps * 8 * sizeof(float));

        // Demodulate the 4 parallel streams back into text
        for (size_t samp = 0; samp < max_samps; samp++) {
            for (int ch = 0; ch < 4; ch++) {
                float real_val = rx_buffer[samp * 8 + (ch * 2)];
                float imag_val = rx_buffer[samp * 8 + (ch * 2) + 1];

                int low_nibble  = max(0, min(15, (int)round(real_val * 15.0f)));
                int high_nibble = max(0, min(15, (int)round(imag_val * 15.0f)));

                char decoded_byte = (high_nibble << 4) | low_nibble;

                if (decoded_byte != '\0') {
                    text_out.write(&decoded_byte, 1);
                }
            }
        }
        block_count++;
        cout << "\r[RX] Receiving Live Stream... Frame " << block_count << flush;
    }

    cout << "\n[RX] Link Closed. Recovered text to 'live_output.txt' and IQ data to 'rx_iq_log.bin'." << endl;
    
    infile.close();
    text_out.close();
    iq_out.close();
    return 0;
}
