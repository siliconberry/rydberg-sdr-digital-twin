#include <iostream>
#include <vector>
#include <complex>
#include <fstream>
#include <iterator>

using namespace std;

int main() {
    cout << "[TX] Initializing 400 Mbps Live MIMO Transmitter..." << endl;
    size_t max_samps = 4096;

    ifstream infile("../mission_data.txt", ios::binary);
    if (!infile.is_open()) {
        cerr << "[ERROR] Could not find ../mission_data.txt!" << endl;
        return 1;
    }

    // Open the LIVE LINUX PIPE (No truncation!)
    ofstream outfile("mimo_live_pipe", ios::binary);
    if (!outfile.is_open()) {
        cerr << "[ERROR] Could not connect to mimo_live_pipe. Did you create the FIFO?" << endl;
        return 1;
    }

    vector<char> file_buffer((istreambuf_iterator<char>(infile)), istreambuf_iterator<char>());
    infile.close();
    cout << "[TX] Loaded " << file_buffer.size() << " bytes. Transmitting live stream..." << endl;

    size_t file_idx = 0;
    int block_count = 0;

    while (file_idx < file_buffer.size()) {
	// --- THE TRAINED AI INFERENCE CORE ---
        vector<int64_t> input_shape = {1, 8, (int64_t)max_samps};
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, tx_buffer.data(), tx_buffer.size(), input_shape.data(), input_shape.size()
        );

        // Pass the raw text payload through the trained ONNX weights
        auto output_tensors = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
        float* dpd_out = output_tensors.front().GetTensorMutableData<float>();

        // Blast the pre-distorted data directly into the Linux Pipe
        outfile.write(reinterpret_cast<char*>(dpd_out), max_samps * 8 * sizeof(float));
        outfile.flush();
        block_count++;
    }

    outfile.close();
    cout << "[TX] Live Transmission Complete. Pushed " << block_count << " frames." << endl;
    return 0;
}
