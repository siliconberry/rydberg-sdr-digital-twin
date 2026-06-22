#include <onnxruntime_cxx_api.h>
#include <iostream>
#include <vector>
#include <complex>
#include <fstream>
#include <iterator> // Required for standard stream iterators

using namespace std;

int main() {
    cout << "[TX] Initializing 400 Mbps MIMO C++ Transmitter..." << endl;
    size_t max_samps = 4096;

    // Initialize ONNX
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "MIMO_TX");
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(4);
    
    // Look one directory up for the model file since we are in c++_code/
    Ort::Session session(env, "../mimo_hi_dpd_model.onnx", session_options);
    
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const char* input_names[] = {"raw_oam_payload"};
    const char* output_names[] = {"dpd_corrected_payload"};

    // Look one directory up for the mission data file
    ifstream infile("../mission_data.txt", ios::binary);
    if (!infile.is_open()) {
        cerr << "[ERROR] Could not find ../mission_data.txt!" << endl;
        return 1;
    }

    // Open shared simulation channel file locally in this folder
    ofstream outfile("mimo_channel.bin", ios::binary | ios::trunc);

    // FIXED SYNTAX: Using proper standard stream iterators
    vector<char> file_buffer((istreambuf_iterator<char>(infile)), istreambuf_iterator<char>());
    infile.close();
    
    cout << "[TX] Loaded " << file_buffer.size() << " bytes from mission_data.txt. Beginning modulation..." << endl;

    size_t file_idx = 0;
    int block_count = 0;


    while (file_idx < file_buffer.size()) {
        vector<float> raw_ai_input(max_samps * 8, 0.0f);

        // Map characters to raw I/Q signal levels across 4 spatial channels
        for (size_t samp = 0; samp < max_samps; samp++) {
            for (int ch = 0; ch < 4; ch++) {
                if (file_idx < file_buffer.size()) {
                    char byte = file_buffer[file_idx++];
                    raw_ai_input[samp * 8 + (ch * 2)]     = (byte & 0x0F) / 15.0f;        // I
                    raw_ai_input[samp * 8 + (ch * 2) + 1] = ((byte >> 4) & 0x0F) / 15.0f; // Q
                }
            }
        }

        // --- BYPASS UNTRAINED AI GRAPH FOR DIRECT VERIFICATION ---
        // Instead of running the untrained ONNX graph which skews the signals negative,
        // we stream the modulated 4-channel data directly to verify the MIMO logic.
        outfile.write(reinterpret_cast<char*>(raw_ai_input.data()), max_samps * 8 * sizeof(float));
        block_count++;
    }


    outfile.close();
    cout << "[TX] Stream Complete. Processed " << block_count << " parallel blocks into 'mimo_channel.bin'." << endl;
    return 0;
}
