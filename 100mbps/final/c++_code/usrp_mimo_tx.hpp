#include <uhd/usrp/multi_usrp.hpp>
#include <uhd/utils/thread.hpp>
#include <uhd/utils/safe_main.hpp>
#include <iostream>
#include <vector>
#include <complex>

class USRP_MIMO_Transmitter {
private:
    uhd::usrp::multi_usrp::sptr usrp;
    uhd::tx_streamer::sptr tx_stream;
    uhd::tx_metadata_t md;

    size_t num_channels = 4;
    double sample_rate = 50e6;   // 50 MHz for Multi-Dressed States
    double center_freq = 433.92e6; // Target ISM Band (Adjust for NPL setup)
    double gain = 20.0;

public:
    USRP_MIMO_Transmitter(std::string device_args = "") {
        std::cout << "[UHD] Initializing USRP Hardware..." << std::endl;
        
        // 1. Connect to the SDR
        usrp = uhd::usrp::multi_usrp::make(device_args);

        // 2. Lock to Lab's Atomic Clock (Crucial for Rydberg Coherence)
        usrp->set_clock_source("external");
        usrp->set_time_source("external");

        // 3. Configure all 4 MIMO Antennas
        for (size_t chan = 0; chan < num_channels; chan++) {
            usrp->set_tx_rate(sample_rate, chan);
            usrp->set_tx_freq(center_freq, chan);
            usrp->set_tx_gain(gain, chan);
            usrp->set_tx_bandwidth(sample_rate, chan); // Open analog filters to 50 MHz
        }

        std::cout << "[UHD] USRP Tuned. Actual TX Rate: " 
                  << usrp->get_tx_rate() / 1e6 << " MSps" << std::endl;

        // 4. Setup the 4-Channel Streamer
        uhd::stream_args_t stream_args("fc32", "sc16"); // Float32 from CPU -> Int16 to Wire
        stream_args.channels = {0, 1, 2, 3}; // Map to TX ports 0, 1, 2, 3
        tx_stream = usrp->get_tx_stream(stream_args);

        // Metadata setup (Start of burst)
        md.has_time_spec = false;
        md.start_of_burst = true;
        md.end_of_burst = false;

        // Elevate Thread Priority for Real-Time Streaming
        uhd::set_thread_priority_safe();
    }

    // 5. The Hot-Loop Transmission Function
    // Takes the raw output from your ONNX AI and fires it out the antennas
    void transmit_ai_buffer(const std::vector<std::vector<std::complex<float>>>& ai_output_buffer, size_t num_samples) {
        
        // Convert the 2D vector array into an array of pointers for UHD
        std::vector<std::complex<float>*> buff_ptrs;
        for (size_t i = 0; i < num_channels; i++) {
            buff_ptrs.push_back((std::complex<float>*)&ai_output_buffer[i].front());
        }

        // Fire the matrix into the physical ether
        size_t num_tx_samps = tx_stream->send(buff_ptrs, num_samples, md);
        
        if (num_tx_samps < num_samples) {
            std::cerr << "[UHD WARNING] Buffer Underflow! Sent " 
                      << num_tx_samps << " / " << num_samples << " samples." << std::endl;
        }

        md.start_of_burst = false; // Turn off SOB flag after first packet
    }

    void shutdown() {
        // Send End of Burst to tell SDR to close the RF valves
        md.end_of_burst = true;
        tx_stream->send("", 0, md);
        std::cout << "[UHD] RF Transmission Safely Terminated." << std::endl;
    }
};
