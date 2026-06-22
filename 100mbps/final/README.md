# Rydberg Wideband SDR Suite: Execution Guide

This codebase provides a complete Digital Signal Processing (DSP) and Machine Learning pipeline designed to interface high-bandwidth Software-Defined Radios (SDRs) with quantum Rydberg vapor cell sensors. 

Because Rydberg atoms natively exhibit a narrow Electromagnetically Induced Transparency (EIT) linewidth (~5 MHz), broadcasting wideband SDR signals through them results in severe frequency-selective fading and Inter-Symbol Interference (ISI). This suite utilizes a **Hamiltonian-Informed Deep Neural Network (HI-DPD)** to digitally pre-distort the waveform, allowing massive bandwidths (100+ Mbps) to squeeze through the quantum bottleneck without losing SI-traceability or data integrity.

---

## ⚙️ Prerequisites & Installation

To run this pipeline locally, ensure you have Python 3.8+ installed along with the following scientific libraries:

```bash
pip install numpy torch scipy matplotlib
```

---

## 🚀 Execution Flow (Local Simulation)

The pipeline is split into three decoupled scripts. They must be executed in the following sequential order:

### Step 1: Generate the Wideband Payload
**Run:** `python rydberg_wideband_tx.py`
* **What it does:** Generates a 256-subcarrier wideband OFDM signal mapped to a 16-QAM constellation. It adds an extended Cyclic Prefix (CP) to protect against atomic transient lag and normalizes the power.
* **Output:** Generates `sdr_wideband_tx.iq`, a quantized Int8 binary file formatted for standard SDRs/AWGs.

### Step 2: Train the AI & Apply Pre-Distortion
**Run:** `python rydberg_hi_dpd_adapter.py`
* **What it does:** 1. Mathematically models the ~5 MHz atomic EIT bottleneck and Stark shift saturation.
  2. Trains a Temporal Convolutional Network (1D-CNN) using a physics-informed loss function to learn the inverse of the atomic degradation.
  3. Loads the raw `sdr_wideband_tx.iq` payload and passes it through the trained AI to warp the waveform.
* **Output:** Generates `sdr_wideband_tx_dpd.iq`, the AI-corrected binary payload.

### Step 3: Receiver Simulation & Visual Validation
**Run:** `python rydberg_wideband_rx.py`
* **What it does:** Simulates the physical hardware reception loop. It passes both the raw and the AI-corrected `.iq` files through the simulated EIT vapor cell to decode the OFDM grids.
* **Output:** Generates `rydberg_wideband_validation.png`, a visual proof demonstrating the constellation collapse of the raw signal versus the perfectly recovered 16-QAM grid of the HI-DPD signal.

---

## 🚀 Phase 2: Live Hardware Streaming (ZeroMQ)

For final deployment on the optical table, generating static `.iq` files limits the system to batch-testing. To achieve continuous, real-time 100+ Mbps telecommunications (e.g., live video transfer), this suite includes a ZeroMQ (ZMQ) streaming architecture.

**Execution:**
Run `python rydberg_realtime_modem.py`

**Hardware Integration (National Instruments / USRP):**
The Python script acts as a high-speed ZMQ Publisher, processing live data through the AI in microseconds and pushing it to `tcp://127.0.0.1:5555`. 

To broadcast this via the NI hardware, configure your baseband driver as follows:
* **If using GNU Radio:** Add a `ZMQ PULL Source` block pointing to `tcp://127.0.0.1:5555`. Connect the output directly to the `UHD: USRP Sink` block.
* **If using LabVIEW:** Use the LabVIEW ZeroMQ bindings to read the byte array from port 5555, cast it to complex waveforms, and stream it to the `NI-USRP Write Tx Data` VI.

---

## 📡 Physical Hardware Deployment Guide

When transitioning from the local simulation to physical optical tables:

1. **Transmitter (Tx):** Load the `sdr_wideband_tx_dpd.iq` file directly into your SDR or Arbitrary Waveform Generator (e.g., NI PXIe/USRP). Set your sample rate to match the intended wideband spectrum.
2. **The Sensor:** Broadcast the RF signal at the Rubidium vapor cell. Keep the coupling laser (Ω_c) at standard metrological power limits (do not artificially power-broaden the atom).
3. **Receiver (Rx):** Capture the optical transmission via a high-speed Avalanche Photodiode (APD) and digitize the baseband signal.
4. **Decoding:** Modify the input directory of `rydberg_wideband_rx.py` to read the newly digitized `.iq` file from your lab hardware rather than the local simulation file.
