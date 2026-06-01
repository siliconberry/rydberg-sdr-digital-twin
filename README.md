# Rydberg SDR Digital Twin: Hardware-in-the-Loop Baseband Architecture

![Status](https://img.shields.io/badge/Status-Active_Research-blue)
![Python](https://img.shields.io/badge/Python-3.14-green)
![License](https://img.shields.io/badge/License-MIT-orange)

## Overview
This repository contains a **Quantum-Classical Hardware-in-the-Loop (HIL) Digital Twin** designed to bridge the gap between atomic physics and standard telecommunications engineering. 

The software architecture interfaces Software-Defined Radio (SDR) baseband processing pipelines directly with **Rubidium (Rb) Rydberg Atomic Receivers**. By utilizing Electromagnetically Induced Transparency (EIT) and Autler-Townes splitting, this pipeline allows for the direct extraction and DSP-driven demodulation of complex RF waveforms (AM/OFDM/PSK) from the optical readout of a vapor cell.

### Key Features
* **QuTiP Quantum Master Equation Solver:** Generates high-fidelity simulation heatmaps of the 4-level atomic Hamiltonian.
* **HIL Data Ingestion Engine:** Dynamically toggles between offline simulated quantum data and live physical `float32`/`uint8` data streaming from SDRs or oscilloscopes.
* **Dynamic CLI Execution:** Fully parameterized via `argparse` for rapid, on-the-fly adjustments in active laboratory environments.
* **Classical RF Validation:** Includes transmission synthesis tools for classical over-the-air baseband validation prior to quantum laboratory deployment.

---

## System Architecture

The testing protocol operates in two primary modes: 
1. **Simulation / Control Mode (Over-the-Air):** Validating the DSP architecture using a TCXO-stabilized HackRF Pro and an RTL-SDR.
2. **Quantum Deployment Mode:** Replacing the SDR receiver and air gap with a physical Rubidium vapor cell, 480nm/780nm lasers, and a transimpedance-amplified photodiode.

    [ Baseband Message ] -> [ AM Modulator ] -> [ HackRF Pro (Tx) ]
                                                       |
                                                (Microwave RF Field)
                                                       v
                                         [ 4-Level Rubidium EIT Cell ]
                                                       |
                                                (Optical Readout)
                                                       v
    [ Python DSP Envelope Demodulator ] <- [ RTL-SDR / Oscilloscope ]

---

## Validation Results

### 1. Quantum Hamiltonian Sweep (Autler-Townes Splitting)
The digital twin calculates the steady-state excited population ($\rho_{ee}$) to map the optical transparency window as RF power and probe detuning vary.
<p align="center">
  <img src="rydberg_heatmap_pro.png" width="700" alt="Autler-Townes Heatmap">
</p>

### 2. Classical Hardware-in-the-Loop Validation
Over-the-air capture and software DSP envelope demodulation of a 10 kHz AM baseband signal using the HIL Engine (tested via HackRF Pro and RTL-SDR).
<p align="center">
  <img src="hil_demod_output.png" width="700" alt="DSP Demodulation Output">
</p>

---

## Repository Structure

* `rydberg-core.py`: The object-oriented digital twin. Handles Hilbert space generation, decay operators, and high-performance 2D matrix sweeps.
* `rydberg-hil-engine.py`: The physical deployment script. Ingests raw binary IQ files, runs the DSP extraction pipeline, and provides a simulated QuTiP fallback.
* `generate_classical_tx.py`: Synthesizes raw 8-bit interleaved IQ binary files for HackRF baseband modulation testing.
* `requirements.txt`: Python package dependencies.
* `.gitignore`: Prevents massive binary `.iq` files from bloating the repository.
* `LICENSE`: MIT Open Source License.

## Prerequisites

### Software Dependencies
To run this environment locally, you need an x86_64 Linux environment (Ubuntu 24.04 recommended) with the following dependencies:
    
    # Core SDR hardware drivers
    sudo apt install hackrf rtl-sdr gnuradio
    
    # Python data science and quantum modules
    pip install -r requirements.txt


### Physical Laboratory Hardware Constraints
If deploying this code in a physical physics laboratory, ensure the following hardware boundaries are respected:
* **SMA DC Block:** **CRITICAL.** Must be placed inline with the RTL-SDR receiver to block DC offsets from photodiode transimpedance amplifiers. Failure to block DC will destroy the SDR frontend.
* **SMA Attenuators (10dB/20dB):** Required to prevent ADC saturation and clipping.
* **SMA-to-BNC Adapters:** Required to interface SDR equipment with standard laboratory oscilloscopes and photodiodes.
* **Transition Frequencies:** The HackRF Pro Tx is physically limited to a 6 GHz ceiling (ideal for $n=55$ to $n=65$ states).

---

## Usage: Classical Control Test via CLI

**1. Generate the Baseband RF File:**
*(Generates a 10-second, 10 kHz tone at 2 MSps)*
    
    python3 generate_classical_tx.py --message_freq 10000 --duration 10

**2. Broadcast via HackRF (Continuous):**
*(Note: IF Gain is reduced to 20, and Amp is disabled to prevent receiver saturation).*
    
    hackrf_transfer -t classical_test_tone.iq -f 433000000 -s 2000000 -x 20 -R


**3. Capture via RTL-SDR:**
*(Note: Gain is manually locked to 10 dB to prevent AGC pumping).*
    
    rtl_sdr -f 433000000 -s 2000000 -g 10 -n 6000000 live_photodiode_stream.iq


**4. Run HIL Engine to Demodulate:**
    
    python3 rydberg-hil-engine.py -i live_photodiode_stream.iq -t uint8 -s 2000000


---

## Investigator
**Rajesh Thulasi** Research Scholar, Dept. of Computer Science and Engineering  
Hindustan Institute of Technology and Science (HITS)  
Chennai, India
