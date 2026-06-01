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

```text
[ Baseband Message ] -> [ AM Modulator ] -> [ HackRF Pro (Tx) ]
                                                   |
                                            (Microwave RF Field)
                                                   v
                                     [ 4-Level Rubidium EIT Cell ]
                                                   |
                                            (Optical Readout)
                                                   v
[ Python DSP Envelope Demodulator ] <- [ RTL-SDR / Oscilloscope ]
