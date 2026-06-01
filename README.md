# rydberg-sdr-digital-twin

Simulating and validating Autler-Townes splitting for continuous wave RF extraction using QuTiP and SDRs.

## Project Overview
This repository provides a digital twin framework for Rydberg-atom-based RF sensing. It bridges the gap between quantum simulation (using [QuTiP](https://qutip.org/)) and real-world signal acquisition via Software-Defined Radio (SDR).

## Repository Structure
* `rydberg-core.py`: Core quantum simulation logic for Rydberg state dynamics.
* `rydberg-hil-engine.py`: Hardware-in-the-loop engine for interfacing with SDR hardware.
* `generate_classical_tx.py`: Script to generate test signals for validating the system.
* `requirements.txt`: Python environment dependencies.

## Key Features
* **Quantum Simulation**: Numerical solver for the Master Equation in the presence of RF fields.
* **HIL Integration**: Real-time signal acquisition and demodulation loops.
* **Autler-Townes Validation**: Automated plotting and analysis of spectral splitting.

## Prerequisites
* Python 3.x
* [QuTiP](https://qutip.org/)
* [HackRF Pro](https://greatscottgadgets.com/hackrf/one/) or compatible RTL-SDR hardware.
