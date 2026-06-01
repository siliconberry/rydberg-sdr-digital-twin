# Rydberg SDR Digital Twin: Hardware-in-the-Loop Baseband Architecture

![Status](https://img.shields.io/badge/Status-Active_Research-blue)
![Python](https://img.shields.io/badge/Python-3.14-green)
![License](https://img.shields.io/badge/License-MIT-orange)

## Overview

This repository implements a Quantum–Classical Hardware-in-the-Loop (HIL) digital twin that connects atomic physics models with classical SDR baseband processing. It extracts RF information from the optical readout of a Rubidium Rydberg vapor cell using EIT and Autler–Townes effects and performs DSP demodulation (AM/OFDM/PSK) in software.

## Key Features

- QuTiP-based quantum master-equation solver for 4-level atomic simulations.
- HIL ingestion engine: switch between simulated quantum data and live SDR/oscilloscope streams (`float32`/`uint8`).
- CLI-driven parameters via `argparse` for lab experimentation.
- Classical TX synthesis tools for over-the-air validation.

---

## System Architecture

The system supports two primary modes:

1. Simulation / Control (Over-the-Air): validate DSP using a TCXO-stabilized HackRF Pro and RTL-SDR.
2. Quantum Deployment: replace the SDR input with a Rubidium vapor cell, lasers (480/780 nm), and a transimpedance photodiode.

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
```

## Validation Results

- Quantum Hamiltonian Sweep (Autler–Townes splitting): computes steady-state excited population (ρ_ee) across RF power and probe detuning to map the transparency window.
- Classical HIL Validation: over-the-air capture and DSP envelope demodulation of a 10 kHz AM baseband signal (tested with HackRF Pro and RTL-SDR).

## Repository Structure

- rydberg-core.py — core digital twin (Hilbert space, decay operators, matrix sweeps).
- rydberg-hil-engine.py — HIL ingestion and DSP deployment script (IQ ingestion, extraction pipeline, QuTiP fallback).
- generate_classical_tx.py — synthesizes 8-bit interleaved IQ files for HackRF testing.
- requirements.txt — Python dependencies.
- .gitignore — excludes large IQ binaries.
- LICENSE — MIT License.

## Prerequisites

Recommended: x86_64 Linux (Ubuntu 24.04+).

Install SDR drivers and tools:

```bash
sudo apt update && sudo apt install --yes hackrf rtl-sdr gnuradio
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

## Physical Laboratory Hardware Notes (CRITICAL)

- HackRF TX frequency ceiling: ~6 GHz (suitable for Rydberg n ≈ 55–65 transitions).

## Usage — Classical Control Test (CLI)

1. Generate the baseband IQ file (10 s, 10 kHz tone at 2 MSps):

```bash
python3 generate_classical_tx.py --message_freq 10000 --duration 10
```

2. Broadcast via HackRF (continuous):

```bash
# Note: set IF gain to limit receiver saturation
hackrf_transfer -t classical_test_tone.iq -f 433000000 -s 2000000 -x 20 -R
```

3. Capture via RTL-SDR:

```bash
# Lock manual gain to avoid AGC pumping
rtl_sdr -f 433000000 -s 2000000 -g 10 -n 6000000 live_photodiode_stream.iq
```

4. Run the HIL engine to demodulate:

```bash
python3 rydberg-hil-engine.py -i live_photodiode_stream.iq -t uint8 -s 2000000
```

## Contact / Investigator

Rajesh Thulasi,Research Scholar, Dept. of Computer Science and Engineering
Hindustan Institute of Technology and Science (HITS), Chennai, India

---

If any section needs additional detail or lab-safety wording, specify which part to expand and it will be updated.
