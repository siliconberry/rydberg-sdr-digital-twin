#!/bin/bash

# ==============================================================================
# NPL Lab 10GbE UHD Tuning Script for 1.2 Gbps Rydberg Stream
# Author: Rajesh T.
# Description: Bypasses standard Ubuntu limits to allow 50 MSps SDR streaming.
# ==============================================================================

# 1. Enforce Root Privileges
if [ "$EUID" -ne 0 ]; then
  echo "[ERROR] This script modifies kernel parameters. Please run with sudo."
  exit 1
fi

# 2. Check for Network Interface Argument
if [ -z "$1" ]; then
  echo "Usage: sudo ./npl_tune.sh <network_interface>"
  echo "Example: sudo ./npl_tune.sh enp3s0f1"
  echo "Tip: Run 'ip a' to find the 10GbE interface name connected to the USRP."
  exit 1
fi

INTERFACE=$1

echo "=================================================="
echo " Initiating NPL Lab Linux Tuning for 1.2 Gbps Link"
echo " Target 10GbE Interface: $INTERFACE"
echo "=================================================="

# 3. Network Socket Buffers (UHD 10GbE Maximums)
echo "[1/4] Expanding Linux Kernel Socket Buffers to 33MB..."
sysctl -w net.core.rmem_max=33554432
sysctl -w net.core.wmem_max=33554432
sysctl -w net.core.rmem_default=33554432
sysctl -w net.core.wmem_default=33554432

# 4. Jumbo Frames (Critical for 50 MSps)
echo "[2/4] Enabling Jumbo Frames (MTU 9000) on $INTERFACE..."
ip link set dev $INTERFACE mtu 9000
if [ $? -eq 0 ]; then
    echo " -> MTU successfully set to 9000."
else
    echo " -> [WARNING] Failed to set MTU. Check if the interface name is correct."
fi

# 5. Ethernet Ring Buffers (Prevents UHD 'U' underflow errors)
echo "[3/4] Maximizing Hardware Ethernet Ring Buffers..."
ethtool -G $INTERFACE rx 4096 tx 4096 2>/dev/null
if [ $? -eq 0 ]; then
    echo " -> Ring buffers maximized to 4096."
else
    echo " -> [WARNING] ethtool failed or not supported on this NIC. Continuing."
fi

# 6. CPU Governor Tuning
echo "[4/4] Locking CPU to Maximum Performance Mode..."
if command -v cpupower &> /dev/null; then
    cpupower frequency-set -g performance > /dev/null
    echo " -> CPU locked via cpupower."
elif command -v cpufreq-set &> /dev/null; then
    cpufreq-set -r -g performance
    echo " -> CPU locked via cpufreq-set."
else
    echo " -> [WARNING] CPU tuning tools not found. (Install 'linux-tools-common' if latency spikes)."
fi

echo "=================================================="
echo " [SUCCESS] System is prepped for 50 MSps UHD streaming."
echo "=================================================="
