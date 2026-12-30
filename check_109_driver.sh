#!/bin/sh
echo "=== tegra release ==="
cat /etc/nv_tegra_release 2>/dev/null | head -3
echo "=== device tree model ==="
cat /proc/device-tree/model 2>/dev/null
echo
echo "=== nvidia-smi ==="
nvidia-smi --query-gpu=driver_version,name --format=csv,noheader 2>/dev/null
echo "=== /proc/driver/nvidia/version ==="
cat /proc/driver/nvidia/version 2>/dev/null | head -3
echo "=== cuda-compat dir ==="
ls /zeekr_data/feature/cuda-compat-13.5/compat_orin/ 2>/dev/null | head
echo "=== libcuda symlink ==="
ls -la /zeekr_data/feature/cuda-compat-13.5/compat_orin/libcuda.so* 2>/dev/null
echo "=== R545/R550/etc version strings ==="
strings /zeekr_data/feature/cuda-compat-13.5/compat_orin/libcuda.so.1 2>/dev/null | grep -i 'R[0-9][0-9][0-9]\|branch\|version' | head -5
