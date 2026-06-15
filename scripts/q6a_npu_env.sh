#!/usr/bin/env bash
# Q6A NPU Environment Variables
export PRODUCT_SOC=6490
export DSP_ARCH=68
export ADSP_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}
