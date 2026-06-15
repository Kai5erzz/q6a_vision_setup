#!/usr/bin/env bash
# Q6A NPU / FastRPC Deep Diagnostic
# Output: ~/q6a_vision_setup/logs/q6a_npu_diag.txt

set -uo pipefail
LOG=~/q6a_vision_setup/logs/q6a_npu_diag.txt
mkdir -p "$(dirname "$LOG")"

{
echo "=========================================="
echo " Q6A NPU Deep Diagnostic"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

echo "=== 1. System Info ==="
echo "--- date ---"
date
echo "--- uname -a ---"
uname -a
echo "--- /etc/os-release ---"
cat /etc/os-release 2>/dev/null || echo "(not found)"
echo "--- python3 --version ---"
python3 --version 2>&1 || echo "python3 not found"
echo "--- dpkg --print-architecture ---"
dpkg --print-architecture 2>&1 || echo "dpkg not found"
echo ""

echo "=== 2. Radxa APT Sources ==="
echo "--- grep radxa in sources ---"
grep -R "radxa" /etc/apt/sources.list /etc/apt/sources.list.d/ 2>/dev/null || echo "(no radxa source found)"
echo ""
echo "--- apt-cache policy fastrpc ---"
apt-cache policy fastrpc 2>&1 || echo "apt-cache failed"
echo "--- apt-cache policy fastrpc-test ---"
apt-cache policy fastrpc-test 2>&1 || echo "apt-cache failed"
echo "--- apt-cache policy libcdsprpc1 ---"
apt-cache policy libcdsprpc1 2>&1 || echo "apt-cache failed"
echo ""
echo "--- apt-cache policy qcom-qnn-sdk-v68 ---"
apt-cache policy qcom-qnn-sdk-v68 2>&1 || echo "apt-cache failed"
echo "--- apt-cache policy qcom-genie-sdk-v68 ---"
apt-cache policy qcom-genie-sdk-v68 2>&1 || echo "apt-cache failed"
echo ""
echo "--- apt-cache search fastrpc ---"
apt-cache search fastrpc 2>&1 || true
echo "--- apt-cache search qcom-qnn ---"
apt-cache search qcom-qnn 2>&1 || true
echo "--- apt-cache search qcom-genie ---"
apt-cache search qcom-genie 2>&1 || true
echo "--- apt-cache search qairt ---"
apt-cache search qairt 2>&1 || true
echo ""

echo "=== 3. FastRPC Device Nodes ==="
echo "--- /dev/fastrpc* ---"
ls -l /dev/fastrpc* 2>/dev/null || echo "(no /dev/fastrpc* found)"
echo ""
echo "--- /usr/lib/dsp ---"
ls -l /usr/lib/dsp 2>/dev/null || echo "(no /usr/lib/dsp found)"
echo "--- find /usr/lib/dsp ---"
find /usr/lib/dsp -maxdepth 2 -type f 2>/dev/null | head -50 || echo "(not found)"
echo ""

echo "=== 4. Kernel & Remoteproc ==="
echo "--- lsmod fastrpc/adsp/cdsp/qcom ---"
lsmod | grep -Ei "fastrpc|adsp|cdsp|qcom" 2>/dev/null || echo "(no matching modules)"
echo ""
echo "--- remoteproc states ---"
find /sys/class/remoteproc -maxdepth 2 -type f -name state -print -exec cat {} \; 2>/dev/null || echo "(no remoteproc found)"
echo ""
echo "--- dmesg fastrpc/cdsp/adsp/q6/hexagon/remoteproc (last 200 lines) ---"
dmesg 2>/dev/null | grep -Ei "fastrpc|cdsp|adsp|q6|hexagon|remoteproc" | tail -200 || echo "(dmesg not available or no matches)"
echo ""

echo "=== 5. Installed Packages ==="
echo "--- dpkg -l fastrpc/cdsprpc/qcom/qnn/genie/qairt ---"
dpkg -l 2>/dev/null | grep -Ei "fastrpc|cdsprpc|qcom|qnn|genie|qairt" || echo "(no matching packages installed)"
echo ""

echo "=== 6. Environment Variables ==="
echo "ADSP_LIBRARY_PATH=${ADSP_LIBRARY_PATH:-(not set)}"
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-(not set)}"
echo "DSP_RUNTIME_ROOT=${DSP_RUNTIME_ROOT:-(not set)}"
echo "PRODUCT_SOC=${PRODUCT_SOC:-(not set)}"
echo ""

echo "=========================================="
echo " Diagnostic Complete"
echo "=========================================="
} 2>&1 | tee "$LOG"

echo ""
echo "[INFO] Log saved to: $LOG"
