#!/usr/bin/env bash
#
# deep_npu_diag.sh - Deep NPU / DSP / FastRPC diagnostic for Radxa Q6A (QCS6490)
#
# Usage:  bash ~/q6a_vision_setup/scripts/deep_npu_diag.sh
# Output: ~/q6a_vision_setup/logs/deep_npu_diag.txt
#

set -u

LOG_DIR="$HOME/q6a_vision_setup/logs"
LOG_FILE="$LOG_DIR/deep_npu_diag.txt"
mkdir -p "$LOG_DIR"

# Run everything and tee to log file
{
echo "=========================================="
echo " Q6A Deep NPU Diagnostic"
echo " $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "=========================================="
echo ""

# ---------- 1. System Info ----------
echo "=== 1. System Info ==="
echo "Hostname:  $(hostname)"
echo "Kernel:    $(uname -r)"
echo "OS:        $(cat /etc/os-release 2>/dev/null | grep PRETTY_NAME | cut -d= -f2 | tr -d '"')"
echo "Arch:      $(uname -m)"
echo "Uptime:    $(uptime -p 2>/dev/null || uptime)"
echo ""

# ---------- 2. FastRPC Devices ----------
echo "=== 2. FastRPC Devices (/dev/fastrpc*) ==="
if ls /dev/fastrpc* 1>/dev/null 2>&1; then
    ls -la /dev/fastrpc*
else
    echo "  [FAIL] No /dev/fastrpc* devices found!"
    echo "  -> FastRPC kernel module may not be loaded."
    echo "  -> Try: lsmod | grep fastrpc"
    echo "  -> Try: modprobe fastrpc (if module exists)"
fi
echo ""

# ---------- 3. DSP Libraries ----------
echo "=== 3. DSP Libraries (/usr/lib/dsp) ==="
if [ -d /usr/lib/dsp ]; then
    echo "  Directory exists."
    ls -la /usr/lib/dsp/ 2>/dev/null | head -30
    echo "  File count: $(ls /usr/lib/dsp/ 2>/dev/null | wc -l)"
else
    echo "  [FAIL] /usr/lib/dsp does not exist!"
    echo "  -> DSP library package may not be installed."
fi
echo ""

# Also check aarch64-linux-gnu path
echo "--- Related shared libraries ---"
ldconfig -p 2>/dev/null | grep -iE "cdsprpc|fastrpc|dsp|qnn|genie" || echo "  (none found in ldconfig)"
echo ""

# ---------- 4. Package Status: fastrpc ----------
echo "=== 4. Package Status: fastrpc ==="
for pkg in fastrpc fastrpc-test libcdsprpc1; do
    echo "--- apt-cache policy $pkg ---"
    apt-cache policy "$pkg" 2>/dev/null || echo "  apt-cache failed for $pkg"
    echo ""
done

# ---------- 5. Package Status: QNN / Genie SDK ----------
echo "=== 5. Package Status: QNN / Genie SDK ==="
for pkg in qcom-qnn-sdk-v68 qcom-genie-sdk-v68; do
    echo "--- apt-cache policy $pkg ---"
    apt-cache policy "$pkg" 2>/dev/null || echo "  apt-cache failed for $pkg"
    echo ""
done

# ---------- 6. Radxa APT Source ----------
echo "=== 6. Radxa APT Sources ==="
echo "--- /etc/apt/sources.list.d/ ---"
ls -la /etc/apt/sources.list.d/ 2>/dev/null
echo ""
echo "--- Files mentioning 'radxa' ---"
grep -ril "radxa" /etc/apt/sources.list.d/ 2>/dev/null || echo "  (no radxa source found)"
echo ""
echo "--- Content of radxa-related sources ---"
for f in /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
    [ -f "$f" ] || continue
    if grep -qi "radxa" "$f" 2>/dev/null; then
        echo "  >> $f"
        cat "$f"
        echo ""
    fi
done

# ---------- 7. Current Image Version ----------
echo "=== 7. Current Image Version ==="
echo "--- /etc/os-release ---"
cat /etc/os-release 2>/dev/null
echo ""
if [ -f /etc/radxa-release ]; then
    echo "--- /etc/radxa-release ---"
    cat /etc/radxa-release
    echo ""
fi
# Check for Radxa-specific version files
for f in /etc/version /etc/build /proc/version; do
    if [ -f "$f" ]; then
        echo "--- $f ---"
        cat "$f"
        echo ""
    fi
done

# ---------- 8. Kernel Modules ----------
echo "=== 8. Related Kernel Modules ==="
lsmod | grep -iE "fastrpc|adsp|cdsp|dsp|qcom|venus" || echo "  (none loaded)"
echo ""

# ---------- 9. Devices / Remoteproc ----------
echo "=== 9. Remoteproc / DSP Status ==="
if ls /sys/class/remoteproc/ 1>/dev/null 2>&1; then
    for rp in /sys/class/remoteproc/*/; do
        name=$(cat "$rp/name" 2>/dev/null || echo "?")
        state=$(cat "$rp/state" 2>/dev/null || echo "?")
        echo "  $(basename $rp): name=$name state=$state"
    done
else
    echo "  (no remoteproc devices)"
fi
echo ""

# ---------- 10. Environment Variables ----------
echo "=== 10. Relevant Environment Variables ==="
echo "  ADSP_LIBRARY_PATH=${ADSP_LIBRARY_PATH:-(not set)}"
echo "  LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-(not set)}"
echo "  DSP_RUNTIME_ROOT=${DSP_RUNTIME_ROOT:-(not set)}"
echo ""

# ---------- Summary ----------
echo "=========================================="
echo " Diagnostic Complete"
echo "=========================================="

} 2>&1 | tee "$LOG_FILE"

echo ""
echo "[INFO] Log saved to: $LOG_FILE"
