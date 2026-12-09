#!/bin/bash
# Measure this Mac for the Optimisation Software hardware library.
#
# One line in Terminal, nothing to install first:
#
#   curl -fsSL https://raw.githubusercontent.com/ClydeLartey97/AI-Data/main/optimisation-software/scripts/measure_mac.command | bash
#
# Takes about 25 minutes. Keep the Mac plugged in and other apps closed.
# Leaves one JSON file on the Desktop and removes everything else it used.
#
# Settings, put before "bash":   QUICK=1   speed tests only, a few minutes
#                                NO_POWER=1  skip the password and power readings
#                                NO_MODEL=1  skip the language-model download
#                                SUSTAINED_MINUTES=15  length of the long test
#
# Everything is inside main() so bash reads the whole file before running it.
# That keeps "curl ... | bash" safe.

main() {
set -u

RAW_COLLECTOR="https://raw.githubusercontent.com/ClydeLartey97/AI-Data/main/optimisation-software/scripts/measure_this_mac.py"
UV_INSTALLER="https://astral.sh/uv/0.12.9/install.sh"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
    echo "REJECTED: this only measures Apple-silicon Macs."
    return 2
fi
macos_major="$(sw_vers -productVersion | cut -d. -f1)"
if [ "$macos_major" -lt 14 ]; then
    echo "REJECTED: macOS 14 or newer is required by Apple's MLX library."
    return 2
fi

work_dir="$(mktemp -d "${TMPDIR:-/tmp}/measure-mac.XXXXXX")" || return 1
power_pid=""
keepalive_pid=""
cleanup() {
    if [ -n "$power_pid" ]; then sudo -n kill -INT "$power_pid" 2>/dev/null; fi
    if [ -n "$keepalive_pid" ]; then kill "$keepalive_pid" 2>/dev/null; fi
    rm -rf -- "$work_dir"
}
trap cleanup EXIT HUP INT TERM

script_dir="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd)"
if [ -n "$script_dir" ] && [ -f "$script_dir/measure_this_mac.py" ]; then
    collector="$script_dir/measure_this_mac.py"
else
    collector="$work_dir/measure_this_mac.py"
    echo "Downloading the measurement script..."
    curl -fsSL "$RAW_COLLECTOR" -o "$collector" || {
        echo "Could not download it. Check the internet connection and try again."
        return 1
    }
fi

echo "Preparing a temporary Python (nothing is installed on the Mac)..."
installer="$work_dir/install-uv.sh"
curl -fsSL "$UV_INSTALLER" -o "$installer" || {
    echo "Could not download the temporary Python. Check the internet connection."
    return 1
}
UV_UNMANAGED_INSTALL="$work_dir/uv-bin" sh "$installer" >/dev/null </dev/null || return 1
uv="$work_dir/uv-bin/uv"
[ -x "$uv" ] || { echo "The temporary Python could not be started."; return 1; }

export UV_CACHE_DIR="$work_dir/uv-cache"
export UV_PYTHON_INSTALL_DIR="$work_dir/python"
export UV_NO_PROGRESS=1
export UV_NO_CONFIG=1
export AI_ENERGY_BENCH_VENV="zero-setup-launcher"
# The model download goes in the temporary folder too, so it is removed after.
export HF_HOME="$work_dir/huggingface"
export HF_HUB_DISABLE_PROGRESS_BARS=1
desktop="$HOME/Desktop"

echo "Checking the Mac is quiet enough to measure..."
"$uv" run --no-project --python 3.12 --with psutil \
    "$collector" --check-only --output "$desktop" </dev/null
status=$?
if [ "$status" -ne 0 ]; then
    echo ""
    echo "Nothing was measured. Fix the issue above, then run the same command again."
    return "$status"
fi

args="--output $desktop --result-path-file $work_dir/result-path"
if [ "${QUICK:-0}" = "1" ]; then args="$args --quick"; fi
if [ "${NO_MODEL:-0}" = "1" ]; then args="$args --no-model"; fi
if [ -n "${SUSTAINED_MINUTES:-}" ]; then args="$args --sustained-minutes $SUSTAINED_MINUTES"; fi

power_log="$work_dir/power.txt"
if [ "${NO_POWER:-0}" != "1" ] && [ "${QUICK:-0}" != "1" ] && [ -x /usr/bin/powermetrics ]; then
    echo ""
    echo "Power readings use Apple's powermetrics tool, which needs your Mac password."
    echo "Press Ctrl-C at the prompt to skip power and keep the rest."
    if sudo -v </dev/tty; then
        sudo -n /usr/bin/powermetrics -i 1000 --samplers cpu_power,gpu_power \
            -o "$power_log" >/dev/null 2>&1 </dev/null &
        power_pid=$!
        # Keep the password valid until the end, so power can be stopped.
        ( while kill -0 $$ 2>/dev/null; do sudo -n true 2>/dev/null; sleep 50; done ) &
        keepalive_pid=$!
    else
        echo "Skipping power readings."
    fi
fi

echo ""
echo "Measuring. This takes about 25 minutes (a few with QUICK=1)."
echo "The first run downloads Apple's MLX library and a 1 GB test model."
# caffeinate stops the Mac sleeping while it runs.
# shellcheck disable=SC2086
caffeinate -i -s "$uv" run --no-project --python 3.12 --with psutil \
    --with 'mlx==0.32.2' --with 'mlx-lm==0.31.3' \
    "$collector" $args </dev/null
status=$?

if [ -n "$power_pid" ]; then
    sudo -n kill -INT "$power_pid" 2>/dev/null
    wait "$power_pid" 2>/dev/null
    power_pid=""
    if [ -s "$power_log" ] && [ -f "$work_dir/result-path" ]; then
        "$uv" run --no-project --python 3.12 "$collector" \
            --attach-power "$power_log" "$(cat "$work_dir/result-path")" </dev/null
    fi
fi

echo ""
if [ -f "$work_dir/result-path" ]; then
    echo "Done. Send back this file: $(cat "$work_dir/result-path")"
fi
echo "Temporary files removed."
return "$status"
}

main "$@"
