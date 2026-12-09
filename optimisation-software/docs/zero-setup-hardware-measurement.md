# Zero-setup hardware measurement

These launchers collect an empirical hardware anchor without requiring Python,
Xcode, Homebrew, Visual Studio or a CUDA toolkit. They use a temporary runtime,
delete it when finished, and leave one JSON result on the Desktop.

## Before either run

1. Restart the machine if it has been heavily used.
2. Connect it to mains power and give it five minutes to cool.
3. Quit browsers, games, video tools, model runners and other applications.
4. Keep the terminal open until the launcher says it has finished.

The collector checks free memory, swap, CPU load and thermal conditions. The
NVIDIA version also checks GPU load, temperature and other CUDA processes. A
failed check exits before downloading the large GPU library. A completed run
is rejected if its three repeats differ by more than 5%.

## Any Apple-silicon Mac

Open Terminal and paste this as one line:

```sh
curl -fsSL https://raw.githubusercontent.com/ClydeLartey97/AI-Data/main/optimisation-software/scripts/measure_mac.command | bash
```

It takes about 25 minutes and asks once for the Mac's password, which Apple's
`powermetrics` tool needs for power readings. Press Ctrl-C at that prompt to
skip power; the rest still runs. Leave the Mac plugged in. It will not sleep
while measuring.

What it does:

1. Three separate runs. Each times matrix multiply, memory bandwidth and
   one-token matrix-vector work three times, then times a small language model
   (Qwen3 1.7B, 4-bit, a 1 GB download) reading prompts of 128, 512 and 2,048
   tokens and writing 128 tokens.
2. A 15-minute test at full load, to find the rate the chip holds once hot.
3. Average power for each step, if the password was given.

The result is named `measurement-apple-<chip>-<time>.json`. Send back the
JSON file, not a screenshot. It records the GPU core count, because an M1 Max
ships with 24 or 32 GPU cores; the run is refused if macOS does not report it.

Settings go before `bash`, for example `... | QUICK=1 bash`:

- `QUICK=1` speed tests only, one run, a few minutes, no password.
- `NO_POWER=1` skip the password and power readings.
- `NO_MODEL=1` skip the language-model download.
- `SUSTAINED_MINUTES=30` a longer test once hot.

Power comes from Apple's own estimate for the CPU, GPU and Neural Engine. It
leaves out memory, storage, fans and power-supply losses, so it is good for
comparing work on one Mac but not for comparing energy between machines. A
plug-in wall meter gives the figure that matters for electricity cost.

## NVIDIA Dell

The normal NVIDIA display driver must already be installed; `nvidia-smi` comes
with that driver. No separate CUDA toolkit is needed. Open PowerShell and paste
this as one line:

```powershell
$s="$env:USERPROFILE\Desktop\measure_dell.ps1"; Invoke-WebRequest -UseBasicParsing https://raw.githubusercontent.com/ClydeLartey97/AI-Data/main/optimisation-software/scripts/measure_dell.ps1 -OutFile $s; powershell.exe -NoProfile -ExecutionPolicy Bypass -File $s
```

The result is named for the detected NVIDIA card. It includes measured GPU
compute, memory throughput and `nvidia-smi` board power. Board power excludes
the CPU, RAM, fans and power-supply losses, so it must not be presented as the
facility or wall-socket draw.

If the Dell does not have a usable NVIDIA driver, the launcher still writes a
small `measurement-windows-inventory-<time>.json` using Windows' own hardware
inventory. That file is rejected as benchmark evidence, but identifies the GPU
without requiring any coding tools so the correct AMD, Intel or driver path can
be added rather than guessed.

## Reading the result

- `status: "accepted"` means the microbenchmark passed the preflight and
  repeatability gates and can be reviewed for calibration.
- `status: "rejected"` is diagnostic only. Follow the listed blockers and run
  the launcher again; never add a rejected result to the hardware catalogue.
- A single machine measurement is a hardware anchor, not proof of savings at
  data-centre scale. Fleet telemetry, job progress/SLA data, electricity
  signals and facility meters are still required for an operator pilot.

## Importing a returned result

From the project folder, import an accepted file with:

```sh
~/venvs/national-grid/bin/python scripts/import_hardware_measurement.py ~/Desktop/measurement-apple-m1-max-YYYYMMDD-HHMMSS.json
```

The importer refuses rejected or malformed files and appends accepted runs to
the existing baseline history. Three separate accepted runs with the same
device and software-stack fingerprint are required before the product
establishes a reproduced hardware ceiling. A full Mac measurement contains
three separate runs, each in its own process, so one file is enough. The
three repeats inside each run are the stability check; they do not count as
separate runs. The same file cannot be imported more than once.
