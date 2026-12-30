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

## Any Windows PC with an NVIDIA GPU

The normal NVIDIA display driver must already be installed; `nvidia-smi` comes
with it. No CUDA toolkit, Python or administrator rights are needed. Open
PowerShell and paste this as one line:

```powershell
irm https://raw.githubusercontent.com/ClydeLartey97/AI-Data/main/optimisation-software/scripts/measure_pc.ps1 | iex
```

It takes about 35 minutes after a download of about 3 GB (PyTorch for the
installed driver) and 3.4 GB (the model). Leave the PC plugged in; it will
not sleep while measuring. It runs the same steps as the Mac: three separate
runs of the speed tests and the model test, then 15 minutes at full load.
The model is `Qwen/Qwen3-1.7B` in fp16 through Hugging Face transformers,
because the Mac's 4-bit MLX build does not run on NVIDIA. Prefill and decode
rates are therefore not directly comparable between the two.

Board power, temperature and GPU clock are read from `nvidia-smi` once a
second for the whole measurement. Board power is the card only. It leaves out
the CPU, RAM, fans and power-supply losses, so it must not be presented as
the wall-socket draw. The CPU gets one short matrix-multiply test for the
record; it is not part of the acceptance rule.

Settings, set in the same window before the line above:

- `$env:QUICK = "1"`: speed tests only, one run, a few minutes.
- `$env:NO_MODEL = "1"`: leave out the model test and its download.
- `$env:SUSTAINED_MINUTES = "5"`: a shorter long test.

On Linux, run `scripts/measure_this_pc.py` from an environment with `torch`,
`transformers` and `psutil`.

If the PC has no NVIDIA driver, the launcher writes a small
`measurement-windows-inventory-<time>.json` from Windows' own hardware list
instead. That file is not benchmark evidence, but it identifies the GPU so the
right measurement path can be added.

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

## How much an NVIDIA GPU slows down at lower power

The planner's figures for this are estimates from published studies. To measure
them on a GPU, on Linux with PyTorch installed:

```bash
sudo python3 scripts/measure_power_limits.py
```

It trains a small model on made-up text at 100%, 85%, 70%, 60% and 50% of the power
limit, for about 15 minutes in all, and compares the speeds with the planner's.
Nothing is downloaded, and the limit is put back at the end. Setting the limit
needs administrator rights on the machine itself, which most rented containers do
not give, so use a virtual machine or a whole server.

This has only been tried against a pretend GPU. The result is not read by the app
yet. A measured curve goes in `CURVES` in `core/power_modes.py`.
