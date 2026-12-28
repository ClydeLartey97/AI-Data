# Optimisation Software

Cuts the electricity bill of AI work. It splits each job into sections, then chooses how much power each section gets and when it runs. Heavy sections go in cheap hours. Light sections fill the dear ones with their power turned down. The job still meets its deadline.

It handles seven workload types: AI training, AI inference, 3D rendering and video, HPC simulation, ETL, general batch, and a custom type.

The same decisions help a site whose limit is its grid connection: less power per job leaves room for more jobs. A controller can carry decisions out on a Slurm or Kubernetes cluster, but works on whole jobs so far, not sections. The software combines measured hardware performance, electricity price and carbon data from five markets, on-site generation forecasts and half-hourly facility power limits into one placement decision that can be checked by hand.

The basic idea: electricity is cheapest when supply is plentiful, so price is a usable signal for generation strength, and the heaviest work should run where and when generation is strongest. A data centre connected to a solar plant should run its biggest job around midday.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install .
.venv/bin/optimisation-software          # http://localhost:8765
```

The only dependencies are `numpy`, `pandas`, `requests` and `psutil`. All five markets work straight away and none needs an API key.

Apple Silicon benchmarking is optional (`pip install '.[apple]'`, which installs MLX). It is only needed to produce new `MEASURED` hardware profiles.

A devcontainer is included for Codespaces. It leaves out MLX because MLX has no Linux wheels.

## Results

### Choosing power and time for each section

Electricity cost saved against starting at once at full power, over 415 days of real GB prices (July 2025 to December 2026):

| 8-hour job, 24 hours to finish | Move the whole job | Time each section | Choose power and time |
|---|---|---|---|
| Training | 16.3% | 17.9% | 24.7% |
| Inference | 16.3% | 19.2% | 34.6% |
| Data processing | 16.3% | 19.8% | 30.8% |

Training used 8.2% less energy and ran for 17% longer. Each job is cut into as many sections as it supports, but most of the saving is there by about eight, because the estimated profiles hold steady for most of a run. Prices are known in advance here, which flatters the result. How power varies inside a job and how much a power limit slows it are estimates, not measurements. The value of the accelerators' time is not counted. Run it with `python scripts/replay_section_power.py`.

### More work under a power limit

Many sites have more accelerators than power. This replay takes job arrivals and sizes from Microsoft's Philly trace and runs them on 256 accelerators with a site limit below what they could draw. Each scheduler sees the same jobs for 16 days, averaged over three samples.

At 70% of full power, with demand at 80% of what the site could do unrestricted:

| Scheduler | Work done | Average time to finish |
|---|---:|---:|
| Full power, first come first served with backfill | baseline | 25.5 h |
| Every accelerator held at 85% power | +5.1% | 16.3 h |
| Every accelerator held at 70% power | +7.3% | 11.5 h |
| Every accelerator held at 60% power | +7.2% | 9.6 h |
| **This scheduler** | **+9.9%** | **7.4 h** |

It did as much or more work than every other scheduler in all 13 settings tried. The gain over full power ran from 0.1% (plenty of power) to 32.4% (half the jobs limited by memory speed). Against the best fixed limit, chosen afterwards, it was 0 to 2.7%.

Waiting for cheap power is a poor substitute. With half the jobs allowed to wait up to a day, it did 1.5% less work than full power for the same electricity cost per unit of work.

The job arrivals are real. The effect of a power limit on speed is estimated from published studies, and servers and network placement are not modelled. Run it with `python -m core.cluster_replay`.

### The cost of waiting

Moving a job to a cheaper hour leaves accelerators idle. For a 4-hour job that may wait a day, waiting saves 28.8% if idle accelerators cost nothing, 3.7% if an hour is worth £0.05, and nothing at £1. Plan work can include this cost. See [`docs/planner.md`](docs/planner.md#the-cost-of-waiting).

### Grid timing, 392 days of GB data

| | |
|---|---|
| Cost saved, 4 h job, 24 h deadline | 21.9% median (75% with a one-week deadline) |
| Carbon saved, same job, 24 h | 28.5% median |
| Price range across the year | £0.09 to £560.81/MWh |
| Regional carbon spread at the same moment | 0 to 358 gCO₂/kWh |
| Price/carbon correlation | r = 0.54; the cheapest 10% of half-hours are the lowest-carbon only 59% of the time |

Optimising on price alone misses the carbon target 41% of the time, so the user has to choose which one to optimise.

### Replay of a real training trace

Microsoft's Philly trace has 117,325 GPU training jobs. 83,152 completed with usable timestamps and GPU counts (1.09 million GPU-hours). 82,101 of them fell inside a 120-day window of GB market data (run on 24 December 2026). Allowing each job to move only within the queueing delay it actually had, so nothing finishes later than it did, saved 0.51% on cost. Aiming for carbon instead saved 0.67% of carbon. With a 24-hour deadline on every job the cost saving is 7.64%.

The 93.6% figure in the root README is one job in one good window. Across a real workload the saving is in single digits.

The reason is that 3.5% of jobs run longer than 24 hours and use 85.5% of all GPU-hours (2,896 of 83,152; `gpu_hour_concentration` in `core/trace_replay.py`, which needs no market data). A job longer than its deadline cannot be moved.

Earlier versions of this page said 2.48 million GPU-hours and 90.9%. That was wrong: a job that was retried had the accelerators from every attempt counted for its whole life. Each attempt is now counted separately.

### Hardware

An Apple M2 was measured over three validated runs: 2,583 GFLOP/s dense fp16 GEMM and 75.7 GB/s streaming read, 0.3% spread. That is 89.7% of its published compute peak and 75.7% of its published memory bandwidth. The raw runs are in `benchmarks/data/m2_baseline_runs.json` and the medians are in `hardware/derive.py`. A 48-core M1 Ultra was measured in December 2026: 11,292 GFLOP/s fp16 GEMM over three runs, 0.5% spread, within 11% of what was projected from the M2. Its bandwidth reading is not used, because the test was too short for that chip. A 10-core M5 was measured the same month: 13,251 GFLOP/s fp16 GEMM and 110.8 GB/s over three runs, 0.2% spread. It held 13,284 GFLOP/s over 15 minutes at full load, drawing 25.9 W. The raw runs are in `benchmarks/data/m5_baseline_runs.json`. That power is Apple's own estimate for the chip and leaves out memory, the screen and charger losses. These are hardware limits, not workload profiles. No real workload has been profiled yet.

A transformer's prefill speed is limited by compute and its decode speed by memory bandwidth, so these two numbers are enough for a first estimate. The decode formula was checked against published MLPerf results and reproduces H200, H100, B200 and MI300X per-accelerator throughput at implied batch sizes of 63, 81, 54 and 37. On the M5, a 1.7-billion-parameter model at 4 bits wrote 99 to 120 tokens a second. The measured bandwidth divided by the model's size (about 0.97 GB) gives 114.

## Pages

Seven local pages and a versioned JSON API:

- **Overview** (`/`): plans by itself when it opens and after every change. Shows the power and time chosen for each section, what that saves, and one row per job. A slider sets how many sections each job is cut into, up to a limit worked out from the job. Edit a row to change its stage, runtime, power, deadline or whether it must run; other settings are under Advanced. A job that cannot run as set shows the reason on its row. Save to History stores the result.
- **Control** (`/control`): keeps a cluster under its power limit. Shows power against the limit, changes waiting for approval and every change made. The example day shows a grid power cut and needs no cluster. See [`docs/controller.md`](docs/controller.md).
- **Plan work** (`/planner`): one job against every feasible hardware and half-hour, compared on cost, carbon and delay. The chosen plan can be saved.
- **Components** (`/components`): save the three parts of a job: data, model setups and devices. Add a dataset by pasting a Hugging Face or GitHub link, or choose a file, and its size is counted for you. Pick one of each for a job on Overview. A small fine-tune can be run on a Mac from there, with its time and energy measured against the estimate.
- **Hardware** (`/simulator`): shows runtime, memory, energy, cost and carbon for a model on each device in the catalogue. Model settings are shared with Plan work.
- **Energy** (`/grid`): price and carbon charts for any market and location.
- **Site setup** (`/site`): location, market, facility, on-site generation and hardware. Once saved, every page uses this site. Until then the app uses an example site and says so.
- **History** (`/decisions`): saved schedules and plans, with forecast against actual for plans, and JSON export.

Everything runs locally and the server only listens on localhost.

```
?market=GB&location=london          regional GB carbon, national price
?market=CAISO&location=sp15         California nodal pricing
?market=NYISO&location=nyc          New York zonal LBMP
?market=MISO&location=indiana       Midcontinent hub LMP
?market=ERCOT&location=houston      Texas hub / load zone
```

## Markets

| Market | Price granularity | API key | Carbon |
|---|---|---|---|
| GB | National, half-hourly | no | 18 regions, forecast |
| CAISO | Nodal (validated PNodes) | no | EIA-930 balancing area |
| NYISO | 11 zones | no | EIA-930 balancing area |
| MISO | 8 hubs | no | EIA-930 balancing area |
| ERCOT | 7 hubs, 8 load zones | no | EIA-930 balancing area |

US carbon is at balancing-area level and is labelled that way. GB has one national wholesale price, so in GB the location setting only changes carbon and weather.

## Layout

```
adapters/   market data, weather, per-plant availability
control/    Slurm and Kubernetes controller
core/       planning, energy dispatch, audit, backtest
hardware/   catalogue, benchmarks, roofline model, scaling between chips
app/        pages, charts, JSON API, local server
tests/      offline tests
```

More detail is in [`docs/`](docs/): the controller, planner equations and limits, routing, calibration, the evidence format, energy dispatch, site profiles, generation validation, and what is still missing before production use.

## Data sources

Every figure is labelled with where it came from: `MEASURED`, `PUBLISHED`, `DERIVED`, `PROJECTED`, `REPORTED`, `SPEC`, `ESTIMATED` or `SIMULATED`. Model sizes are labelled `PUBLISHED`, `REPORTED` or `UNPUBLISHED`, since most frontier labs no longer publish parameter counts. A derived figure is only as reliable as its weakest input, and a measurement always replaces an estimate.

The approach builds on published work (Zeus, Perseus, Google's carbon-intelligent computing, Compute Gardener). It does not generate carbon credits. The controller has only been tested against stand-ins for Slurm and Kubernetes, not a real cluster, so use watch mode first. See [`docs/commercial-readiness.md`](docs/commercial-readiness.md).

## Licence

© 2026 Clyde Lartey. All rights reserved. This code is published to be read and evaluated, not reused: see [LICENSE](../LICENSE). The fixtures in `tests/fixtures/redfish/` are DMTF data under BSD-3-Clause.
