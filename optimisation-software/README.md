# Optimisation Software

Decides which computing workload runs where, when, and on which electricity supply.

It handles seven workload types: AI training, AI inference, 3D rendering and video, HPC simulation, ETL, general batch, and a custom type.

For most AI facilities the limit is the grid connection rather than the hardware budget, so the useful question is how much work can be done per megawatt and when to do it. The software combines measured hardware performance, electricity price and carbon data from five markets, on-site generation forecasts and half-hourly facility power limits into one placement decision that can be checked by hand.

The basic idea: electricity is cheapest when supply is plentiful, so price is a usable signal for generation strength, and the heaviest work should run where and when generation is strongest. A data centre connected to a solar plant should run its biggest job around midday.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install .
.venv/bin/optimisation-software          # http://localhost:8765
```

The only dependencies are `pandas`, `requests` and `psutil`. All five markets work straight away and none needs an API key.

Apple Silicon benchmarking is optional (`pip install '.[apple]'`, which installs MLX). It is only needed to produce new `MEASURED` hardware profiles.

A devcontainer is included for Codespaces. It leaves out MLX because MLX has no Linux wheels.

## Results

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

Microsoft's Philly trace has 117,325 GPU training jobs. 83,152 completed with usable timestamps and GPU counts (2.48 million GPU-hours). 78,975 of them fell inside a 120-day window of GB market data (run on 16 August 2026). Allowing each job to move only within the queueing delay it actually had, so nothing finishes later than it did, saved 0.45% on cost and 0.51% on carbon. With a 24-hour deadline on every job the cost saving rises to 6.88%. These numbers depend on how complete the cached market data is: a re-run on 28 September with gaps in the cache replayed 58,493 jobs for 0.34% and 0.27%.

The 93.6% figure in the root README is one job in one good window. Across a real workload the saving is in single digits.

The reason is that 3.5% of jobs run longer than 24 hours and use 90.9% of all GPU-hours (2,896 of 83,152; `gpu_hour_concentration` in `core/trace_replay.py`, which needs no market data). A job longer than its deadline cannot be moved. Most of the energy is in jobs that time-shifting cannot touch, so hardware placement and location matter more. The hardware catalogue shows a 20x energy difference for the same work.

### Hardware

An Apple M2 was measured over three validated runs: 2,583 GFLOP/s dense fp16 GEMM and 75.7 GB/s streaming read, 0.3% spread. That is 89.7% of its published compute peak and 75.7% of its published memory bandwidth. The raw runs are in `benchmarks/data/m2_baseline_runs.json` and the medians are in `hardware/derive.py`. These are hardware limits, not workload profiles. No real workload has been profiled yet.

A transformer's prefill speed is limited by compute and its decode speed by memory bandwidth, so these two numbers are enough for a first estimate. The decode formula was checked against published MLPerf results and reproduces H200, H100, B200 and MI300X per-accelerator throughput at implied batch sizes of 63, 81, 54 and 37.

## Pages

Six local pages and a versioned JSON API:

- **Overview** (`/`): site summary, recommended schedule, and one row per job. Edit a row to change its stage, runtime, power, deadline or whether it must run; other settings are under Advanced. A job that cannot run as set shows the reason on its row. Build schedule runs the optimiser; Save to History stores the result.
- **Plan work** (`/planner`): one job against every feasible hardware and half-hour, compared on cost, carbon and delay. The chosen plan can be saved.
- **Hardware** (`/simulator`): runtime, memory, energy, cost and carbon for a model on each device in the catalogue. Model settings are shared with Plan work.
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
core/       planning, energy dispatch, audit, backtest
hardware/   catalogue, benchmarks, roofline model, scaling between chips
app/        pages, charts, JSON API, local server
tests/      offline tests
```

More detail is in [`docs/`](docs/): planner equations and limits, routing, calibration, the evidence format, energy dispatch, site profiles, generation validation, and what is still missing before production use.

## Data sources

Every figure is labelled with where it came from: `MEASURED`, `PUBLISHED`, `DERIVED`, `PROJECTED`, `REPORTED`, `SPEC`, `ESTIMATED` or `SIMULATED`. Model sizes are labelled `PUBLISHED`, `REPORTED` or `UNPUBLISHED`, since most frontier labs no longer publish parameter counts. A derived figure is only as reliable as its weakest input, and a measurement always replaces an estimate.

The approach builds on published work (Zeus, Perseus, Google's carbon-intelligent computing, Compute Gardener). It does not generate carbon credits. It gives recommendations and should not yet be used to start or delay a customer's workload automatically. See [`docs/commercial-readiness.md`](docs/commercial-readiness.md).

## Licence

© 2026 Clyde Lartey. All rights reserved. This code is published to be read and evaluated, not reused: see [LICENSE](../LICENSE). The fixtures in `tests/fixtures/redfish/` are DMTF data under BSD-3-Clause.
