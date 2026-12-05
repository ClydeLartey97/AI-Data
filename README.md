# AI-Energy

Work on the energy cost and carbon intensity of AI compute.

## Optimisation software

[`optimisation-software/`](optimisation-software/) decides which hardware runs which job, where, and when. It uses three inputs:

1. Hardware efficiency. Accelerators have different power-to-throughput curves, so each job goes to the unit that suits it.
2. Grid price and carbon. Flexible work moves into cheaper, lower-carbon half-hours and regions. Work with a hard deadline runs anyway.
3. On-site generation. Where a facility has its own supply, work is placed against the forecast renewable surplus and the grid covers the rest.

The scheduling code does not contain anything market-specific. Each electricity market has an adapter that converts its data into one common format, so changing market is a config change.

### What is built

- Market adapters for GB (national price, 18 regional carbon zones), CAISO (nodal LMP), NYISO (11 zones), MISO (8 hubs) and ERCOT (hubs and load zones). All use official public sources and none needs an API key. US carbon comes from EIA-930 and is labelled at balancing-area level.
- A placement engine that checks every feasible hardware, location and start time against memory, deadline, capacity, cost and carbon limits, applies PUE, and marks the cost/carbon Pareto frontier. It does not use a solver, so every decision can be traced.
- A multi-job scheduler with stage dependencies, checkpoint splitting and facility power limits.
- A local web app (six pages and a versioned JSON API) that only listens on localhost. Saved decisions keep the price and carbon data used at the time and can be scored later against what actually happened.
- Read-only hardware discovery: single-host detection, plus Redfish inventory of endpoints the operator lists. Discovery records identity, memory and a power reading. Throughput is only recorded from repeated benchmark runs.

### Results

From live GB market data:

- 6.5 kW job, 4 hours, 24-hour deadline: £3.21 to £0.21 and 2.10 to 0.97 kgCO₂, a 93.6% cost and 54.0% carbon saving for an 11.5-hour delay. This is a single job in a single window.
- Over 392 days, a 4-hour job saves a median 21.9% on cost with a 24-hour deadline and 75% with a one-week deadline. GB price ranged from £0.09 to £560.81/MWh over the year.
- At the same moment, North Scotland was at 0 gCO₂/kWh and South West England at 358.
- Price and carbon correlate at r = 0.54. The cheapest 10% of half-hours are also the lowest-carbon only 59% of the time, so the user has to pick which one to optimise.

From Microsoft's Philly DNN training trace (CC BY 4.0; Jeon et al., USENIX ATC 2019):

- 83,152 of the 117,325 jobs have usable timestamps and GPU counts. 2,896 of them (3.5%) ran for more than 24 hours and used 90.9% of the 2,484,862 GPU-hours (`gpu_hour_concentration` in `core/trace_replay.py`). A job longer than its deadline cannot be moved, so time-shifting saves single-digit percentages on real training work. Placement and location matter more.

### Limitations and prior art

- Similar systems already exist. [Compute Gardener](https://github.com/elevated-systems/compute-gardener-scheduler) is a Kubernetes scheduler that combines carbon/price-aware time-shifting with hardware-aware placement, and Eco-Orchestrator/CARL shows the same combination on a 64-GPU testbed. Zeus and Perseus cover GPU energy optimisation, and Google's carbon-intelligent computing covers time and location shifting.
- It does not generate carbon credits. It lowers energy cost and can improve hourly carbon matching.
- It is not production-ready. It runs locally with no authentication, multi-tenancy or deployment hardening. Generation profiles in the dispatch scenarios are standard estimated shapes, not plant telemetry, and are labelled that way in the app.
- Hardware throughput is measured on one machine so far: an Apple M2, three runs, 2,583 GFLOP/s fp16 GEMM and 75.7 GB/s streaming read, 0.3% spread. The raw runs are in `optimisation-software/benchmarks/data/m2_baseline_runs.json`. No real workload has been profiled yet.

### Running it

```bash
cd optimisation-software
python -m app.serve      # http://localhost:8765
```

The tests run offline. The planning equations, data formats, calibration rules and discovery limits are in [`optimisation-software/docs/`](optimisation-software/docs/).

## Licence

© 2026 Clyde Lartey. All rights reserved.

This repository is public so the work can be read and evaluated. It is not open source: no part of it may be used, copied, modified or distributed without written permission. See [LICENSE](LICENSE).

The DMTF Redfish mockup fixtures (`optimisation-software/tests/fixtures/redfish/`) keep their own BSD-3-Clause licence. The Philly trace is not included; Microsoft publishes it under CC BY 4.0.
