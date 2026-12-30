# Power by 3x

Power cuts the electricity bill of AI work. 3x is the company behind it.

## The app

The code is in [`optimisation-software/`](optimisation-software/), the app's earlier name. It cuts the electricity bill of AI work. It splits each job into sections and chooses how much power each one gets and when it runs, so heavy sections use cheap hours and light ones fill the dear hours. It uses three inputs:

1. Hardware efficiency. Accelerators have different power-to-throughput curves, so each job goes to the unit that suits it.
2. Grid price and carbon. Flexible work moves into cheaper, lower-carbon half-hours and regions. Work with a hard deadline runs anyway.
3. On-site generation. Where a facility has its own supply, work is placed against the forecast renewable surplus and the grid covers the rest.

The scheduling code does not contain anything market-specific. Each electricity market has an adapter that converts its data into one common format, so changing market is a config change.

### What is built

- Market adapters for GB (national price, 18 regional carbon zones), CAISO (nodal LMP), NYISO (11 zones), MISO (8 hubs) and ERCOT (hubs and load zones). All use official public sources and none needs an API key. US carbon comes from EIA-930 and is labelled at balancing-area level.
- A placement engine that checks every feasible hardware, location and start time against memory, deadline, capacity, cost and carbon limits, applies PUE, and marks the cost/carbon Pareto frontier. It does not use a solver, so every decision can be traced.
- A multi-job scheduler with stage dependencies, checkpoint splitting and facility power limits.
- A controller for Slurm and Kubernetes that keeps a cluster under a power limit by choosing which jobs run and how fast, with watch, approve and automatic modes. It has not been run on a real cluster yet.
- A local web app (seven pages and a versioned JSON API) that only listens on localhost. Saved decisions keep the price and carbon data used at the time and can be scored later against what actually happened.
- Read-only hardware discovery: single-host detection, plus Redfish inventory of endpoints the operator lists. Discovery records identity, memory and a power reading. Throughput is only recorded from repeated benchmark runs.

### Results

From 466 days of real GB prices, an 8-hour training job with 24 hours to finish cost 26.9% less when power and time were chosen for each section, against 18.3% for only moving the whole job. Prices were known in advance, and the section and slowdown figures are estimates. This is for hardware that would otherwise sit idle: at about 5p to 8p for each GPU hour the total saved is 3.5%, and at £2 the best plan is to run at once. See [`optimisation-software/README.md`](optimisation-software/README.md#results).

From a replay of real job arrivals on 256 accelerators under a power limit:

- At 70% of full power it did 9.9% more work than running at full power, and 2.4% more than the best fixed power limit. Jobs finished in 7.4 hours on average, against 25.5 and 11.5. How much a power limit slows a job is estimated from published studies.
- Waiting for cheap power only pays if idle accelerators are nearly free. Once an accelerator hour is worth £0.25, almost nothing is saved.

From live GB market data:

- 6.5 kW job, 4 hours, 24-hour deadline: £3.21 to £0.21 and 2.10 to 0.97 kgCO₂, a 93.6% cost and 54.0% carbon saving for an 11.5-hour delay. This is a single job in a single window.
- Over 392 days, a 4-hour job saves a median 21.9% on cost with a 24-hour deadline and 75% with a one-week deadline. GB price ranged from £0.09 to £560.81/MWh over the year.
- At the same moment, North Scotland was at 0 gCO₂/kWh and South West England at 358.
- Price and carbon correlate at r = 0.54. The cheapest 10% of half-hours are also the lowest-carbon only 59% of the time, so the user has to pick which one to optimise.

From Microsoft's Philly DNN training trace (CC BY 4.0; Jeon et al., USENIX ATC 2019):

- 83,152 of the 117,325 jobs have usable timestamps and GPU counts. 2,896 of them (3.5%) ran for more than 24 hours and used 85.5% of the 1,093,399 GPU-hours (`gpu_hour_concentration` in `core/trace_replay.py`). A job longer than its deadline cannot be moved, so time-shifting saves single-digit percentages on real training work. Placement and location matter more.

### Limitations and prior art

- Similar systems already exist. [Compute Gardener](https://github.com/elevated-systems/compute-gardener-scheduler) is a Kubernetes scheduler that combines carbon/price-aware time-shifting with hardware-aware placement, Emerald AI has cut the power of a 256-GPU cluster by 25% for three hours in a field trial ([paper](https://arxiv.org/html/2507.00909v1)), and Eco-Orchestrator/CARL shows the same combination on a 64-GPU testbed. Zeus and Perseus cover GPU energy optimisation, and Google's carbon-intelligent computing covers time and location shifting.
- It does not generate carbon credits. It lowers energy cost and can improve hourly carbon matching.
- It is not production-ready. It runs locally with no authentication, multi-tenancy or deployment hardening. Generation profiles in the dispatch scenarios are standard estimated shapes, not plant telemetry, and are labelled that way in the app.
- Hardware throughput is measured on three machines so far. An Apple M2, three runs, 2,583 GFLOP/s fp16 GEMM and 75.7 GB/s streaming read, 0.3% spread. An M1 Ultra, three runs, 11,292 GFLOP/s. An M5, three runs, 13,251 GFLOP/s and 110.8 GB/s, 0.2% spread, 25.9 W for the chip at full load. The M2 and M5 runs are in `optimisation-software/benchmarks/data/`. No real workload has been profiled yet.

### Running it

```bash
cd optimisation-software
python -m app.serve      # http://localhost:8765
```

The tests run offline. The planning equations, data formats, calibration rules and discovery limits are in [`optimisation-software/docs/`](optimisation-software/docs/).

## Licence

© 2026 Clyde Lartey. All rights reserved.

This repository is public so the work can be read and evaluated. It is not open source: no part of it may be used, copied, modified or distributed without written permission. See [LICENSE](LICENSE).

Please ask before you fork it, by opening an issue here. GitHub lets anyone fork a public repository, but a fork does not give you permission to use the code.

The DMTF Redfish mockup fixtures (`optimisation-software/tests/fixtures/redfish/`) keep their own BSD-3-Clause licence. The Philly trace is not included; Microsoft publishes it under CC BY 4.0.
