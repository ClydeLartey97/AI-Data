# Power by 3x

Power cuts the electricity bill of AI work. It splits each job into sections, then chooses how much power each section gets and when it runs. Heavy sections go in cheap hours. Light sections fill the dear ones with their power turned down. The job still meets its deadline.

It handles seven workload types: AI training, AI inference, 3D rendering and video, HPC simulation, ETL, general batch, and a custom type.

The same decisions help a site whose limit is its grid connection: less power per job leaves room for more jobs. A controller can carry decisions out on a Slurm or Kubernetes cluster. It can pause and slow a long job to follow its saved plan, but does not yet carry out the section plans made on Overview. The software combines measured hardware performance, electricity price and carbon data from five markets, on-site generation forecasts and half-hourly facility power limits into one placement decision that can be checked by hand.

The basic idea: electricity is cheapest when supply is plentiful, so price is a usable signal for generation strength, and the heaviest work should run where and when generation is strongest. A data centre connected to a solar plant should run its biggest job around midday.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install .
.venv/bin/optimisation-software          # http://localhost:8765
```

Power was called Optimisation Software until 30 December 2026. The folder, the package and this command still have that name.

The only dependencies are `numpy`, `pandas`, `requests` and `psutil`. All five markets work straight away and none needs an API key.

Apple Silicon benchmarking is optional (`pip install '.[apple]'`, which installs MLX). It is only needed to produce new `MEASURED` hardware profiles.

A devcontainer is included for Codespaces. It leaves out MLX because MLX has no Linux wheels.

## Results

### Choosing power and time for each section

Electricity cost saved against starting at once at full power, over 468 days of real GB prices (July 2025 to December 2026):

| 8-hour job, 24 hours to finish | Move the whole job | Time each section | Choose power and time |
|---|---|---|---|
| Training | 18.3% | 20.3% | 27.0% |
| Inference | 18.3% | 21.8% | 36.8% |
| Data processing | 18.3% | 22.9% | 33.5% |

Training used 7.2% less energy and ran for 15% longer. Each job is cut into as many sections as it supports, but most of the saving is there by about eight, because the estimated profiles hold steady for most of a run. Prices are known in advance here, which flatters the result. How power varies inside a job and how much a power limit slows it are estimates, not measurements. Run it with `python scripts/replay_section_power.py`.

`scripts/check_sections.py` compares the plans with the best ones possible, found by going through every way to order the sections, on small made-up jobs and real prices. For one job the plan is the best possible, or within 0.1 points of it: 29.2% saved against 29.3%. For two or three jobs that have to take turns it is within 0.8 points, mostly because two jobs never share a half-hour on a full site.

GB prices go below zero when there is more wind and sun than demand. Those half-hours are included. Until 29 December 2026 they were dropped as missing, which left out about 50 of these days and understated the saving. `python -m core.backfill --repair` fixes days stored before then.

These savings are for hardware that would otherwise sit idle. When the hardware's time has a cost, waiting and slowing down cost money too. At £5 an hour for each 100 kW of hardware, roughly 5p to 8p for each data-centre GPU, the total saved falls to 3.5% for training, 10.0% for inference and 6.1% for data processing (`--hourly 5`). At £2 a GPU hour the best plan is to run at once at full power. Give a device its cost of an hour on Components and Overview counts it, so a plan is not chosen if it costs more in total than running now.

Training runs in a fixed order, so its sections cannot be rearranged. Overview starts with keeping it running and changing only its power. It shows that next to waiting for cheap hours and running up to a price you set, each with its saving, run time and finish time. On a sample of 857 days across ten years of GB prices (January 2017 to December 2026):

| 8-hour job, 24 hours to finish | Never pauses | Runs for | May wait and pause | Runs for |
|---|---|---|---|---|
| Training | 8.6% | 1.15x | 31.6% | 1.16x |
| Inference | 18.1% | 1.11x | 40.9% | 1.12x |
| Data processing | 13.2% | 1.15x | 37.8% | 1.17x |

Never pausing saved training between 8.1% and 9.0% in every one of the ten years. Most of that comes from using less energy, not from following the price: on a smaller sample the best single power limit saved 6.2% and changing it with the price saved 7.7%. Run it with `python -m core.backfill --prices-since 2017-01-01`, then `python scripts/replay_section_power.py --history --every 4`.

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

Waiting for cheap power is a poor substitute. With half the jobs allowed to wait up to a day, it did about 0.4% less work than full power for the same electricity cost per unit of work.

The job arrivals are real. The effect of a power limit on speed is estimated from published studies, and servers and network placement are not modelled. Run it with `python -m core.cluster_replay`.

### Giving one job's spare power to another

The replay above gives every job a constant draw. Real jobs draw less while they load data or evaluate, and that power could go to another job. This replay adds sections and a tougher rival: one limit shared by every accelerator, moved every five minutes so the site just fits, using live power readings.

Work done against that rival, and average time to finish, over 12 samples. Section timing is up to 25% wrong:

| | Training, limit at 60% | Training, limit at 70% | Mixed jobs, 60% | Mixed jobs, 70% |
|---|---|---|---|---|
| Fixed 60% limit, the best of three tried | -4.7%, 25.7 h | -3.4%, 7.7 h | -4.4%, 21.0 h | -2.6%, 6.0 h |
| Shared limit, live readings | baseline, 11.2 h | baseline, 4.3 h | baseline, 9.7 h | baseline, 3.9 h |
| This scheduler, told only each job's peak | -4.2%, 24.2 h | -1.7%, 6.0 h | -3.9%, 19.7 h | -1.2%, 5.1 h |
| This scheduler, live readings | +0.6%, 11.1 h | +0.1%, 4.3 h | +1.3%, 9.2 h | +0.2%, 3.9 h |
| This scheduler, live readings and sections | +1.3%, 7.1 h | +0.2%, 4.1 h | +1.6%, 6.6 h | +0.2%, 3.8 h |

- Most of the extra work comes from reading live power: 1% to 5% more than this scheduler does without it. The controller does not yet do this for each job, and without it this scheduler loses to the simple rival.
- When every job draws constant power, as in the replay above, the shared limit does as much work as this scheduler.
- Knowing the sections adds under 1% more work. At the 60% limit jobs also finish sooner, but only when section times are roughly right. With times guessed from the hours users ask for, they finished later than under the rival.
- With 10% of jobs marked important and the limit at 70%, important training jobs took 1.05 times their full-speed time with live readings, and 1.04 with sections too, against 1.12 under the shared limit. Total work was the same, and the other jobs took slightly longer (1.21 against 1.19). A shared limit with priorities was not tested.

Sections and slowdowns are estimates. Run it with `python -m core.section_replay --seeds 12`. Add `--timing asked` for the poor section times, or `--limits 0.7 --important 0.1` for the important jobs.

### The cost of waiting

Moving a job to a cheaper hour leaves accelerators idle. For a 4-hour job that may wait a day, waiting saves 30.1% if idle accelerators cost nothing, 4.0% if an hour is worth £0.05, and nothing at £1. Overview and Plan work can include this cost. See [`docs/planner.md`](docs/planner.md#the-cost-of-waiting).

### Grid timing, 391 days of GB data

| | |
|---|---|
| Cost saved, 4 h job, 24 h deadline | 21.5% median (87% with a one-week deadline) |
| Carbon saved, same job, 24 h | 29.4% median |
| Price range across the year | -£58.54 to £560.81/MWh |
| Regional carbon spread at the same moment | 0 to 358 gCO₂/kWh |
| Price/carbon correlation | r = 0.55; the cheapest 10% of half-hours are the lowest-carbon only 62% of the time |

Optimising on price alone misses the carbon target 38% of the time, so the user has to choose which one to optimise.

### Replay of a real training trace

Microsoft's Philly trace has 117,325 GPU training jobs. 83,152 completed with usable timestamps and GPU counts (1.09 million GPU-hours). 83,133 of them fell inside a 120-day window of GB market data (run on 29 December 2026). Allowing each job to move only within the queueing delay it actually had, so nothing finishes later than it did, saved 0.42% on cost. Aiming for carbon instead saved 0.44% of carbon. With a 24-hour deadline on every job the cost saving is 6.58%.

The 93.6% figure in the root README is one job in one good window. Across a real workload the saving is in single digits.

The reason is that 3.5% of jobs run longer than 24 hours and use 85.5% of all GPU-hours (2,896 of 83,152; `gpu_hour_concentration` in `core/trace_replay.py`, which needs no market data). A job longer than its deadline cannot be moved.

Earlier versions of this page said 2.48 million GPU-hours and 90.9%. That was wrong: a job that was retried had the accelerators from every attempt counted for its whole life. Each attempt is now counted separately.

### Hardware

An Apple M2 was measured over three validated runs: 2,583 GFLOP/s dense fp16 GEMM and 75.7 GB/s streaming read, 0.3% spread. That is 89.7% of its published compute peak and 75.7% of its published memory bandwidth. The raw runs are in `benchmarks/data/m2_baseline_runs.json` and the medians are in `hardware/derive.py`. A 48-core M1 Ultra was measured in December 2026: 11,292 GFLOP/s fp16 GEMM over three runs, 0.5% spread, within 11% of what was projected from the M2. Its bandwidth reading is not used, because the test was too short for that chip. A 10-core M5 was measured the same month: 13,251 GFLOP/s fp16 GEMM and 110.8 GB/s over three runs, 0.2% spread. It held 13,284 GFLOP/s over 15 minutes at full load, drawing 25.9 W. The raw runs are in `benchmarks/data/m5_baseline_runs.json`. That power is Apple's own estimate for the chip and leaves out memory, the screen and charger losses. These are hardware limits, not workload profiles.

A transformer's prefill speed is limited by compute and its decode speed by memory bandwidth, so these two numbers are enough for a first estimate. The decode formula was checked against published MLPerf results and reproduces H200, H100, B200 and MI300X per-accelerator throughput at implied batch sizes of 63, 81, 54 and 37. On the M5, a 1.7-billion-parameter model at 4 bits wrote 99 to 120 tokens a second. The measured bandwidth divided by the model's size (about 0.97 GB) gives 114.

### Training on an Apple M5

On 31 December 2026 the trainer became quicker. Each step of training is now worked out once and repeated, instead of being worked out every time. In six side-by-side tests this took 17% to 29% less time for about the same electricity, and the models learned the same. The estimates were then set again from 306 short tests on eight models, on made-up text.

Seventeen real runs of about four minutes tested the new figures, each guessed beforehand and none used to set them. They cover all eight models, nine datasets, batches of 1 to 16, LoRA and full training:

| | Usually out by | At worst |
|---|---|---|
| Time | 3.1% | 16.7% |
| Time, once the length of the text is known | 3.0% | 10.1% |
| Power | 5.6% | 17.3% |
| Memory | 4.1% | 12.8% |

Other jobs are estimated from their own tests on the same M5:

- **Running a model**: 405 tests of eight models in three number formats. The time to write text was 6% out on average, and to read it 11%.
- **Answering a dataset**: 48 short jobs of eight models set the figures. The time was 6% out on average, and 9% for a model left out of them. Eight other jobs were then run from the app: with the length of the answers known, time was 10% out on average and at worst 14%, and memory 7%. Power was set again later the same day from 104 short jobs, because longer jobs drew more than the first rule said. On 19 longer jobs kept out of that, power was 15% out on average and at worst 44%. Waits for a slow download were not counted. The first time a job is run the length is not known, so the estimate takes the longest answer allowed and is usually too long. For that the app offers a short trial first, on a fifth of the examples and at most 256. In six jobs run straight after a trial, time was 5% to 25% out, and 14% on average. One job was paused for 87 seconds part way: its 120 answers were the same as without the pause, for the same electricity. In a list of four jobs, SmolLM2 360M was trained on 300 answers that Qwen3 0.6B had just written, then answered 60 of the same questions in the same style.
- **Models that read images or sound**: 118 tests of transformers on made-up data. Time was 4% to 6% out on average and at worst 16%. They can be planned with but not trained on from the app. Networks built from convolutions and models for tables behave differently and are not covered.

Whether the quicker trainer helps other Apple chips as much has not been tested. The rest of this section, and the batch size table below it, are from the trainer before this change, so the same jobs now take less time.

Five open models were fine-tuned with LoRA on the 16 GB M5 on 29 December 2026, using the MusicCaps text (5,521 examples), with nothing else running:

| Model | Passes, batch size | Time | Estimated | Speed | Electricity | For a million tokens | Average power |
|---|---|---|---|---|---|---|---|
| SmolLM2 360M | 2, 8 | 10.7 min | 10.9 min | 1,675 tokens/s | 2.02 Wh | 1.80 Wh | 11.3 W |
| Qwen2.5 0.5B | 3, 8 | 17.6 min | 18.5 min | 1,502 tokens/s | 3.54 Wh | 2.16 Wh | 12.1 W |
| Qwen3 0.6B | 2, 8 | 13.1 min | 13.9 min | 1,340 tokens/s | 2.74 Wh | 2.51 Wh | 12.5 W |
| TinyLlama 1.1B | 2, 8 | 20.4 min | 20.2 min | 1,011 tokens/s | 5.04 Wh | 3.94 Wh | 14.8 W |
| SmolLM2 1.7B | 2, 4 | 30.1 min | 30.2 min | 598 tokens/s | not measured | not measured | not measured |
| SmolLM2 1.7B | 2, 2 | 33.0 min | 33.7 min | 546 tokens/s | 8.33 Wh | 7.45 Wh | 15.2 W |

For other Apple chips, the time is the M5's, scaled by how fast each chip read text with the same model in [public results](https://github.com/ggml-org/llama.cpp/discussions/4167). From M1 to M4, a chip predicted from the rest of its generation and its number of GPU cores was usually within 3% of its own result, and at worst 15% out. M5 chips differ more, from 5% to 27%, so each uses its own result. Reading is only part of training, so the same four training tests were run on the M5 and on an M2 iPad Air, with the iPad kept cool (`benchmarks/ipad`). The guess, written down first, was that the iPad would take 4.33 times as long. It took 4.02 times as long, with single tests from 1% to 18% away from the guess. The longest text was furthest out, because the M5's AI hardware does not speed up every part of training. The figures for M1 to M4 now allow for that. With each test left out in turn, the worst miss is 10%. The M1, M3 and M4 have not been tested on training, and nor have the M3 Pro, M3 Ultra, M5 Ultra, M6 and the M5 with 8 GPU cores. A device without a fan can be much slower once it is hot: the iPad took up to 6.4 times as long as the M5.

The app shows a range around each time. Once 8 runs have finished on a computer, the range is how close 8 in 10 of its latest estimates were. Until then it is a wider judgement.

`scripts/test_estimates.py` tests the estimates on short runs with other mixes of model, dataset and settings, and writes each estimate down before its run. There were 40 with the earlier trainer. The last 22 were not used to set the figures they were tested with. In the first 11 of those, times were usually within 6% of the estimate and at worst 12% out. Memory was within 11% on ten and 20% too low on one, Qwen3 0.6B in batches of 8.

The figures for long texts and for memory were then corrected, and eight more runs tested the new ones. Five were within 6% on time, and two were 8% and 11% out. The last took 19% less time than estimated, because the part of OpenWebText it used had shorter texts than usual. Once the length of the text is known, all eight were within 7%. One, Qwen2.5 0.5B in batches of 8, needed 18% more memory than estimated, so the memory rule was corrected once more. Three more runs in batches of 8 then used 10% to 11% more than the new rule said. The app keeps 15% spare before it starts a run.

On the afternoon of 30 December, 33 more runs added three models and compared sizes within each family: SmolLM2 135M, 360M and 1.7B, Qwen2.5 0.5B and 1.5B, and Qwen3 0.6B and 1.7B. The size of a model mattered far more than its family. SmolLM2 135M took 24% less time than estimated, because each layer had been given the same extra time however narrow it was. It now depends on the width of the layer. Predicting each of the eight models from the other seven was 12% out on average and 20% at worst, against 18% and 45% before. In 14 runs that were not used to set the new figures, the time was usually 4% out and at worst 14%, and memory was within 6%. The worst was SmolLM2 1.7B on GSM8K in batches of 4, which was as slow both times it ran. The reason is not known. Batches that need more than about 7 GB have not been tested, because this Mac did not have that much free.

The same job, SmolLM2 360M on GSM8K for 2 passes, ran at 05:30, 16:02 and 17:30 that day. It took 27.1, 26.9 and 27.4 minutes, used 4.91, 4.95 and 4.93 Wh, and ended with the same error on the test examples. The day-ahead prices were £10.88, £150.89 and £150.10 per MWh. The prices traded in those half-hours were about £40, £147 and £144.

The app gave a range before 32 runs, counting the batch size tests below, and 26 of them ended inside it. It aims for 8 in 10.

The estimates were set from these runs, so the table shows how well one formula fits these models, not how well it would do on a new one. A later run on other text, SmolLM2 360M on GSM8K for 2 passes, took 28.5 minutes. Started again from Long jobs, it waited 52 minutes for its start time and took 27.1 minutes against an estimate of 28.1. Maths text has about 2.8 characters to a token, against 4 or more for prose, so the app now uses a counted length for each dataset it can stream. Electricity is the GPU of the whole Mac and the CPU of the training program, without memory, storage or the power supply.

### What batch size changes

`scripts/test_batch_sizes.py` trains the same model on the same text with only the batch size changed (MusicCaps, one pass, the same learning rate, 30 December 2026). The error is on examples held back from training, and lower is better:

| Batch size | SmolLM2 360M electricity | SmolLM2 360M error | Qwen2.5 0.5B electricity | Qwen2.5 0.5B error |
|---|---|---|---|---|
| 2 | 1.38 Wh | 1.668 | 1.49 Wh | 1.761 |
| 4 | 1.21 Wh | 1.668 | 1.27 Wh | 1.739 |
| 8 | 1.02 Wh | 1.680 | 1.16 Wh | 1.718 |
| 16 | 0.95 Wh | 1.705 | 1.13 Wh | 1.721 |
| 32 | 0.92 Wh | 1.730 | not enough free memory | |

Larger batches used up to a third less electricity. SmolLM2 learned a little less from them, while Qwen2.5 did best at 8. So the app shows cheaper batch sizes but never picks one by itself. Each size was run once, and a different learning rate could change the errors.

## Pages

Eight local pages and a versioned JSON API. The links are along the top, in three groups: run, compare and set up. Most pages open with one sentence to fill in and give one answer. The workings are in rows under it that open when clicked, and each row shows its current value when closed. On price charts, blue is the cheapest third of half-hours and orange the most expensive third.

- **Find a tool**: the button at the top right, or the `/` key, lists every tool with a line on what it does. On a phone it is the Menu button.
- **Lists**: long ones have a search box that allows for typing mistakes. Token counts and deadlines can be typed, for example `1.5b` or `100 minutes`.
- **Overview** (`/`): the first time, asks for a model setup, some data and a device, says how long the job takes, and offers an example. After that it plans by itself when it opens and after every change. With one job it shows the ways to run it side by side, each with its saving, run time and finish time, and you pick one. Under the plan, Best combination compares every saved device and way of running, and says if another one is cheaper. Other batch sizes are compared too but never suggested on their own, because they can change what the model learns. Start now runs the job straight away with no plan. If a job is stopped, or cut off because the Mac restarts, it can carry on from where it was. Training is saved every 2 minutes with LoRA and every 10 minutes with full fine-tuning. One of them takes your own price limit: the job runs at or below it and is idle above. If the limit leaves too few hours before the deadline, it says how far it was raised. With several it shows what the plan saves and when it finishes. Below that are the cost and carbon, then the price chart with each job under it, then one row per job. A run in progress is shown first. The rows under Workings hold how each job saves, the comparison with running now, the limits, each section and the energy sources. A slider sets how many sections each job is cut into, up to a limit worked out from the job. A job that cannot run as set shows the reason on its row. Save to History stores the result.
- **Long jobs** (`/long`): plans one job up to 30 days ahead on GB prices. It uses published prices while they last, then the app's own estimates, and shows how sure each part is and what it is based on. You choose how much risk to take. It says whether waiting is worth it for this job: with the cost of an hour of the hardware set, that is counted, and without it the page says how little an hour has to be worth for the plan to pay. A saved plan is checked every 20 minutes while the app is open and changes when new prices make another plan cheaper, with a notice of what changed and why. The deadline never moves, and some time is kept free before it. If the job falls behind, say how much is done and the rest is planned again. A job on this Mac can be started from here: it waits and pauses as the plan says and picks up later changes. You can also send off 2 to 12 jobs at once, and one that runs or tests a model can use the model an earlier one trains, or have the answers an earlier one writes as its data. The app works out how long each takes and how much power it draws, picks the cheapest hours for all of them together, puts them in the order that costs least and runs them one after another. If one fails, the next still runs. For other jobs, the cluster controller can follow the plan. See [`docs/price-forecast.md`](docs/price-forecast.md).
- **Control** (`/control`): keeps a cluster under its power limit. Shows power against the limit, changes waiting for approval and every change made. The example day shows a grid power cut and needs no cluster. See [`docs/controller.md`](docs/controller.md).
- **History** (`/decisions`): finished jobs side by side, what the electricity for each cost, what it would have cost to run it straight away, and the total saved so far, and saved schedules and plans, with forecast against actual for plans, and JSON export.
- **Plan work** (`/planner`): the best device and start time for one job, out of every feasible hardware and half-hour, compared on cost, carbon and delay. When nothing fits, it says why and offers changes that would. The chosen plan can be saved.
- **Hardware** (`/simulator`): runtime, memory, energy, cost and carbon for a model on one device, and the same model on every other device. If the model does not fit in memory, it shows the smallest number of devices that does.
- **Energy** (`/grid`): price and carbon charts for any market and location.
- **Components** (`/components`): save the three parts of a job: data, model setups and devices. Add a dataset by pasting a Hugging Face or GitHub link, or choose a file, and its size is counted for you. A copy of the text in a file can be kept on this computer, up to 1 GB, so a model can train on it. It is deleted with the dataset. The examples include known datasets from GSM8K to FineWeb, by size and link only. Images and sound clips can be planned with too, from their number. Pick one of each for a job on Overview. Eight small open models can be fine-tuned, run over a dataset or tested on a Mac from there, with time and energy measured against the estimate. A model that is run writes one answer to every example, and the answers download as a spreadsheet file.
- **Site setup** (`/site`): location, market, facility, on-site generation and hardware. Once saved, every page uses this site. Until then the app uses an example site and says so.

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
hardware/   catalogue, benchmarks, roofline model, scaling between chips,
            and one place for what is known about each chip maker (`makers.py`)
app/        pages, charts, JSON API, local server
tests/      offline tests
```

More detail is in [`docs/`](docs/): the controller, planner equations and limits, routing, calibration, the evidence format, energy dispatch, site profiles, generation validation, and what is still missing before production use.

## Data sources

Every figure is labelled with where it came from: `MEASURED`, `PUBLISHED`, `DERIVED`, `PROJECTED`, `REPORTED`, `SPEC`, `ESTIMATED` or `SIMULATED`. Model sizes are labelled `PUBLISHED`, `REPORTED` or `UNPUBLISHED`, since most frontier labs no longer publish parameter counts. A derived figure is only as reliable as its weakest input, and a measurement always replaces an estimate.

The approach builds on published work (Zeus, Perseus, Google's carbon-intelligent computing, Compute Gardener). It does not generate carbon credits. The controller has only been tested against stand-ins for Slurm and Kubernetes, not a real cluster, so use watch mode first. See [`docs/commercial-readiness.md`](docs/commercial-readiness.md).

## Licence

© 2026 Clyde Lartey. All rights reserved. This code is published to be read and evaluated, not reused: see [LICENSE](../LICENSE). The fixtures in `tests/fixtures/redfish/` are DMTF data under BSD-3-Clause.
