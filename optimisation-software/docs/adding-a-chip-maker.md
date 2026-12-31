# Adding a chip maker

How long a job takes is worked out the same way for every chip: the work, divided
by how fast the chip is. Chips from different makers are built differently, so what
has to be measured or written for each one is kept apart, in `MAKERS` in
`hardware/makers.py`.

Only Apple's place is filled in. NVIDIA, AMD, Intel (Arc, Gaudi and Data Center GPU
Max), Google and AWS have an empty place. Until it is filled in, their estimates use
the maker's published figures as they are, and training and scanning are not offered.
Apple's figures are never used for them.

## What goes in a place

| Part | What it is | Apple's |
|---|---|---|
| `training` | How real training differs from the published figures | From 306 short tests of eight models on one M5 |
| `inference` | How long a trained model takes to read and write text | From 405 short tests of eight models on one M5 |
| `examples` | The same for models that read images or sound | From 118 short tests of made-up models on one M5 |
| `trainer` | The program that trains a model on the chip | `training/mlx_trainer.py` |
| `runner` | The program that runs or tests a trained model | `training/mlx_answers.py` |
| `scan` | A one-minute test of a computer's own chip | `hardware/quick_scan.py` |
| `meter` | Reads the energy used | `hardware/mac_power.py` |
| `packages`, `install` | What the trainer and the scan need | MLX |

Each part can be added by itself. An estimate improves as soon as `training` is
filled in, even if nothing can be trained from the app yet.

`inference` keeps two kinds of work apart. Writing goes one token at a time and
mostly waits for memory, so it depends on the memory speed, the size of the model
and how many answers are written at once. Reading, used to test a model, is mostly
arithmetic. Without this part, both are estimated from the memory speed alone.

`Training` has a rule for LoRA and another, `full`, for training every weight.
`examples` uses the same form as `full`: work that grows with the batch, and work done
once a batch on all the weights.

When the trainer itself gets faster or slower, count `TRAINER` up in
`training/learned.py`. Runs from before the change are then left out of what the app
learns from.

## Filling in NVIDIA

1. Run `scripts/measure_power_limits.py` on the GPU. It measures how much slower
   training gets as the power is turned down. The result goes in `CURVES` in
   `core/power_modes.py`.
2. Write a trainer with the same methods as the one in `training/mlx_trainer.py`.
   `tests/practice_trainer.py` is the shortest example of what is needed.
   A `runner` has `load`, `step`, `results`, `finish` and the methods for pausing.
3. Write a meter whose `read()` gives the joules used so far by the CPU and the GPU,
   and whose `close()` ends it.
4. Train at least five models of different sizes, with small and large batches and
   short and long text, and nothing else running. Set the figures in `Training` from
   the time, power and memory each run took.
5. Run `scripts/test_estimates.py`, which writes down each estimate before its run.
   Its jobs are chosen for a Mac, so change `JOBS` to suit the GPU first.

A maker's chips are not all built alike. If the ones you did not measure have
different hardware in their cores, run the same training on one of them too. Name
the chips like the measured one in `alike`, and put the difference in `other_speed`
and `other_length`. Apple's come from an M2 iPad Air.

The same steps work for the other makers, except that `measure_power_limits.py` uses
`nvidia-smi` and CUDA.
