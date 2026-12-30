# Running a cluster under a power limit

The controller keeps a GPU cluster under its site's power limit. It chooses
which jobs run and how fast, and works with Slurm and Kubernetes. The Control
page (`/control`) shows what it is doing, and has an example day that needs no
cluster.

**It has not been run on a real cluster yet.** The Slurm and Kubernetes parts
are tested against stand-ins written from their documentation. Start in watch
mode on a test partition or a spare namespace.

## Start it

Run it on a machine that can already use `scontrol` or `kubectl`.

```bash
python -m control.run --example-config > data/control.json
```

Set `cluster`, `limit_kw` and `gpu_kw` in that file, then:

```bash
python -m control.run
```

| Mode | What it does |
|---|---|
| `watch` (default) | Records what it would do. Changes nothing |
| `approve` | Asks on the Control page and waits for an answer |
| `auto` | Acts on its own |

Use `--once` for a single pass, `--mode` to change the mode and `--release` to
let every held job start.

## Settings

| Name | Meaning |
|---|---|
| `limit_kw` | Power limit for the whole site. `null` for none |
| `gpu_kw` | One busy accelerator with its share of the server. Required |
| `idle_gpu_kw` | The same with no job on it |
| `base_load_kw` | Everything else on the same limit |
| `pue` | Cooling and losses, as a multiple of IT power |
| `gpu_hour_value` | What an accelerator hour is worth. Jobs marked flexible only wait when the power saved is worth more than this |
| `market`, `location` | Where prices come from. Leave out for none |
| `meter_command` | A command that prints site power in kW. Without it, power is estimated from the running jobs |
| `cap_command`, `gpu_watts` | Slurm only. How to set an accelerator's power limit, and its full power |
| `interval_seconds` | Time between passes, 10 to 300 |

## Choose which jobs it may control

A job that does not opt in is counted towards power and never touched.

Slurm:

```bash
sbatch --begin=now+10minutes --requeue \
       --comment="optimise,checkpoint,deadline=24h" train.sh
```

Kubernetes:

```yaml
metadata:
  labels:
    optimisation-software/managed: "true"
  annotations:
    optimisation-software/hints: "checkpoint,deadline=24h"
    optimisation-software/hours: "6"
spec:
  suspend: true
```

| Hint | Meaning |
|---|---|
| `checkpoint` | The job saves its progress, so it may be paused. Without it a running job is never stopped |
| `deadline=24h` | Finish within this time of being submitted, or by a date |
| `flexible` | May wait for cheaper power. Needs a deadline |
| `priority=2` | Higher goes first |
| `profile=memory` | Limited by memory speed, so it loses less when slowed |
| `hours=6` | How long it needs, if less than its time limit |
| `plan=0123456789ab` | Follow a plan saved on the Long jobs page |
| `power_kw=40` | Its power, if not the usual figure |

## Follow a saved plan

Save a plan on the Long jobs page. "Run it on a cluster" there shows what to add
to the job. The controller then:

- holds the job until the plan starts it, and pauses it when the plan does
- sets the planned power, on Slurm with `cap_command`
- reads the plan again on every pass, so a plan that changed is followed at once
- takes the deadline from the plan, unless the job has its own

The site's power limit comes first. If keeping to the plan would now miss the
deadline, the job runs without it until it has caught up. If the plan cannot be
found, the job runs as usual and the Control page says so. A job without
`checkpoint` still waits for its planned start, but is never paused.

The controller counts the work done itself, from the time the job has run and
its power, because Slurm and Kubernetes start counting again after a pause. The
app reads this count every 20 minutes. If the job is more than half an hour of
work and one restart away from its plan, the app plans the rest again and says
so.

It reads `data/long-jobs.sqlite`. Set `LONG_JOBS_STORE` if that is somewhere
else.

## How it decides

Every pass starts from what is really on the cluster, so a late job, a new
limit or a new price is dealt with on the next one. `core/dispatch.py` holds
the rules, and the replay and the example day use the same code:

1. Keep running jobs running, slowed if that is needed to fit.
2. If they still do not fit, pause jobs that can resume, lowest priority first.
3. Start waiting jobs by priority, then deadline, then work done per kW.
4. Hold room for a large job at the front, and fill the gap with short ones.
5. Give any power left over to the jobs that gain most from it.

## If something goes wrong

- Changes that cut power go first. If one fails or waits for an answer, nothing
  that adds power happens on that pass.
- **Slurm:** a held job is only held for ten minutes at a time. If the
  controller stops, held jobs start as normal.
- **Slurm power limits** stay as they were if the controller is killed.
  `--release` lifts them.
- **Kubernetes:** a held Job stays held if the controller stops. Run
  `--release` to let them go.
- Every change is in the log on the Control page, with its reason.

## Limits

- Pausing restarts the job from its own last checkpoint. The controller does
  not save one for it.
- Job arrays, Slurm jobs in several parts, and jobs held by a person are left
  alone.
- Power limits per job work on Slurm only.
- It does not know which servers are close together on the network.
- Estimated power is only as good as `gpu_kw`. Use a meter where there is one.
- It sets aside each job's full power, so power a job is not using is not given
  to another. In a replay, reading each job's live power did 1% to 5% more work
  (`core/section_replay.py`).
- The app has no login and only listens on this machine.
