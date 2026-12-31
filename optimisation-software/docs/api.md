# Local planning API

The local server exposes a small versioned JSON contract for integrations. It
binds to `127.0.0.1`, does not enable cross-origin access and does not execute a
workload itself. Version 1 is an auditable planning interface over the same canonical
Python estimator and exact planner used by batch code. The current product
version is `0.12.0`; the contract remains `v1`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Process and contract version |
| `GET` | `/api/v1/market?market=GB&location=london` | Current planning points and provenance |
| `POST` | `/api/v1/plan?market=GB&location=london` | Estimate and optimise one workload |
| `POST` | `/api/v1/portfolio?market=GB&location=london` | Schedule a quality-qualified workload queue against facility capacity |
| `GET` | `/api/v1/evidence/profiles` | List governed measured profiles and registry counts |
| `POST` | `/api/v1/evidence/observations` | Ingest one immutable metadata-only observation |
| `POST` | `/api/v1/evidence/probe` | Run a short local MLX performance-only probe; never creates a profile |
| `GET` | `/api/v1/decisions` | Recent persisted decisions |
| `GET` | `/api/v1/decisions/{id}` | Exact request, response, signals and realised score |
| `POST` | `/api/v1/decisions/{id}/score` | Score the fixed decision on realised points |
| `GET` | `/api/v1/inventory` | Latest facility discovery snapshot, store summary and whether discovery is configured |
| `POST` | `/api/v1/inventory/refresh` | Walk the declared Redfish endpoints read-only and record one snapshot |
| `GET` | `/api/v1/control` | What the cluster controller is doing: status, limits, changes waiting and the log |
| `GET` | `/api/v1/control/example?cut=30&from=16&hours=3` | The example day with a power cut |
| `POST` | `/api/v1/control/limit` | Lower the power limit: `limit_kw`, `hours` and an optional `reason` |
| `POST` | `/api/v1/control/limit/cancel` | End a lower limit early: `id` |
| `POST` | `/api/v1/control/answer` | Approve or refuse waiting changes: `ids`, `approve` |
| `GET` | `/api/v1/telemetry` | One live host occupancy reading |
| `GET` | `/api/v1/telemetry/stream?interval=2` | Server-Sent Events; one reading per interval on a single connection |

Telemetry reports occupancy, not performance: available memory, storage
headroom, CPU and accelerator busy percentages, and accelerator memory in use.
These are read from the operating system without privilege - `psutil`,
`ioreg` on Apple silicon, `nvidia-smi` where present - and are `MEASURED`.
They never promote throughput or a power curve, which still require the
repeated calibration runs described in `docs/calibration.md`. An unavailable
source is reported in `warnings` rather than guessed.

The stream is capped at ten minutes and its interval clamped to 0.5–30
seconds; browsers reconnect automatically via `EventSource`. Note that an
open stream keeps the connection active, so automated page capture should use
the one-shot endpoint instead of waiting for network idle.

Discovery endpoints are declared in `data/discovery.json` (schema
`facility-discovery-v1`, see `docs/discovery.md`; override the path with the
`DISCOVERY_CONFIG` environment variable). Refresh returns `409` when no
configuration exists, `201` with the recorded snapshot when the walk ran.
Snapshots are append-only and contain keyed device digests, never raw
serial numbers, UUIDs or credentials.

The three control changes are refused unless they come from the app's own
address, because approving one can stop a real job. The server itself never
touches a cluster. It writes to a local file that the separate controller
reads. See [`controller.md`](controller.md).

The operator interface at `/decisions` consumes these endpoints. It can be
opened even when a market-data provider is unavailable because the journal is
served from the local audit store.

CAISO uses `market=CAISO` and a location such as `sp15`, or an exact PNode in
the `location` parameter. NYISO uses `market=NYISO` and one of eleven zone
keys, such as `nyc`, `longisland`, `capital` or `west`.

## Plan request

```json
{
  "workload": {
    "model_key": "<catalogue-model-key>",
    "task": "training",
    "precision": "bf16",
    "tokens": 1000000000,
    "accelerator_count": 8,
    "pue": 1.2,
    "system_efficiency": 0.85,
    "memory_mode": "zero3",
    "training_state_bytes_per_param": 16,
    "activation_buffer_headroom": 0.2,
    "context_length": 8192,
    "batch_size": 8,
    "kv_precision": "bf16",
    "calibration_stack": ""
  },
  "planning": {
    "deadline_hours": 24,
    "cost_weight": 0.5,
    "carbon_weight": 0.5,
    "delay_weight": 0,
    "max_cost": null,
    "max_carbon_kg": null,
    "max_delay_hours": null
  },
  "device_keys": ["h100-sxm", "a100-80-sxm"]
}
```

`device_keys` is optional. Omitting it searches the complete hardware
catalogue. Training-only and inference-only fields may remain present because
the estimator uses only the fields relevant to the selected task.

The three `max_` fields are optional hard constraints. A qualifying signal is
required when its cap is active, and a window outside any cap is removed before
weighted ranking.

`delay_weight` counts the hours until the job finishes. `max_delay_hours` and
the `delay_hours` in the response count the hours until it starts.

`power_caps` is an optional top-level list, for example `[0.85, 0.7]`. Each
device is then also tried at those fractions of full accelerator power. Full
power is always tried too. Up to six values from 0.6 to 1 are accepted, and
leaving the list out changes nothing. See
[Power limits](planner.md#power-limits).

`accelerator_hour_cost` is an optional top-level number of at least 0, in the
market's currency. It prices the time accelerators are held until the job
finishes. Each option then has a `hardware_time_cost`, and a `total_cost` with
electricity added, which is what the plan is ranked on. `max_cost` still limits
electricity only.

`calibration_stack` is optional. When it exactly matches a validated local
profile for device, model, task, precision and accelerator count, the server
uses measured median throughput and IT power. Otherwise it falls safely back
to the catalogue estimate. See [`calibration.md`](calibration.md).

## Plan response

The response includes:

- `algorithm: exact-enumeration-v1` and contract/product versions;
- the complete echoed workload and planning configuration;
- market, location, currency, price/carbon labels and provenance;
- the selected hardware, start, finish, runtime, IT power, PUE, facility
  energy, cost, carbon, delay, score and Pareto status;
- `power_limit` on each option: `null` at full power, otherwise the cap and
  its effect on throughput, IT power and energy per unit of work, all
  `ESTIMATED`;
- up to 100 ranked alternatives, the total feasible count and rejected
  candidate reasons.
- an untruncated `candidate_snapshot` of the feasible hardware inputs used for
  later realised scoring, even if calibration files change afterwards.

Every successful API plan also returns `decision_id`. The server stores the
exact request, response and decision-time signal snapshot in
`data/cache/audit.sqlite`. This generated local database is excluded from git.
A realised score can be attached later by the backtesting pipeline without
altering the original decision record.

The score endpoint accepts `realised_points`, each with `timestamp`, `price`
and `carbon_intensity_g_per_kwh`. It reconstructs the original candidates from
the stored request and forecast snapshot, keeps the chosen start fixed, then
stores realised performance versus immediate execution and the hindsight
oracle. It cannot revise the original decision.

The API fails closed on an unknown model or device, invalid constraints,
missing required signals, timestamp gaps and mixed currencies. Request bodies
are limited to 64 KiB.

## Measured evidence registry

`POST /api/v1/evidence/observations` accepts one `workload-evidence-v1`
observation. A run ID is immutable: replaying the identical record is
idempotent, while changing a record under an existing ID is rejected. Serious
or critical thermal runs are rejected. Three exact-fingerprint observations
produce a stable profile ID in the ignored local SQLite evidence store.

Every observation explicitly identifies its energy method, scope and
provenance. Supported combinations are calibrated external device-input
metering, Apple CPU/GPU/ANE subsystem estimates and integrated NVIDIA board
power. Apple subsystem estimates cannot be ranked against another device.
Energy Impact, duration and battery percentage are not accepted as watt-hours.

A portfolio variant may provide `evidence_profile_id`. The server then derives
model/version, precision, compute unit, hardware, runtime, IT power, memory,
quality score and evaluation version from the stored profile. Conflicting
client values are rejected. Assignment output includes profile ID, sample
count, energy method/scope and robust throughput/energy variation.

A job may instead set `auto_evidence_profiles: true`. The server ignores
editable variants and creates candidates from every stored profile with the
same workload class, run mode and work unit. It applies the quality floor
before comparing hardware, model, precision, time and energy supply. Eligible
variant counts are returned by job. Scores from different evaluation-suite
versions are never ranked against one another.

## Portfolio request

The Overview page at `/` submits one or more jobs. Every execution
variant carries model/version, run mode, precision, compute unit, memory fit,
an explicit quality score and evidence provenance. Estimated quality is
rejected by default unless `require_measured_quality` is false.

```json
{
  "facility": {
    "max_power_kw": 200,
    "site": {
      "site_id": "facility-1",
      "name": "AI facility",
      "latitude": 51.5074,
      "longitude": -0.1278,
      "grid_connection_id": "operator-connection-1",
      "time_zone": "Europe/London"
    },
    "base_load_kw": 60,
    "pue_profile": 1.12,
    "energy_priority": "renewable",
    "energy_sources": [{
      "source_id": "dedicated-wind",
      "name": "Dedicated wind supply",
      "kind": "wind",
      "availability_kw": [80, 100, 120, 90],
      "confidence": 0.9,
      "cost_per_mwh": 12,
      "carbon_g_per_kwh": 0,
      "renewable": true,
      "carbon_free": true,
      "delivery_type": "dedicated_wire",
      "latitude": 52.1,
      "longitude": -0.4,
      "grid_connection_id": "wind-export-1",
      "delivery_loss_fraction": 0.025,
      "dispatchable": false,
      "provenance": "OPERATOR_FORECAST"
    }],
    "battery": {
      "capacity_kwh": 100,
      "max_charge_kw": 50,
      "max_discharge_kw": 50,
      "round_trip_efficiency": 0.9
    },
    "max_total_cost": 500,
    "max_total_carbon_kg": 1000
  },
  "jobs": [{
    "job_id": "speech-evaluation-17",
    "workload_class": "speech_transcription",
    "run_mode": "evaluation",
    "earliest_delay_hours": 0,
    "deadline_hours": 12,
    "work_amount": 36000,
    "work_unit": "audio_seconds",
    "utility": 5,
    "minimum_quality": 0.85,
    "mandatory": true,
    "checkpointable": false,
    "checkpoint_count": 1,
    "require_measured_quality": true,
    "variants": [{
      "candidate_key": "speech-evaluation-17:device-a:int8",
      "hardware": "Device A",
      "model_id": "speech-model-a",
      "model_version": "2026.08",
      "precision": "int8",
      "compute_unit": "neural_engine",
      "runtime_hours": 1.4,
      "it_power_kw": 28,
      "pue": 1.18,
      "memory_required_gb": 4.2,
      "memory_available_gb": 16,
      "quality_score": 0.91,
      "quality_provenance": "MEASURED",
      "evaluation_suite": "operator-speech-eval",
      "evaluation_version": "2026.08",
      "hardware_provenance": "MEASURED"
    }]
  }]
}
```

The exact pilot objective first maximises completed operator utility. With an
energy profile, `energy_priority` then selects renewable-first,
carbon-free-first, operational-carbon-first or electricity-cost-first
lexicographic ranking. Mandatory jobs may not be omitted. Unlike useful-work
units are reported separately. Facility power, base demand and time-varying
PUE are enforced in every occupied half-hour, and total cost/carbon caps are
hard constraints. Quality, memory and deadline feasibility are checked before
energy ranking.

The response reports assignment-level source energy, renewable and carbon-free
match, grid and battery energy, interval dispatch, source accounting and an
earliest-feasible run counterfactual. Explicitly checkpointable jobs can be
expanded into two to 24 ordered chunks; non-checkpointable work remains
continuous. See [`energy-dispatch.md`](energy-dispatch.md) for the physical
claim boundary, dispatch order, full input schema and current limitations.

`spatial_precision` reports the exact physical facility separately from the
provider scope of price and carbon. Source accounting includes origin
coordinates, grid-connection identity, great-circle distance, declared loss
fraction and lost kWh. Coordinates do not upgrade a national, regional, zonal
or balancing-area signal to site-level measurement.
The same object distinguishes `decision_interval_minutes` from
`provider_native_resolution_minutes`; US hourly observations are not
misrepresented as independent half-hour measurements.

The endpoint currently uses one selected market/location context per request.
The core portfolio engine supports multiple facility candidates, but a future
multi-region API must also define currency conversion and data residency rules
before it can rank cross-market placements.

### Power limits in a portfolio

`power_caps` at the top level applies to every job. A job can set its own
`power_caps`, and `[]` keeps that job at full power. Each limit adds one copy
of every variant, with `@cap85` or similar on the end of its key, so large
queues reach `max_search_combinations` sooner. `eligible_variant_counts` still
counts the variants that were sent.

`earliest_run_counterfactual` is the same work at full power. If the work
only fits the site's power when limited, the comparison uses the limited work
and `full_power` is `false`.

## Splitting jobs into sections

`"split": true` at the top level adds a `sections` block to the portfolio
response. Each job is cut into sections with a time, an energy coefficient
relative to the job's average power and a rank, and each section is placed in
its own window. `split_objective` is `cost` (default) or `carbon`. The
whole-job schedule is still returned. `checkpoint_count` above 1 cannot be
combined with `split`.

Optional fields on each job:

| Field | Meaning |
|---|---|
| `workload_type` | Type whose split rules and default profile apply. Defaults from `run_mode` |
| `checkpointable` | Overrides the type's own flag |
| `section_hours` | Section length, rounded up to whole half-hours |
| `section_count` | How many sections to cut the job into, or `"max"`. Used instead of `section_hours`, which then only sets the checkpoint spacing. Counts above the job's limit use the limit |
| `power_limit_supported` | `false` keeps the job at full power and changes only its timing. Use it for hardware with no power limit setting, such as Apple chips |
| `plan_mode` | `move` (default) lets sections wait, pause or change order. `keep_running` starts the job as soon as it can and never pauses it, so only its power changes. `price_limit` runs it only while the grid price is at or below the job's own `price_limit`. `auto` picks one of the first two |
| `price_limit` | The highest price per MWh the job may run at, in the market's currency. Needed by `plan_mode` `price_limit`. With another `plan_mode` it is only compared |
| `restart_hours` | Time added when an ordered job resumes after a pause |
| `section_profile` | List of `label`, `share` and `coefficient`, replacing the default profile. `power_profile` is optional and names the slowdown curve: `compute_bound`, `memory_bound` or `mixed` |

Training keeps its order and pauses only between sections. Inference,
rendering and data processing sections can move freely. Other work stays
whole. Default profiles are ESTIMATED. Several jobs are placed one after
another, so the result is not proven best across jobs. The planner also starts
from the whole-job schedule and keeps only changes that improve it, so with
`split_objective` `cost` the split schedule never costs more.

With a site profile, sections are placed by what the power would cost at the
site: generation left after the base load first, then the grid. The battery is
counted in the totals but not in each section's cost.

### How many sections

Each job in the response has `section_limit`, the most sections it can
usefully have, and `power_steps`, the stretches of different power in its
profile. Every change of power of 1% or more is its own section, down to one
minute. Steady work is cut to ten minutes at the shortest, because prices
change every half hour. The limit never passes 288, which only jobs over two
days reach. A job that cannot be split has a limit of 1. Asking for fewer
sections than there are changes of power joins the ones that differ least.

An ordered job can change power at any section, but it only pauses at a
checkpoint or between phases.

### Power for each section

`section_power_levels` at the top level, for example `[0.85, 0.7, 0.6]`, lets
the planner choose a power limit for every section together with its start.
Full power is always tried too. It needs `split` and cannot be combined with
`power_caps`, because both slow the accelerators.

Each section then returns `power_level`, `it_power_kw` and `hours`, with the
limit's effect included. `coefficient` and `energy_rank` still describe the
section at full power. `timing_total_cost`,
`timing_total_energy_kwh` and `timing_total_carbon_kg` give the best schedule
at full power, so the saving from timing can be told apart from the saving
from lower power. They are null when the jobs only fit at lower power.

Power is only turned down when that makes the whole schedule better. For one
ordered job the search covers every level and start. A job whose sections can
move freely is placed exactly when it has few enough different sections, and
`exact` is then true. A larger one is improved a few sections at a time, and
queues of several jobs one or two jobs at a time. Neither is proven best.
The curves are ESTIMATED. The value of accelerator time is not counted.

Overview asks for this with every schedule and can show either version.

### Keep running, or move sections

Training runs in a fixed order, so there is nothing to rearrange. With
`plan_mode` `keep_running` it runs without a break and `section_power_levels`
sets how hard it runs at each price. It takes longer than full power, still
meets the deadline and never costs more than running at once. `auto` picks this
for jobs with a fixed order, and `move` for jobs whose sections are free, for
hardware with no power limit setting, and when no power levels are given.
When planning for cost, `auto` also keeps a job running if moving it would save
less than 0.01 more, in the market's currency, and finish later. Each job says
so in `waiting_saves_little`, which is worked out when `plan_mode` is `auto` or
`compare_plan_modes` is true.

`"compare_plan_modes": true` at the top level adds `mode_options` to each job:
`cost_saved`, `hardware_cost_added`, `time_factor` (1.2 is 20% longer running),
`running_hours`, `pauses` and `finishes_later_hours` for each way, against
running now at full power. A job that gives a `price_limit` has a third row for it.
Each job is planned alone for this, so in a queue the figures can differ from
the schedule. Nothing sets the power of a real job section by section yet.

### Set a price limit

With `plan_mode` `price_limit` a job runs in every hour it is allowed to where
the grid price is at or below its `price_limit`, and is idle above it. A job
that can pause does so and pays `restart_hours` each time. One that can't runs
in one go. `section_power_levels` can still turn its power down. If the limit
leaves too few hours before the deadline, the job runs up to the lowest price
that meets it, which is returned as `price_limit_used`.

### Missing carbon

Plan and portfolio responses carry `carbon_available`. When it is false, the
plan ranked on price alone, carbon results are null and `carbon_note` says so.
A request with a carbon limit is refused.

## Boundary before remote deployment

This is a local integration surface, not a remotely exposed service. A remote
deployment would require authentication, authorisation, tenant isolation,
rate limits, a production audit store, encrypted secrets, execution policy and network
hardening. Binding this development server to a public interface is not a
substitute for those controls.

## Saved devices, model setups and datasets

A job on Overview is one model setup, one dataset and one device. All three are
saved on the Components page and kept in `data/devices.json`,
`data/model-setups.json` and `data/datasets.json`, or the files named by
`SAVED_DEVICES`, `SAVED_MODEL_SETUPS` and `SAVED_DATASETS`. None is committed.

| Request | What it does |
|---|---|
| `GET /api/v1/devices` | Lists saved devices, then this computer, then the example |
| `GET /api/v1/model-setups` | Lists saved model setups, then the examples |
| `GET /api/v1/datasets` | Lists saved datasets, then the examples |
| `POST` to any of these | Saves one. With `id` it changes that one |
| `POST` to any of these with `/delete` added | Deletes the one with this `id` |
| `POST /api/v1/datasets/measure?name=` | Counts a dataset file sent as the request body |
| `POST /api/v1/datasets/link` | Counts the dataset at a `url`, from Hugging Face or GitHub |
| `POST /api/v1/devices/estimate` | Gives the runtime, power, memory and stages of a job, from `device_id`, `setup_id` and `dataset_id` |

A device has a `name`, an `accelerator` (a catalogue key), a `count`, and
optionally a `cpu` and `cpu_count`. Chips with the CPU built in ignore `cpu`.
Apple chips also take `memory_gb`.

A model setup has a `name`, a `model`, a `method` (`training`, `fine_tuning`,
`lora`, `inference` or `evaluation`) and a `precision`. It can also have
`passes`, `batch_size`, `sequence_length`, `accelerators` (how many of the
device's accelerators to use, all of them if left out) and `goal`, a note of what
a model should learn.

`inference` runs the model over the dataset. With `answer_tokens`, the longest answer
allowed, it writes one answer to each example. `goal` is then what it is asked to do
with each, up to 2,000 characters, and `sequence_length` cuts long examples. Without
`answer_tokens` every token in the dataset is counted as written by the model, which
is for planning only. `batch_size` is how many answers it writes at once. `evaluation` counts them as read,
which is far quicker. On Apple chips both come from tests on an M5: writing was 6%
out on average and reading 11%. Jobs that answer a dataset were tested on their own,
as the README says. Other makers' chips use their published memory speed.

Either can have `trained`, the `id` of a training from `GET /api/v1/trained-models`,
to use the model it made in place of the published one. That request lists the
trainings on this computer whose model is still here.

`GET /api/v1/runs/{id}/answers/measure` counts what a finished run wrote, as
`datasets/measure` counts a file. The run's `id` can then be one of the `files` in a
dataset's `own`, with `text`, `answer` or both as its `columns`. The answers stay with
the run when the dataset is deleted.

The first time, the estimate takes every answer to be as long as `answer_tokens`
allows, so most jobs end sooner. After a job has finished, the same model with the same
`goal` and data is estimated from how long its answers were.

A dataset has a `name`, the number of `examples`, the average `tokens_each`,
and optionally `test_share` (0 to 0.5, held back for testing), a `note` and the
name of the `file` it was counted from. A Hugging Face dataset also has a `link`,
with its `dataset`, `config`, `split` and the `columns` to use. One with a
copy of its text on this computer has `own` instead.

`kind` is `text` (the default), `images` or `sound`. Images and sound need only
`name` and `examples`, because the model sets how many pieces each image or
10-second clip is read as. The model has to read the same kind of data, and `lora`
is only for text. These jobs can be planned with but not trained on from here. On
Apple chips their figures come from 118 short tests with made-up data on an M5: time
was 4% to 6% out on average and at worst 16%. Reading images or sound from the disk
is not counted, and neither are networks built from convolutions.

The examples include well-known public datasets, from GSM8K (7,473 questions) to
FineWeb (18.5 trillion tokens). Only their name, size, `licence` and `page` are
kept, and no data is downloaded. The sizes come from Hugging Face or the
dataset's own page, as noted in `hardware/saved.py`. Those with a `link` can be
trained on from here. The web-sized ones are for planning only.

`datasets/measure` reads CSV, TSV, JSONL, JSON, TXT and Parquet, and gives the
number of `examples` and the estimated `tokens` in each column. `use` marks the
columns that look like text. Tokens are estimated at four bytes each. The true
number depends on the model's tokenizer. The file is counted by the program on
this computer. Parquet needs `pyarrow` (`pip install -e ".[parquet]"`).

With `&keep=1` the text of each example is also copied to `data/training/own`, so
a model can train on it. The reply's `copy` is its name, or `null` if there was
more than 1 GB of text. Save the dataset with `own`, holding the `files` (a list of
those names) and the `columns` to read. The copy is deleted with the dataset, or
after a day if no dataset was saved.

Each column has `tokens`, its total, and `squares`, the sum of each example's
tokens squared. Together they show how uneven the lengths are. The Components page
turns them into the `spread` of a saved dataset, which decides how much text is
lost when long examples are cut.

`datasets/link` gives the same figures without a file. For a public Hugging Face
dataset they come from the size and text lengths it publishes, so nothing is
downloaded. A single GitHub file is read as it arrives and not kept. No other
sites are opened.

### How a job is worked out

- For training, `runtime_low_hours` and `runtime_high_hours` are the range around
  `runtime_hours`. Once 8 runs have finished on the device, the range is how close
  8 in 10 of the latest 40 were to today's estimate, and never less than 5%.
  `range_runs` is how many runs that is. Before that it is a judgement: 25% with a
  scan of the chip, 40% from a similar chip, 60% from published figures. Plans on
  Long jobs keep time free for the longer end when the deadline allows it.
- Tokens are examples x length x passes. Examples longer than the sequence
  length are cut to it.
- Training uses the same formula as Plan work. LoRA is counted as two thirds of
  that work, and testing as one third for each token. On Apple chips testing has
  been measured: a fifth of that work, at 19% more power than LoRA training.
- Full training on Apple chips has its own rule, from 141 short tests on an M5.
  Every batch ends by updating all the weights, which takes as long as about 800
  tokens and draws little power, so small batches take much longer for each token.
- Testing runs after each pass, or 20 times if there are more than 20 passes.
- Training memory is 16 bytes for each trained parameter. On Apple chips
  full fine-tuning has been measured: 4.85 copies of the weights while they are
  updated, or 3.5 copies plus the batch, whichever is more. LoRA is counted as
  the model itself plus 1% of its parameters being trained. The larger of 20%
  or the batch's layer inputs is added. On Apple chips the batch is counted
  from its longest example, taken as twice the average, using memory measured
  on an M5.
- `section_profile` lists the stages: loading, then training and testing in
  turn. Loading time and power are estimates. So is the power of testing, except
  on Apple chips.
- `may_have_no_fan` is true for a job over 10 minutes on a chip that is also sold in
  the MacBook Air or iPad. They slow down once hot: an M2 iPad Air took 1.52 times as
  long. The estimate is for a cool chip.
- `basis` says where training speed and power come from: `scan` for a scan of
  this chip, `similar` for an Apple chip using the M5's figures, or null for
  the catalogue.
- On Apple chips each layer adds as much time as 24,000 more parameters would
  for each value of the model's width. An Apple chip that has not been scanned
  gets its speed against the M5 from public results for its GPU cores, in
  `hardware/catalogue.py`. Those runs read text and did not train. M1 to M4 chips
  are then counted as 9% faster, and as slowing down less with long text, from
  the same training tests on an M5 and an M2 iPad Air. Wider models draw more
  power, and so do batches with fewer tokens in them. These come from eight models trained on one
  M5, so they are a starting point for other Apple chips.
- A separate CPU is added at 30% of its working range, which is an assumption.
  It adds power but does not change the runtime.

`run` is null unless the device is this computer. Otherwise `ok` says whether the
job can be trained here, and `reason` says why not.

`changes` lists what the job would take with a different `device_id`, `setup_id`
or `dataset_id`, quickest first and only where it fits. Send `most_examples` to
use only part of a dataset. Its rows are then taken from all through the dataset.

`fits` lists the setups that fit this device and the devices that fit this
setup. If the job cannot run, `estimate` is null and `problem` says why.

## Runs on this computer

A job that fine-tunes, runs or tests a model on this Mac can be started from Overview, on its schedule or
straight away. It works on the MusicCaps example, the known datasets that have a
`link`, any text dataset added from a Hugging Face link, and files with a kept copy,
with these models:

| Name to download | Model | Files | Licence |
|---|---|---|---|
| `smollm2-135m` | SmolLM2 135M | 0.3 GB | Apache 2.0 |
| `smollm2-360m` | SmolLM2 360M | 0.7 GB | Apache 2.0 |
| `qwen25-0.5b` | Qwen2.5 0.5B | 1.0 GB | Apache 2.0 |
| `qwen3-0.6b` | Qwen3 0.6B | 1.5 GB | Apache 2.0 |
| `tinyllama-1.1b` | TinyLlama 1.1B Chat | 2.2 GB | Apache 2.0 |
| `qwen25-1.5b` | Qwen2.5 1.5B | 3.1 GB | Apache 2.0 |
| `smollm2-1.7b` | SmolLM2 1.7B | 3.4 GB | Apache 2.0 |
| `qwen3-1.7b` | Qwen3 1.7B | 4.1 GB | Apache 2.0 |

- `lora` and `fine_tuning` train the model, with a test after each pass.
- `inference` writes an answer to every example. New examples start as others end, so
  the chip is not kept waiting by the longest answer. Each finished answer is written
  to disk. A long pause drops the model from memory, and the answers it was part way
  through are written again from the start. A model with a chat format gets the
  instruction and the example as a message. The others get them as plain text, and
  their answers end at the first empty line, because they do not say when they are done.
- `evaluation` reads every example and gives the average error for each token. Nothing
  is written or learned.

Linked data is held in memory and never saved. A dataset of up to 40 MB is read whole
before training starts, from the Parquet copy Hugging Face keeps of it. This needs
`pyarrow`. Any other is read a hundred rows at a time as it is needed, and the first
50 million characters stay in memory for later passes. A larger dataset needs a
network connection for the whole run. If Hugging Face
is busy or the connection drops, it tries again for up to two minutes. Hugging
Face refuses requests for a while after too many, so a small model that gets
through its data quickly can stand waiting for part of the run.

It needs the training library and the files. Without a name, the second command
gets Qwen2.5 0.5B. Give one or more names for other models, or `all`:

```
pip install -e ".[apple]"
python -m training.files
python -m training.files smollm2-360m tinyllama-1.1b
```

| Request | What it does |
|---|---|
| `GET /api/v1/runs` | The latest run: what is training on what, its status and progress, power now, when it should finish (`finishes`), an example it is learning from, the error so far, and time and energy for each stage. `history` lists every finished one, each with its time, energy, speed, memory and `money` next to the estimate. `totals` adds up `money` over all of them, by currency |
| `POST /api/v1/runs` | Starts one, from `device_id`, `setup_id`, `dataset_id`, `job_id`, `pue` and the plan's `sections` (`start` and `hours`), or `now` |
| `POST /api/v1/runs` with `carry_on` | Goes on with the run of this id, if it was stopped or ended by itself and saved something (`can_carry_on`). The new run takes over the answers it had (`kept`) or what it had learned, and does the rest, starting now. `before` is the share of the job done before it |
| `POST /api/v1/runs/stop` | Stops the run with this `id` |
| `GET /api/v1/runs/<id>/answers` | The answers a run wrote, as a CSV file with the `row`, its `text` and the `answer`. It also works while the run is going |

`results` in a run has how many `examples` are done, the tokens `read` and `written`,
how many answers were `cut` at the longest allowed, and the `error` of a test.

A separate program does the work, so it carries on if the page or the
server is closed. It saves and pauses when a section is done, and drops the
model from memory if the gap is over five minutes. It trains at the same speed
after a pause as before it. It keeps the Mac awake, but a
Mac on battery with its lid closed still sleeps. One run can go at a time, and a
stopped run cannot be carried on. Runs are kept in `data/runs/`.

Energy comes from the chip's own counters and needs no password. It covers the
GPU of the whole Mac and the CPU of the training program. Memory, storage and
the power supply are left out. The two text samples are not counted.

`money` has the `cost` of the electricity a run used, `cost_now` for the same
work done straight away at full power, and `saved`, the difference. The energy
is measured. `cost_now` is worked out, because it did not happen: the same energy
is moved to start when the run was started, with no pauses and without loading
the model again after them. Each hour has the published day-ahead price known
when the run started. An hour without one uses the stored market price
(`stored`), then a forecast (`estimated`). If an hour has no price at all, the
figure is null and the run is left out of the totals. Runs with no energy reading
are left out too.

Finished runs also correct the next estimate for the same method on the same
device. `devices/estimate` gives this as `learned`: the number of `runs` behind
it, and how many times longer (`time`) and more powerful (`power`) jobs are now
taken to be than the estimate alone says. Up to 20 of the latest runs count, by
their middle. They count for less the more they differ from each other, and for
nothing if chance could explain what they show. One run changes nothing, and no
run counts as more than twice or less than half its estimate. Runs of under a
minute are left out. `every_model` is true where runs of every model count, which
is on chips where the differences between models have been measured. On other
chips only runs of the same model do. Runs made before a change that made the
trainer quicker are left out.

## The cost of hardware time

A device's `hourly_cost` is what an hour of one chip is worth, electricity not
included, in the market's currency. It is optional. The estimate returns
`hardware_cost_per_hour` for all the chips the job uses, and a portfolio variant
takes the same field.

With it set, plans rank on electricity plus hardware time. Time counts from when
a job could first run until it finishes, waiting included. A job then waits or
slows down only when the electricity saved is worth more. Running everything as
soon as possible is always one of the schedules compared, so when ranking by cost
the section schedule never costs more than that in total, as long as running now
is within any cost and carbon limits given.

`total_cost` is still electricity alone, and so is `max_total_cost`. Hardware
time is in `total_hardware_cost`, given for the schedule, the sections and the
"running now" comparison. With no hourly cost, plans rank on electricity alone
and Overview says how cheap an hour has to be for the plan to pay.

## Hardware scans

A scan of a Mac takes about 35 seconds. It measures matrix speed, memory speed,
and the speed and power of a short burst of real training. Run one from
Components, or with `python -m hardware.quick_scan`.

| Request | What it does |
|---|---|
| `GET /api/v1/hardware-scan` | This computer's hardware, its known figures, and whether a scan is due and why |
| `POST /api/v1/hardware-scan` | Starts a scan, or with `allowed` sets whether one that is due starts by itself |

A scan belongs to one exact kind of hardware: chip, GPU cores, memory, power
limit and how many. When to scan:

| Situation | What happens |
|---|---|
| New hardware | One scan now and one after 20 hours |
| Known from another computer | One scan here. If it agrees, no more are needed |
| It does not agree | One more scan, and the known figure then includes this computer |

Agreeing means within 5% for matrix and memory speed, 10% for training speed and
15% for power. Each computer counts once, by the middle of its own scans.

Scans are kept in `data/scans.json` under a random computer id, and nothing is
sent anywhere. Scans from other computers are read from `data/shared-scans.json`
if it exists, in the same form: `{"scans": [...]}`.

Training estimates on Overview use the scans for the same chip. An Apple chip
with no scan starts from the M5's figures. Other hardware uses the catalogue
until it has scans. NVIDIA cards cannot be scanned from the app yet.

## Best combination

`POST /api/v1/combinations` ranks every saved device, batch size and way of running
one job, by electricity plus hardware time. Send the `device_id`, `setup_id`,
`dataset_id` and optional `most_examples` of the job, and as `request` what
`/api/v1/portfolio` would be sent for it, with one job.

| In the answer | Meaning |
|---|---|
| `best` | The one suggested. Waiting has to save at least 0.01 in the market's currency, and another device at least 1% as well |
| `now` | Starting the job as asked straight away, with no plan |
| `as_asked` | The best way to run it on the device asked for |
| `batch` | A cheaper batch size, or null. It is never the one suggested, because it can change what the model learns |
| `combinations` | All of them, cheapest first |
| `left_out` | Devices the job does not fit, or would be late on |
| `hardware_compared` | False if a device suggested in place of another has no cost of an hour set, so only electricity was compared |

The model, the data, the number of passes and the training method are never changed.
The example device is only used if the job already names it. A larger
batch takes less time and power, and more memory.

## Long jobs

Plans one job up to 30 days ahead on GB prices: published ones while they last, then
the app's own estimates (`docs/price-forecast.md`).

| Request | What it does |
|---|---|
| `GET /api/v1/long-jobs` | Every saved job with its plan, and how past forecasts did |
| `GET /api/v1/long-jobs/unseen` | How many plan changes have not been looked at |
| `POST /api/v1/long-jobs/plan` | Plans a job without saving it |
| `POST /api/v1/long-jobs/save` | Plans and saves it. It is then checked every 20 minutes |
| `POST /api/v1/long-jobs/start` | `{"id"}`. Starts a saved training job on this computer, which waits and pauses as planned |
| `POST /api/v1/long-jobs/end` | `{"id"}`. Stops the training itself. In a batch, the models after it do not start |
| `POST /api/v1/long-jobs/report` | `{"id", "done_hours"}`. Says how much is really done, and plans the rest again |
| `POST /api/v1/long-jobs/seen` | `{"id"}`. Marks its changes as looked at |
| `POST /api/v1/long-jobs/stop`, `remove` | `{"id"}`. Stops keeping the plan up to date, or deletes it. A training that has started carries on |

```json
{"name": "Fine-tune", "work_hours": 100, "power_kw": 100, "days": 14,
 "risk": "balanced", "power_levels": [0.85, 0.7, 0.6],
 "restart_minutes": 15, "hourly_cost": 2.5}
```

Only `work_hours`, `power_kw` and `days` are needed. `risk` is `safe`, `balanced` or
`saving`. `power_levels` are the lower power limits the plan may use. For a training
job on this computer, send `training` with `device_id`, `setup_id` and `dataset_id`
in place of the hours and the power.

For several jobs that run one after another, send them as `jobs`:

```json
{"name": "Tonight", "days": 1, "training": {"keep_order": false, "jobs": [
  {"device_id": "detected-1", "setup_id": "example-small", "dataset_id": "example-music"},
  {"device_id": "detected-1", "setup_id": "example-small", "dataset_id": "example-gsm8k",
   "most_examples": 2000}]}}
```

A job that runs or tests a model can use what an earlier one in the list learned: give
it `after`, the earlier job's place, counting from 0. Both need the same `model`. It
always runs after that job, and is left out if that job does not finish. If its setup
has no `goal`, the model is shown each example with nothing added, as in training.

A job can also have the answers an earlier job writes as its data: give it `reads`, that
job's place, in place of a `dataset_id`. A job that trains then reads each example with
its answer, and any other job reads the answers alone. The plan takes the answers to be as
long as they were last time, or as long as they can be. Once they are written, the job is
estimated again from their real number and length, but keeps the hours it was given.

It takes from 2 to 12. All the work is planned as one job, which picks the half-hours.
The jobs are then put in the order that costs least in those half-hours, unless
`keep_order` is true. No other order allowed costs less there. The half-hours themselves are
picked from the average power of all the jobs, which is close to the best but not
always it: on 6,142 made-up batches at real past prices, the plans cost 25.4% less than
starting at once, and the best possible 25.6% (`scripts/check_batch_plans.py`).
`jobs` in the answer has each one in the order it runs, with its times, price, cost
and progress. A job that has begun keeps its place when the plan changes.

The answer has `cost`, the likely range in `cost_low` and `cost_high`, and `at_once`,
the electricity cost of starting now at full power. `waited_hours` is how much later
the plan finishes than that. The plan is worth it if

    at_once - cost > hourly_cost x waited_hours

where `hourly_cost` is what an hour of all the hardware is worth. With one given, the
plan already counts it, and `hardware_more` is the right-hand side. Left out or null,
it is not counted, and `asked.hourly_cost` in the answer is null.
