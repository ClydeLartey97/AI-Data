# Workload types and the general orchestration layer

The scheduler is not limited to AI. It decides which computing work runs
where, when, and on which electricity supply. The work can be AI training or
inference, 3D rendering, HPC simulation, ETL, or anything else that uses power
and has some flexibility about when it runs.

## Why this needed little change

Most of the scheduler never depended on the work being AI:

- `core/portfolio.py` schedules a `PortfolioJob`: `work_amount`, `work_unit`,
  `utility`, `earliest_start`, `deadline`, `depends_on`. No models, no tokens.
- `core/planner.py` places a `PlanningCandidate`: `runtime_hours`,
  `it_power_kw`, `pue`. It does not know what the work is.
- `core/energy.py` already models solar, wind, hydro, nuclear, geothermal,
  biomass, gas, coal, oil and grid supply, with battery storage, contractual
  delivery (PPA) and per-interval dispatch.

The AI assumptions lived above those, in `core/workload.py`'s two-value `Task`
enum, in the estimator, and in the interface. So this extension adds a layer
and changes no scheduling logic. The planner sees the same inputs as before.

## Structure

```
core/workload_types.py   types, fields, flexibility, resources, compilers
core/objectives.py       named objectives -> planner weights, or a refusal
```

### Adding an eighth workload type

Add one `WorkloadDefinition` to `DEFINITIONS`: a label, its type-specific
fields, and optionally a deriver that turns those fields into duration, power
and work amount. Nothing else changes - not the planner, not the portfolio
scheduler, not the API, and not the interface, which builds its form from
`FieldSpec` rather than from hand-written markup per type.

### The seven types

| Type | Work unit | Duration derived from |
|---|---|---|
| `ai_training` | optimizer_steps | caller |
| `ai_inference` | tokens | caller |
| `rendering` | frames | frames x seconds / parallel workers |
| `hpc` | core_hours | core-hours / cores |
| `data_processing` | gigabytes | dataset / throughput |
| `batch` | tasks | caller |
| `custom` | tasks | caller |

### Energy sources

Already present in `core/energy.py` before this work and unchanged: `solar`,
`wind`, `hydro`, `nuclear`, `geothermal`, `biomass`, `gas`, `coal`, `oil`,
`grid`, `other`, with delivery types `onsite`, `dedicated_wire`, `grid` and
`contractual` (the PPA case), plus `BatterySpec` for storage. A facility
declares any combination through `core/site_profile.py`.

## Two claims this layer refuses to make

Cheap electricity does not make hardware faster. A workload placed in a
cheap window takes exactly as long as it would in an expensive one. Every
`PlanningCandidate` compiled from one workload carries the same
`runtime_hours`, and a test asserts it. Work finishes sooner only if the
platform allocates more hardware or more power headroom - a capacity
decision, expressed through `ResourceRequest`'s min/max range and reported
separately as `headroom_available`.

A window with missing data is not a cheap window. Any interval without a
price disqualifies the whole window rather than being treated as free.

## Objectives

| Objective | Served by |
|---|---|
| Lowest electricity cost | planner weights (1, 0, 0) |
| Lowest carbon | planner weights (0, 1, 0) |
| Balanced | planner weights (0.5, 0.5, 0) |
| Custom weighted | caller-supplied weights |
| Maximum on-site renewable | refused - `core/energy.dispatch_energy` |

The last one refuses rather than approximates. Grid carbon and on-site
generation are different signals: a site can be at its cleanest *grid* hour
while its own array produces nothing, so serving "maximum renewable" with
carbon weights would answer a different question with a confident number.

## Status

Read-only recommendations only. This layer produces a recommended schedule
and a counterfactual saving. It launches nothing, defers nothing and cancels
nothing. `docs/commercial-readiness.md` remains accurate: workload execution
is Not built; security, reliability and deployment are Development.

Not production-ready, and nothing in this document should be read as
saying otherwise. What is demonstrated is what the tests demonstrate.
