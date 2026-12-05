# Quality-constrained routing

Hardware is not chosen from how hard a prompt seems. A fixed model with the
same token shape needs the same FLOPs and memory bandwidth whatever the prompt
is about. Routing works in this order instead:

```text
workload class
  -> measured quality floor
  -> eligible model deployments
  -> memory and deadline feasibility
  -> hardware, facility and half-hour optimisation
```

The portfolio planner (`portfolio_response` in `app/api.py`) implements this
policy boundary through each job's `minimum_quality` and
`require_measured_quality`. Each candidate must carry a
normalised score from one named, versioned evaluation suite for the requested
workload class. Scores from different suites or versions cannot be compared.
Measured quality evidence is required by default. Estimated evidence is used
only when the caller opts in explicitly.

The planner first rejects deployments below the quality floor. It then passes
only eligible deployments to the exact planner described in
[`planner.md`](planner.md), so cost or carbon optimisation cannot pick a
cheaper model that fails the quality requirement.

There is no prompt classifier and there are no built-in benchmark scores.
Scores have to come from a versioned evaluation run for the customer.
