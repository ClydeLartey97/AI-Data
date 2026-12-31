# Price forecast

Day-ahead prices are published for the next 19 to 43 hours. For jobs that have
longer than that, the app estimates GB prices for up to 30 days. Every estimate
has a range and says what it is based on.

## What it uses

| Input | Source | Reaches |
|---|---|---|
| Published prices | N2EX day-ahead auction, NESO data portal | today or tomorrow |
| Last 56 days of prices | the same | all 30 days |
| National demand forecast | NESO, 2 to 14 days ahead | about 14 days |
| Wind forecast, small farms | NESO, embedded wind | 7 days |
| Wind forecast, large farms | Elexon | the first day |

1. The usual pattern: how far each half-hour has been above or below the week's
   average in the last 28 days, weekdays and weekends apart. The price level
   moves from last week's towards the last eight weeks'.
2. The demand forecast: where demand is expected to be higher or lower than
   recent days, the price moves by as much as past prices did. The size of that
   move is learned from demand forecasts as they were published at the time.
3. The wind forecast: windy days are cheaper. How much is learned the same way,
   from wind forecasts as they were published. It covers the small wind farms on
   local networks, as a share of the most they can make, and stands in for wind
   across the country. Past a week it did not help, so it is not used there.
4. A second estimate for the first day only. It is learned again each time, from
   the last 112 days of prices, demand forecasts and large wind farm forecasts, so
   it follows the market as it is now. The price is the average of the two. With
   weights 60 days old most of the gain was gone, and past the first day there was
   no clear gain, so it is not used there.
5. The range: how far off the method was on past days it had not seen. It is
   set so that about 80% of real prices fall inside.

It does not know about power station failures or changes in gas prices, so it
misses sudden spikes. If the wind or demand forecast cannot be fetched, prices are
estimated without it and the page says so.

## How good it is

Tested on 1,536 days, July 2022 to November 2026, each forecast with only what
was known two days before. The share is how much of the saving from picking the
cheapest quarter of hours it found, where 100% is knowing every price.

| Days ahead | Average miss, per MWh | Share of the possible saving | Confidence shown |
|---|---:|---:|---|
| 1 | £14.2 | 89% | good |
| 2 to 3 | £18.0 | 83% | good |
| 4 to 7 | £21.8 | 72% | good |
| 8 to 13 | £29.5 | 66% | fair |
| 14 to 31 | £34.2 | 54% | fair |

The first three rows are from the 1,469 of those days, from 30 August 2022, that
could be scored with wind. On the same days without the second estimate the first
row is £16.1 and 88%. Without any wind the three are £17.7 and 86%, £19.4 and 81%,
and £22.5 and 71%.

The settings of the second estimate were chosen on days before September 2025. On
the 417 days after that it brought the first day from £17.0 to £15.3, and from 88%
to 90%. Four other forecasts were tried the same way and did not help: how much
power station capacity is available, how much of that is nuclear, how much the
cables to other countries can bring, and the spare capacity the grid expects.

Prices near £35 out on average are not good enough to predict a bill to the
pound a month ahead. They are good enough to tell cheap hours from dear ones,
which is what the plan needs.

The app also keeps each day's own forecast as it was made, in
`data/forecasts.sqlite`, and checks it when the real prices come out. The results
are under "How sure this is" on the Long jobs page. A forecast is never changed
after it is kept.

## What long jobs save

Past jobs at 100 kW, replanned every day as that day's prices came out, against
starting at once and not pausing. Lower power levels use the estimated slowdown
curves in `core/power_modes.py`, and hardware time is not counted.

| Job | Past jobs | Play it safe | Balanced | Biggest saving | Prices known in advance |
|---|---:|---:|---:|---:|---:|
| 24 h of work in 7 days | 97 | 41.7% | 42.4% | 42.8% | 46.8% |
| 100 h in 14 days | 96 | 30.5% | 32.7% | 32.9% | 37.2% |
| 200 h in 30 days | 71 | 33.6% | 35.4% | 35.4% | 42.2% |
| 500 h in 30 days | 71 | 16.6% | 16.8% | 16.8% | 20.5% |

No job missed its deadline, and plans changed 2 to 13 times each. One of the 71
jobs in the third row cost more than starting at once: by 12% on play it safe, 23%
on balanced and 30% on biggest saving. One in the last row cost 0.4% more on
biggest saving. No other job did. The risk setting
raises estimated prices before planning, so a safer setting does more of the
work while the price is known.

## Keeping a plan up to date

A plan saved on the Long jobs page is checked every 20 minutes while the app is
open. When new prices or forecasts come out, the rest of the job is
planned again. The new plan is used only if it saves at least 1p and 0.5% of what
the job would cost started at once. The deadline never moves. Each change is
kept with its reason, shown in the menu on every page, and sent as a
notification on a Mac.

## Training on this Mac

A training job that can run on this computer has a "Plan over days" button on
Overview. It opens the job on the Long jobs page with its hours and power filled
in from the app's own estimate. "Start on this plan" saves the plan and starts
the training, which waits and pauses as the plan says. The Mac has to stay
plugged in with its lid open. Only one training can be started at a time, and one
that is waiting counts.

At each 20 minute check the plan takes in how much the training has really done.
If it is more than about half an hour from the plan, the rest is planned again.
The training picks up a new plan by itself, also while it waits or is paused. If
the app is closed the training carries on with the last plan it was given.

## Other jobs

For any other job the app does not start or pause it, and assumes it followed
its plan. If it did not, enter the hours really done under "How much is done" and the rest is
planned again. A cluster controller that is following the plan does this by
itself. If the rest no longer fits before the deadline, it runs without pauses
and the page says how much will be left.

## Run it again

    python scripts/train_price_forecast.py          # measure
    python scripts/train_price_forecast.py --write  # and update core/gb_price_model.json
    python scripts/replay_long_jobs.py              # the savings table

Contains data published by the National Energy System Operator under the NESO
Open Data Licence. Contains BMRS data © Elexon Limited copyright and database right.
