# Feature definitions for the recorded-start baseline

All historical features use observations strictly **before `plan_date`**, the start of the forecast week. The same participant's future activity or target-hour steps/heart rate are never inputs. Forecast weeks and the original chronological participant-level splits are preserved.

## Time and personal history (six model inputs)

| Feature | Meaning |
| --- | --- |
| `hour` | Candidate window's start hour, 6 through 21 |
| `weekday` | Candidate day, Monday=0 through Sunday=6 |
| `history_7d` | Fraction of eligible observations at the same hour containing a recorded start in the prior seven days; needs at least three observed days |
| `history_28d` | Same-hour recorded-start fraction over the prior 28 days; needs at least twelve observed days |
| `prior_fraction_28d` | Fraction of all eligible candidate hours containing a start in the prior 28 days |
| `daytype_hour_rate_28d` | Smoothed same-hour rate for weekdays versus weekends over the prior 28 days |

The daytype rate is `(subgroup starts + 3 * same-hour prior) / (subgroup observed hours + 3)`. The same-hour prior falls back to the person's overall prior-28-day fraction when that hour has no observations. This feature does not separately model Monday versus Tuesday history. Missing historical summaries receive saved training medians.

## Wearable summaries (fifteen additional inputs)

For each signal below, calculate a mean over seven days, a mean over 28 days, and a sample standard deviation over 14 days. Column names are `mean_SIGNAL_7d`, `mean_SIGNAL_28d`, and `sd_SIGNAL_14d`.

| SIGNAL | Source and units |
| --- | --- |
| `steps` | Daily step total; mean daily steps or standard deviation of daily steps |
| `hr` | Daily heart-rate summary, beats/minute |
| `resting_hr` | Daily resting heart rate, beats/minute |
| `hrv` | Daily RMSSD, milliseconds |
| `sleep_hours` | Daily `minutesAsleep / 60`, hours |

Seven-day means need at least three observed days; 28-day means need twelve; 14-day standard deviations need six. Daily interpolation demonstrations are not used in these aggregates. The source extraction flags zero HRV and the specific inconsistent sleep combination, and excludes previously identified ambiguous event dates. Legitimate zero steps remain zero.

The separate data ZIP supplies these already-extracted observed summaries. Raw-to-feature reconstruction belongs to the earlier Target Comparison package; changing the history windows or target definition requires revisiting that extraction stage, not merely renaming these columns.

## Other columns in the shared feature CSV

`id`, `source_row_id`, `date`, `plan_date`, and `split` identify observations and splits. `daytype` supports the median calculation. `activity_start` is the observed binary outcome. These fields are not added as classifier inputs beyond the explicitly listed hour and weekday fields.
