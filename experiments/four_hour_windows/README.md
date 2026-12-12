# Earlier iteration: four-hour workout windows

An exploratory comparison of ways to choose a four-hour workout window on the LifeSnaps dataset. Summing hourly scores into windows (58.5% of 176 workout days covered) worked as well as a model trained directly on windows (56.3%) or a personal usual-hour rule (58.0%). This result led to the window-aggregation design of the final model.

Results are in `results/comparison.csv`.
