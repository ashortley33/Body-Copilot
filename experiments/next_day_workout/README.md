# Earlier iteration: three-hour next-day forecast

The first version of the two-stage design, trained on the original OpenMHC-XS labels without inferred rest days. The final model in [`../final_next_day_workout`](../final_next_day_workout/README.md) replaces it.

```sh
python -m pip install -r requirements.txt
python two_stage.py predict 2022-03-26 example_history.json
```
