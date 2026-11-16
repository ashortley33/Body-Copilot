"""Check a full default-date reproduction against published aggregate results."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd


def verify(run):
    run=Path(run)
    actual=pd.read_csv(run/'comparison.csv').sort_values(['phase','model']).reset_index(drop=True)
    expected=pd.read_csv(Path(__file__).parent/'results/comparison.csv').sort_values(['phase','model']).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual,expected,check_exact=False,atol=1e-12,rtol=0)
    fit=pd.read_csv(run/'fit_diagnostics.csv',parse_dates=['date','last_training_date'])
    assert len(fit)==416 and fit.last_training_date.lt(fit.date).all()
    records=list(map(json.loads,(run/'predictions.jsonl').read_text().splitlines()))
    assert len(records)==4902 and len({(r['participant'],r['date']) for r in records})==4902
    for row in actual.itertuples():
        positive=[r for r in records if r['phase']==row.phase and r['primary_evaluation'] and r['actual_workout']==1]
        hits=[bool(set(range(r['starts'][row.model],r['starts'][row.model]+4))&set(r['recorded_hours'])) for r in positive]
        assert len(positive)==row.workout_days and sum(hits)==row.hits
        assert np.isclose(np.mean(hits),row.coverage)
    print('Verified 4,902 forecast days, 416 earlier-only fits, and all eight published comparison rows.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',default='artifacts/run')
    verify(p.parse_args().run)
