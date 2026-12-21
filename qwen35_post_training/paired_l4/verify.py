"""Run with Python 3 and NumPy. Scores are proportions in paired.csv."""
import csv
from pathlib import Path
import numpy as np

with Path(__file__).with_name("paired.csv").open() as f:
    rows = list(csv.DictReader(f))
rng = np.random.default_rng(42)
assert len(rows) == 1492
for task, n in [('gsm',400), ('mmlu',75), ('ifeval',200), ('truth',817)]:
    items = [r for r in rows if r['task'] == task]
    assert len(items) == len({r['item'] for r in items}) == n
    values = np.array([[float(r['base']), float(r['orpo'])] for r in items])
    assert ((0 <= values) & (values <= 1)).all()
    delta = values[:,1] - values[:,0]
    boot = rng.choice(delta, (10000, n)).mean(axis=1)
    print(task, n, 'base, ORPO (%):', (100*values.mean(axis=0)).round(2),
          'change (pp):', round(100*delta.mean(),2),
          '95% interval:', np.percentile(100*boot,[2.5,97.5]).round(2))
    if task in ('gsm','mmlu'):
        closed = np.array([[r[k]=='True' for k in ('base_closed','orpo_closed')] for r in items])
        both = closed.all(axis=1)
        print('  closed:', closed.sum(axis=0), 'both:', both.sum(),
              'correct among both:', values[both].sum(axis=0))
