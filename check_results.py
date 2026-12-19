"""Audit published paired trials with the Python standard library."""
import sys
import csv
import json
from pathlib import Path
from statistics import mean
from collections import Counter

sys.stdout.reconfigure(encoding='utf-8')
root = Path(__file__).resolve().parent / 'results'
def rows(name):
    with (root / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

plan = json.loads((root / 'plan.json').read_text())
base, active, calls = map(rows, ['baseline.csv','active.csv','attempts.csv'])
assert len(plan) == len(base) == len(active) == 30
assert len(calls) == 103
for i,(pos,b,a) in enumerate(zip(plan,base,active),1):
    assert int(a['轮次']) == int(b['轮次']) == i
    assert b['任务成功'] == a['基线成功']
    for axis,m in zip('XY',pos):
        assert float(a['初始'+axis+'mm']) == float(b['初始'+axis]) == round(m*1000,3)
    trace = [t for t in calls if int(t['轮次']) == i]
    assert len(trace) == int(a['推理次数']) <= 12
    assert max(int(t['移动次数']) for t in trace) == int(a['移动次数']) <= 2
    assert sum(int(t['通过']) for t in trace) == int(a['出手'])
for name, group, n, key in [('baseline',base,9,'放置XY误差mm'),('active',active,27,'放置误差mm')]:
    success = [a for a in group if int(a['任务成功'])]
    assert len(success)==n
    print(name, n, '/', len(group), 'mean placement error (mm)',round(mean(float(a[key]) for a in success),3))
print(Counter(a['通过阶段'] for a in active))
