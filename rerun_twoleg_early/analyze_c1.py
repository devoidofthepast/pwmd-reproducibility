"""Paired comparison used by the analysis scripts: improvement of the mean weighted objective, win/tie/loss counts, and the exact
two-sided Wilcoxon signed-rank test over the per-seed mean differences."""
import itertools
from collections import defaultdict
from statistics import mean

EPS = 1e-12


def wil(d):
    d = [x for x in d if x != 0]; n = len(d)
    if n == 0:
        return 1.0
    o = sorted(range(n), key=lambda i: abs(d[i])); r = [0.0] * n; i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[o[j + 1]]) == abs(d[o[i]]):
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    wo = sum(r[i] for i in range(n) if d[i] > 0); mu = sum(r) / 2
    dist = [sum(r[i] for i in range(n) if s[i]) for s in itertools.product((0, 1), repeat=n)]
    return sum(1 for w in dist if abs(w - mu) >= abs(wo - mu) - 1e-9) / len(dist)


def compare(v, a, b):
    """v[case][method] -> PGND-like arm a against opponent b."""
    cases = [c for c in v if a in v[c] and b in v[c]]
    va, vb = mean(v[c][a] for c in cases), mean(v[c][b] for c in cases)
    w = sum(v[c][a] < v[c][b] - EPS for c in cases); l = sum(v[c][a] > v[c][b] + EPS for c in cases)
    bs = defaultdict(list)
    for c in cases:
        bs[seed_of(c)].append(v[c][b] - v[c][a])
    p = wil([mean(x) for _, x in sorted(bs.items())])
    delta = 100 * (1 - va / vb)
    tier = "A" if p < 0.05 and delta > 0 else ("C" if p < 0.05 and delta < 0 else "B")
    return dict(n=len(cases), V_a=round(va, 4), V_b=round(vb, 4), delta_pct=round(delta, 2), WTL=f"{w}/{len(cases)-w-l}/{l}", p=round(p, 4), tier=tier)


def seed_of(case_id):
    return int(case_id.split("_")[0].replace("seed", ""))
