"""Consistency checks on the published fold scores that need no match to the recipe's
output, plus controls for the recipe itself.  Run:  python checks.py   (needs numpy only)

Each numbered block prints the numbers the README quotes.
"""
import csv
import re
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
src = (HERE / "replay.py").read_text()
RECIPE = eval("[" + src.split("RECIPE = [")[1].split("\n]\n")[0] + "]")
rows = list(csv.DictReader(open(HERE / "PMC13069039-brainadnet-fold-scores.csv", encoding="utf-8")))
G = OrderedDict()
for r in rows:
    G.setdefault(r["group"], []).append(r)
Y = {g: np.array([float(r["published"]) for r in v]) for g, v in G.items()}
MEAN = {g: float(v[0]["stated_mean"]) for g, v in G.items()}
REC = {g: (s, o, sd) for g, s, o, sd in RECIPE}
tag = lambda g: g.split("|")[0]
stream = {s: np.random.default_rng(s).standard_normal(1000) for s in {s for s, _, _ in REC.values()}}


def zblock(seed, off, n, ddof=1):
    z = stream[seed][off:off + n]
    return (z - z.mean()) / z.std(ddof=ddof)


def sds_that_fit(y, mean, zs, lo=0.01, hi=20.0):
    """All two-decimal sds for which round(mean + sd*zs, 2) equals every published value."""
    grid = np.round(np.arange(lo, hi, 0.01), 2)
    ok = (np.abs(np.round(mean + grid[:, None] * zs[None, :], 2) - y[None, :]) < 1e-9).all(1)
    return grid[ok]


print(f"{len(rows)} published fold scores in {len(G)} groups, {len({s for s, _, _ in REC.values()})} seeds\n")

# 1 -------------------------------------------------------------------------------------------
print("1. The stated mean of every group is the mean of its fold scores (to rounding)")
by = defaultdict(list)
for g, y in Y.items():
    by[tag(g)].append(abs(MEAN[g] - y.mean()))
for t, d in by.items():
    print(f"   {t:<6} {len(d):>3} groups, largest |stated mean - mean of folds| = {max(d):.4f}")
print(f"   all {len(Y)} groups: largest {max(max(d) for d in by.values()):.4f}")

# 2 -------------------------------------------------------------------------------------------
print("\n2. Fig 6(b): the sheet's mean columns C and D are labelled the other way round")
print("   Row 2 headers: B 'Accuracy_mean', C 'F1 score_mean', D 'AUC_mean'.")
for g in Y:
    if tag(g) == "Fig6b":
        c = G[g][0]["stated_mean_cell"]
        print(f"   {g:<28} mean of folds {Y[g].mean():7.3f}   matches column {c[0]} ({c})")

# 3 -------------------------------------------------------------------------------------------
print("\n3. Sample SD of the published folds vs the recipe's two-decimal sd")
d = np.array([abs(Y[g].std(ddof=1) - REC[g][2]) for g in Y])
print(f"   largest |sample SD of the printed folds - recipe sd| = {d.max():.4f} (printing rounds each fold by up to 0.005)")
one_dp = sum(abs(REC[g][2] * 10 - round(REC[g][2] * 10)) < 1e-9 for g in Y)
print(f"   {one_dp} of {len(Y)} recipe sds have one decimal; the rest have two")

# 4 -------------------------------------------------------------------------------------------
print("\n4. How well does the recipe discriminate? Number of two-decimal sds (0.01-20) that reproduce a group")
cnt = defaultdict(list)
for g, y in Y.items():
    s, o, sd = REC[g]
    cnt[len(y)].append(len(sds_that_fit(y, MEAN[g], zblock(s, o, len(y)))))
for n, c in sorted(cnt.items()):
    print(f"   groups of {n:>2} folds: {len(c):>3} groups, sds that fit per group: min {min(c)}, max {max(c)}, "
          f"exactly one for {sum(x == 1 for x in c)}")

# 5 -------------------------------------------------------------------------------------------
print("\n5. Controls: the same recipe with the wrong stream position, wrong seed or wrong standardisation")
shift = defaultdict(lambda: [0, 0])
for g, y in Y.items():
    s, o, _ = REC[g]
    n = len(y)
    shift[n][1] += 1
    shift[n][0] += len(sds_that_fit(y, MEAN[g], zblock(s, o + 1, n))) > 0
for n, (k, t) in sorted(shift.items()):
    print(f"   offset + 1 draw : groups of {n:>2} folds reproduced by some sd: {k} of {t}")
rng = np.random.default_rng(12345)
other = defaultdict(lambda: [0, 0])
for g, y in Y.items():
    s, o, _ = REC[g]
    n = len(y)
    for _ in range(5):
        s2 = int(rng.integers(1000, 100000))
        z = np.random.default_rng(s2).standard_normal(o + n)[o:o + n]
        other[n][1] += 1
        other[n][0] += len(sds_that_fit(y, MEAN[g], (z - z.mean()) / z.std(ddof=1))) > 0
for n, (k, t) in sorted(other.items()):
    print(f"   random seeds    : groups of {n:>2} folds reproduced by some sd: {k} of {t} tries (5 seeds per group)")
k0 = sum(len(sds_that_fit(Y[g], MEAN[g], zblock(REC[g][0], REC[g][1], len(Y[g]), ddof=0))) > 0 for g in Y)
k1 = sum(len(sds_that_fit(Y[g], MEAN[g], zblock(REC[g][0], REC[g][1], len(Y[g]), ddof=1))) > 0 for g in Y)
print(f"   standardising with ddof=0 instead of ddof=1: {k0} of {len(Y)} groups reproduced by some two-decimal sd "
      f"(ddof=1: {k1}); with ddof=0 that sd would be the recipe sd x sqrt(n/(n-1)), which is round only by chance")

# 6 -------------------------------------------------------------------------------------------
print("\n6. Groups that sit at the same stream position have perfectly correlated fold scores")
cl = defaultdict(list)
for g, (s, o, sd) in REC.items():
    cl[(s, o, len(Y[g]))].append(g)
multi = {k: v for k, v in cl.items() if len(v) > 1}
rmin = 1.0
for k, v in multi.items():
    for a in v[1:]:
        rmin = min(rmin, np.corrcoef(Y[v[0]], Y[a])[0, 1])
print(f"   {len(cl)} distinct (seed, offset, folds) positions; {len(multi)} are used by more than one group "
      f"({sum(len(v) for v in multi.values())} groups); smallest correlation within such a set {rmin:.6f}")
cross = [v for v in multi.values() if len({tag(g) for g in v}) > 1]
print(f"   {len(cross)} of them span more than one figure. Examples:")
for v in cross[:3] + [x for x in cross if any(tag(g) == 'Fig6b' for g in x)][:1]:
    print("     ", " ~ ".join(v))
a, b = Y["Fig4|MDD|GATE|Accuracy"], Y["Fig6a|GCN|Accuracy"][:5]
print(f"   seed 42 offset 0: Fig 4 MDD GATE Accuracy (5 folds) vs the first 5 of Fig 6(a) GCN Accuracy (16 folds): "
      f"r = {np.corrcoef(a, b)[0, 1]:.6f}")

# 7 -------------------------------------------------------------------------------------------
print("\n7. Same model, same stated means, different fold scores (or identical ones)")
for m in ("Accuracy", "F1 Score", "AUC"):
    ga = [g for g in Y if g.startswith("Fig7a|Model-5") and g.endswith("|" + m)][0]
    gb = f"Fig7b|BrainADNet|{m}"
    gc = f"Fig7c|BrainADNet|{m}"
    print(f"   BrainADNet {m:<8}: Fig 7(a) = Fig 7(b) identical: {np.array_equal(Y[ga], Y[gb])}; "
          f"stated mean {MEAN[ga]} / {MEAN[gb]} / {MEAN[gc]} (7a/7b/7c); Fig 7(c) folds differ in "
          f"{int((Y[ga] != Y[gc]).sum())} of 10; recipe sd 7a {REC[ga][2]}, 7c {REC[gc][2]}")
for m, ga, gc in (("Accuracy", "Fig7a|Model-3: Model 2+Demographics|Accuracy", "Fig7c|w/ Skip-connection & Demographics|Accuracy"),
                  ("F1 Score", "Fig7a|Model-3: Model 2+Demographics|F1 Score", "Fig7c|w/ Skip-connection & Demographics|F1 Score"),
                  ("AUC", "Fig7a|Model-3: Model 2+Demographics|AUC", "Fig7c|w/ Skip-connection & Demographics|AUC")):
    print(f"   Model 2 + Demographics {m:<8}: Fig 7(a) mean {MEAN[ga]}, Fig 7(c) 'w/ Skip-connection & Demographics' mean {MEAN[gc]}; "
          f"folds equal in {int((Y[ga] == Y[gc]).sum())} of 10")

# 8 -------------------------------------------------------------------------------------------
print("\n8. Table 1 (MDD vs. HC, AAL atlas, BrainADNet row) against Fig 6(c) 'Overall' and the Fig 7 BrainADNet rows")
T1 = {"Accuracy": (67.05, 2.13), "AUC": (73.59, 2.60), "F1 Score": (69.53, 3.13)}
for m, (mu, sd) in T1.items():
    g6 = f"Fig6c|{m}"
    g7 = [g for g in Y if g.startswith("Fig7a|Model-5") and g.endswith("|" + m)][0]
    print(f"   {m:<8}: Table 1 {mu:.2f} ± {sd:.2f}; Fig 6(c) Overall stated mean {MEAN[g6]:.2f}, recipe sd {REC[g6][2]:.2f}; "
          f"Fig 7(a) BrainADNet stated mean {MEAN[g7]:.2f}, recipe sd {REC[g7][2]:.2f}")

# 9 -------------------------------------------------------------------------------------------
print("\n9. Fig 6(c): overall accuracy against the female and male accuracies")
O, F, Mm = Y["Fig6c|Accuracy"], Y["Fig6c|Accuracy (F)"], Y["Fig6c|Accuracy (M)"]
out = (O > np.maximum(F, Mm)) | (O < np.minimum(F, Mm))
print(f"   means: overall {O.mean():.2f}, female {F.mean():.2f}, male {Mm.mean():.2f} (overall above both)")
print(f"   folds where overall lies outside the [male, female] range: {int(out.sum())} of 10 (folds {', '.join(str(i + 1) for i in np.where(out)[0])})")
print("   The text defines Accuracy as 'the proportion of all depressed individuals (both male and female)")
print("   correctly classified', which is a weighted mean of the two group accuracies when the groups")
print("   are scored on the same folds.")
