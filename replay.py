"""Regenerate the fold scores of the "Supplementary data file" of Barman et al. (Communications
Medicine 6, 211, 2026) from NumPy's default generator and compare every cell with the published value.

Paper: Barman J., Yusuf M., Kumar S., Gandhi T. K. "Enhancing depression diagnosis with augmented
brain signal driven decorrelated graph neural networks". https://doi.org/10.1038/s43856-026-01395-y

Recipe, one group at a time (a group is one row of fold scores, e.g. Fig 3 "AAL | BrainADNet" Accuracy):

    rng = np.random.default_rng(seed)
    z   = rng.standard_normal(...)[offset:offset + n]      # n = number of folds
    z   = (z - z.mean()) / z.std(ddof=1)                   # sample mean 0, sample SD 1
    value = round(mean + sd * z, 2)                        # printed with two decimals

`mean` is the mean the workbook itself states for the group (column "stated_mean" of the CSV);
`sd` is a two-decimal number found for each group (the RECIPE table below; for every group exactly one
two-decimal sd reproduces all of its cells). Within a sheet, the groups of one seed take consecutive stream positions (Fig 4 skips two
blocks of 15 draws per seed).

Run:  python replay.py     (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# (group, seed, offset in draws, sd).  Group names are  tag|labels...|metric  as in the CSV.
RECIPE = [
    ('Fig3|AAL|BrainADNet|Accuracy', 1, 0, 3.84),
    ('Fig3|AAL|BrainADNet|F1', 2, 0, 4.55),
    ('Fig3|AAL|BrainADNet|AUC', 3, 0, 2.27),
    ('Fig3|AAL|PopGCN|Accuracy', 1, 10, 2.16),
    ('Fig3|AAL|PopGCN|F1', 2, 10, 3.5),
    ('Fig3|AAL|PopGCN|AUC', 3, 10, 3.76),
    ('Fig3|AAL|BNT|Accuracy', 1, 20, 2.56),
    ('Fig3|AAL|BNT|F1', 2, 20, 2.67),
    ('Fig3|AAL|BNT|AUC', 3, 20, 2.3),
    ('Fig3|AAL|VAE|Accuracy', 1, 30, 4.69),
    ('Fig3|AAL|VAE|F1', 2, 30, 6.0),
    ('Fig3|AAL|VAE|AUC', 3, 30, 6.6),
    ('Fig3|AAL|VAE-GAN|Accuracy', 1, 40, 3.71),
    ('Fig3|AAL|VAE-GAN|F1', 2, 40, 5.5),
    ('Fig3|AAL|VAE-GAN|AUC', 3, 40, 5.7),
    ('Fig3|AAL|BrainGNN|Accuracy', 1, 50, 3.6),
    ('Fig3|AAL|BrainGNN|F1', 2, 50, 6.58),
    ('Fig3|AAL|BrainGNN|AUC', 3, 50, 5.02),
    ('Fig3|AAL|TGCN|Accuracy', 1, 60, 2.06),
    ('Fig3|AAL|TGCN|F1', 2, 60, 0.9),
    ('Fig3|AAL|TGCN|AUC', 3, 60, 3.07),
    ('Fig3|AAL|BrainNetCNN|Accuracy', 1, 70, 3.39),
    ('Fig3|AAL|BrainNetCNN|F1', 2, 70, 5.73),
    ('Fig3|AAL|BrainNetCNN|AUC', 3, 70, 3.09),
    ('Fig3|AAL|GIN|Accuracy', 1, 80, 4.52),
    ('Fig3|AAL|GIN|F1', 2, 80, 7.55),
    ('Fig3|AAL|GIN|AUC', 3, 80, 3.7),
    ('Fig3|AAL|GAT|Accuracy', 1, 90, 3.67),
    ('Fig3|AAL|GAT|F1', 2, 90, 5.24),
    ('Fig3|AAL|GAT|AUC', 3, 90, 4.63),
    ('Fig3|AAL|GCN|Accuracy', 1, 100, 2.78),
    ('Fig3|AAL|GCN|F1', 2, 100, 6.35),
    ('Fig3|AAL|GCN|AUC', 3, 100, 4.85),
    ('Fig3|AAL|RF|Accuracy', 1, 110, 2.56),
    ('Fig3|AAL|RF|F1', 2, 110, 4.56),
    ('Fig3|AAL|RF|AUC', 3, 110, 2.14),
    ('Fig3|AAL|LR|Accuracy', 1, 120, 2.02),
    ('Fig3|AAL|LR|F1', 2, 120, 2.93),
    ('Fig3|AAL|LR|AUC', 3, 120, 4.01),
    ('Fig3|AAL|SVM|Accuracy', 1, 130, 2.69),
    ('Fig3|AAL|SVM|F1', 2, 130, 3.4),
    ('Fig3|AAL|SVM|AUC', 3, 130, 3.61),
    ('Fig3|Dosenbach|BrainADNet|Accuracy', 1, 140, 4.7),
    ('Fig3|Dosenbach|BrainADNet|F1', 2, 140, 4.8),
    ('Fig3|Dosenbach|BrainADNet|AUC', 3, 140, 4.25),
    ('Fig3|Dosenbach|PopGCN|Accuracy', 1, 150, 4.01),
    ('Fig3|Dosenbach|PopGCN|F1', 2, 150, 2.65),
    ('Fig3|Dosenbach|PopGCN|AUC', 3, 150, 4.23),
    ('Fig3|Dosenbach|BNT|Accuracy', 1, 160, 2.3),
    ('Fig3|Dosenbach|BNT|F1', 2, 160, 4.01),
    ('Fig3|Dosenbach|BNT|AUC', 3, 160, 4.2),
    ('Fig3|Dosenbach|VAE|Accuracy', 1, 170, 4.67),
    ('Fig3|Dosenbach|VAE|F1', 2, 170, 7.84),
    ('Fig3|Dosenbach|VAE|AUC', 3, 170, 6.52),
    ('Fig3|Dosenbach|VAE-GAN|Accuracy', 1, 180, 4.67),
    ('Fig3|Dosenbach|VAE-GAN|F1', 2, 180, 6.89),
    ('Fig3|Dosenbach|VAE-GAN|AUC', 3, 180, 4.82),
    ('Fig3|Dosenbach|BrainGNN|Accuracy', 1, 190, 4.55),
    ('Fig3|Dosenbach|BrainGNN|F1', 2, 190, 6.07),
    ('Fig3|Dosenbach|BrainGNN|AUC', 3, 190, 3.47),
    ('Fig3|Dosenbach|TGCN|Accuracy', 1, 200, 3.65),
    ('Fig3|Dosenbach|TGCN|F1', 2, 200, 2.87),
    ('Fig3|Dosenbach|TGCN|AUC', 3, 200, 2.85),
    ('Fig3|Dosenbach|BrainNetCNN|Accuracy', 1, 210, 3.62),
    ('Fig3|Dosenbach|BrainNetCNN|F1', 2, 210, 5.23),
    ('Fig3|Dosenbach|BrainNetCNN|AUC', 3, 210, 4.5),
    ('Fig3|Dosenbach|GIN|Accuracy', 1, 220, 3.54),
    ('Fig3|Dosenbach|GIN|F1', 2, 220, 2.82),
    ('Fig3|Dosenbach|GIN|AUC', 3, 220, 4.9),
    ('Fig3|Dosenbach|GAT|Accuracy', 1, 230, 3.6),
    ('Fig3|Dosenbach|GAT|F1', 2, 230, 4.5),
    ('Fig3|Dosenbach|GAT|AUC', 3, 230, 4.11),
    ('Fig3|Dosenbach|GCN|Accuracy', 1, 240, 3.72),
    ('Fig3|Dosenbach|GCN|F1', 2, 240, 8.55),
    ('Fig3|Dosenbach|GCN|AUC', 3, 240, 5.87),
    ('Fig3|Dosenbach|RF|Accuracy', 1, 250, 3.73),
    ('Fig3|Dosenbach|RF|F1', 2, 250, 6.01),
    ('Fig3|Dosenbach|RF|AUC', 3, 250, 4.67),
    ('Fig3|Dosenbach|LR|Accuracy', 1, 260, 2.68),
    ('Fig3|Dosenbach|LR|F1', 2, 260, 2.39),
    ('Fig3|Dosenbach|LR|AUC', 3, 260, 5.02),
    ('Fig3|Dosenbach|SVM|Accuracy', 1, 270, 3.28),
    ('Fig3|Dosenbach|SVM|F1', 2, 270, 3.99),
    ('Fig3|Dosenbach|SVM|AUC', 3, 270, 4.33),
    ('Fig3|Craddock|BrainADNet|Accuracy', 1, 280, 5.1),
    ('Fig3|Craddock|BrainADNet|F1', 2, 280, 5.77),
    ('Fig3|Craddock|BrainADNet|AUC', 3, 280, 3.86),
    ('Fig3|Craddock|PopGCN|Accuracy', 1, 290, 3.41),
    ('Fig3|Craddock|PopGCN|F1', 2, 290, 5.2),
    ('Fig3|Craddock|PopGCN|AUC', 3, 290, 4.25),
    ('Fig3|Craddock|BNT|Accuracy', 1, 300, 4.1),
    ('Fig3|Craddock|BNT|F1', 2, 300, 7.43),
    ('Fig3|Craddock|BNT|AUC', 3, 300, 3.5),
    ('Fig3|Craddock|VAE|Accuracy', 1, 310, 2.57),
    ('Fig3|Craddock|VAE|F1', 2, 310, 7.15),
    ('Fig3|Craddock|VAE|AUC', 3, 310, 3.96),
    ('Fig3|Craddock|VAE-GAN|Accuracy', 1, 320, 4.9),
    ('Fig3|Craddock|VAE-GAN|F1', 2, 320, 8.04),
    ('Fig3|Craddock|VAE-GAN|AUC', 3, 320, 4.84),
    ('Fig3|Craddock|BrainGNN|Accuracy', 1, 330, 3.0),
    ('Fig3|Craddock|BrainGNN|F1', 2, 330, 5.76),
    ('Fig3|Craddock|BrainGNN|AUC', 3, 330, 4.76),
    ('Fig3|Craddock|TGCN|Accuracy', 1, 340, 3.82),
    ('Fig3|Craddock|TGCN|F1', 2, 340, 2.1),
    ('Fig3|Craddock|TGCN|AUC', 3, 340, 3.83),
    ('Fig3|Craddock|BrainNetCNN|Accuracy', 1, 350, 3.96),
    ('Fig3|Craddock|BrainNetCNN|F1', 2, 350, 5.09),
    ('Fig3|Craddock|BrainNetCNN|AUC', 3, 350, 5.51),
    ('Fig3|Craddock|GIN|Accuracy', 1, 360, 2.97),
    ('Fig3|Craddock|GIN|F1', 2, 360, 7.15),
    ('Fig3|Craddock|GIN|AUC', 3, 360, 5.01),
    ('Fig3|Craddock|GAT|Accuracy', 1, 370, 3.16),
    ('Fig3|Craddock|GAT|F1', 2, 370, 4.3),
    ('Fig3|Craddock|GAT|AUC', 3, 370, 5.55),
    ('Fig3|Craddock|GCN|Accuracy', 1, 380, 4.66),
    ('Fig3|Craddock|GCN|F1', 2, 380, 6.72),
    ('Fig3|Craddock|GCN|AUC', 3, 380, 4.5),
    ('Fig3|Craddock|RF|Accuracy', 1, 390, 2.41),
    ('Fig3|Craddock|RF|F1', 2, 390, 4.97),
    ('Fig3|Craddock|RF|AUC', 3, 390, 5.3),
    ('Fig3|Craddock|LR|Accuracy', 1, 400, 3.19),
    ('Fig3|Craddock|LR|F1', 2, 400, 5.38),
    ('Fig3|Craddock|LR|AUC', 3, 400, 3.75),
    ('Fig3|Craddock|SVM|Accuracy', 1, 410, 3.06),
    ('Fig3|Craddock|SVM|F1', 2, 410, 6.3),
    ('Fig3|Craddock|SVM|AUC', 3, 410, 3.5),
    ('Fig4|MDD|GATE|Accuracy', 42, 0, 6.2),
    ('Fig4|MDD|GATE|F1 Score', 42, 5, 7.2),
    ('Fig4|MDD|GATE|AUC', 42, 10, 5.81),
    ('Fig4|MDD|GCDA|Accuracy', 42, 30, 8.08),
    ('Fig4|MDD|GCDA|F1 Score', 42, 35, 7.21),
    ('Fig4|MDD|GCDA|AUC', 42, 40, 8.03),
    ('Fig4|MDD|BrainADNet|Accuracy', 42, 60, 4.51),
    ('Fig4|MDD|BrainADNet|F1 Score', 42, 65, 7.88),
    ('Fig4|MDD|BrainADNet|AUC', 42, 70, 6.04),
    ('Fig4|rMDD|GATE|Accuracy', 18, 0, 4.29),
    ('Fig4|rMDD|GATE|F1 Score', 18, 5, 7.53),
    ('Fig4|rMDD|GATE|AUC', 18, 10, 4.06),
    ('Fig4|rMDD|GCDA|Accuracy', 18, 30, 7.31),
    ('Fig4|rMDD|GCDA|F1 Score', 18, 35, 8.56),
    ('Fig4|rMDD|GCDA|AUC', 18, 40, 6.76),
    ('Fig4|rMDD|BrainADNet|Accuracy', 18, 60, 5.01),
    ('Fig4|rMDD|BrainADNet|F1 Score', 18, 65, 7.85),
    ('Fig4|rMDD|BrainADNet|AUC', 18, 70, 5.97),
    ('Fig4|FEDN|GATE|Accuracy', 28, 0, 6.51),
    ('Fig4|FEDN|GATE|F1 Score', 28, 5, 7.3),
    ('Fig4|FEDN|GATE|AUC', 28, 10, 6.34),
    ('Fig4|FEDN|GCDA|Accuracy', 28, 30, 7.55),
    ('Fig4|FEDN|GCDA|F1 Score', 28, 35, 7.06),
    ('Fig4|FEDN|GCDA|AUC', 28, 40, 7.2),
    ('Fig4|FEDN|BrainADNet|Accuracy', 28, 60, 6.18),
    ('Fig4|FEDN|BrainADNet|F1 Score', 28, 65, 4.34),
    ('Fig4|FEDN|BrainADNet|AUC', 28, 70, 6.1),
    ('Fig6a|GCN|Accuracy', 42, 0, 7.67),
    ('Fig6a|GIN|Accuracy', 42, 16, 7.89),
    ('Fig6a|GAT|Accuracy', 42, 32, 9.12),
    ('Fig6a|BrainGNN|Accuracy', 42, 48, 8.65),
    ('Fig6a|BrainNetCNN|Accuracy', 42, 64, 8.45),
    ('Fig6a|TGCN|Accuracy', 42, 80, 9.01),
    ('Fig6a|BNT|Accuracy', 42, 96, 6.27),
    ('Fig6a|PopGCN|Accuracy', 42, 112, 3.82),
    ('Fig6a|VAE|Accuracy', 42, 128, 8.47),
    ('Fig6a|VAE-GAN|Accuracy', 42, 144, 8.68),
    ('Fig6a|BrainADNet|Accuracy', 42, 160, 7.82),
    ('Fig6a|GCN|F1', 42, 176, 8.45),
    ('Fig6a|GIN|F1', 42, 192, 7.34),
    ('Fig6a|GAT|F1', 42, 208, 7.87),
    ('Fig6a|BrainGNN|F1', 42, 224, 8.12),
    ('Fig6a|BrainNetCNN|F1', 42, 240, 8.34),
    ('Fig6a|TGCN|F1', 42, 256, 7.23),
    ('Fig6a|BNT|F1', 42, 272, 6.37),
    ('Fig6a|PopGCN|F1', 42, 288, 4.32),
    ('Fig6a|VAE|F1', 42, 304, 6.7),
    ('Fig6a|VAE-GAN|F1', 42, 320, 6.91),
    ('Fig6a|BrainADNet|F1', 42, 336, 9.41),
    ('Fig6a|GCN|AUC', 42, 352, 6.34),
    ('Fig6a|GIN|AUC', 42, 368, 8.34),
    ('Fig6a|GAT|AUC', 42, 384, 8.12),
    ('Fig6a|BrainGNN|AUC', 42, 400, 7.23),
    ('Fig6a|BrainNetCNN|AUC', 42, 416, 6.65),
    ('Fig6a|TGCN|AUC', 42, 432, 6.45),
    ('Fig6a|BNT|AUC', 42, 448, 6.57),
    ('Fig6a|PopGCN|AUC', 42, 464, 5.74),
    ('Fig6a|VAE|AUC', 42, 480, 8.9),
    ('Fig6a|VAE-GAN|AUC', 42, 496, 8.64),
    ('Fig6a|BrainADNet|AUC', 42, 512, 7.16),
    ('Fig6b|Ours (R*R)|Accuracy', 101, 0, 2.8),
    ('Fig6b|T*T|Accuracy', 101, 10, 3.2),
    ('Fig6b|Ours (R*R)|AUC', 202, 0, 2.2),
    ('Fig6b|T*T|AUC', 202, 10, 3.4),
    ('Fig6b|Ours (R*R)|F1 Score', 300, 0, 2.5),
    ('Fig6b|T*T|F1 Score', 300, 10, 3.6),
    ('Fig6c|Accuracy', 101, 0, 2.13),
    ('Fig6c|Accuracy (F)', 102, 0, 3.3),
    ('Fig6c|Accuracy (M)', 103, 0, 4.01),
    ('Fig6c|AUC', 205, 0, 2.6),
    ('Fig6c|AUC (F)', 206, 0, 3.65),
    ('Fig6c|AUC (M)', 207, 0, 3.75),
    ('Fig6c|F1 Score', 309, 0, 3.13),
    ('Fig6c|F1 Score (F)', 310, 0, 4.12),
    ('Fig6c|F1 Score (M)', 311, 0, 4.7),
    ('Fig7a|Model-1: GCN|Accuracy', 1, 0, 4.16),
    ('Fig7a|Model-2: Model 1+Skip-connection|Accuracy', 1, 10, 5.16),
    ('Fig7a|Model-3: Model 2+Demographics|Accuracy', 1, 20, 4.01),
    ('Fig7a|Model-4: Model 3+Decorrelation|Accuracy', 1, 30, 4.31),
    ('Fig7a|Model-5: Model 4+Sliding window (BrainADNet)|Accuracy', 1, 40, 2.32),
    ('Fig7a|Model-1: GCN|F1 Score', 2, 0, 5.95),
    ('Fig7a|Model-2: Model 1+Skip-connection|F1 Score', 2, 10, 6.37),
    ('Fig7a|Model-3: Model 2+Demographics|F1 Score', 2, 20, 4.91),
    ('Fig7a|Model-4: Model 3+Decorrelation|F1 Score', 2, 30, 5.37),
    ('Fig7a|Model-5: Model 4+Sliding window (BrainADNet)|F1 Score', 2, 40, 2.96),
    ('Fig7a|Model-1: GCN|AUC', 3, 0, 3.06),
    ('Fig7a|Model-2: Model 1+Skip-connection|AUC', 3, 10, 4.11),
    ('Fig7a|Model-3: Model 2+Demographics|AUC', 3, 20, 4.57),
    ('Fig7a|Model-4: Model 3+Decorrelation|AUC', 3, 30, 4.22),
    ('Fig7a|Model-5: Model 4+Sliding window (BrainADNet)|AUC', 3, 40, 2.01),
    ('Fig7b|w/o Decorrelation|Accuracy', 1, 0, 2.18),
    ('Fig7b|w/o Skip-connection|Accuracy', 1, 10, 2.53),
    ('Fig7b|w/o Sliding window|Accuracy', 1, 20, 3.0),
    ('Fig7b|w/o Demographics|Accuracy', 1, 30, 2.15),
    ('Fig7b|BrainADNet|Accuracy', 1, 40, 2.32),
    ('Fig7b|w/o Decorrelation|F1 Score', 2, 0, 1.61),
    ('Fig7b|w/o Skip-connection|F1 Score', 2, 10, 3.28),
    ('Fig7b|w/o Sliding window|F1 Score', 2, 20, 3.41),
    ('Fig7b|w/o Demographics|F1 Score', 2, 30, 3.99),
    ('Fig7b|BrainADNet|F1 Score', 2, 40, 2.96),
    ('Fig7b|w/o Decorrelation|AUC', 3, 0, 2.98),
    ('Fig7b|w/o Skip-connection|AUC', 3, 10, 2.25),
    ('Fig7b|w/o Sliding window|AUC', 3, 20, 2.9),
    ('Fig7b|w/o Demographics|AUC', 3, 30, 3.39),
    ('Fig7b|BrainADNet|AUC', 3, 40, 2.01),
    ('Fig7c|w/ Sliding window & Demographics|Accuracy', 10, 0, 2.45),
    ('Fig7c|w/ Skip-connection & Demographics|Accuracy', 10, 10, 4.01),
    ('Fig7c|w/ Skip-connection & Sliding window|Accuracy', 10, 20, 4.34),
    ('Fig7c|w/ Decorrelation & Demographics|Accuracy', 10, 30, 3.36),
    ('Fig7c|w/ Decorrelation & Sliding window|Accuracy', 10, 40, 3.6),
    ('Fig7c|w/ Skip-connection & Decorrelation|Accuracy', 10, 50, 3.11),
    ('Fig7c|BrainADNet|Accuracy', 10, 60, 2.32),
    ('Fig7c|w/ Sliding window & Demographics|F1 Score', 20, 0, 2.51),
    ('Fig7c|w/ Skip-connection & Demographics|F1 Score', 20, 10, 4.91),
    ('Fig7c|w/ Skip-connection & Sliding window|F1 Score', 20, 20, 3.91),
    ('Fig7c|w/ Decorrelation & Demographics|F1 Score', 20, 30, 4.06),
    ('Fig7c|w/ Decorrelation & Sliding window|F1 Score', 20, 40, 4.54),
    ('Fig7c|w/ Skip-connection & Decorrelation|F1 Score', 20, 50, 5.47),
    ('Fig7c|BrainADNet|F1 Score', 20, 60, 2.96),
    ('Fig7c|w/ Sliding window & Demographics|AUC', 30, 0, 3.71),
    ('Fig7c|w/ Skip-connection & Demographics|AUC', 30, 10, 4.84),
    ('Fig7c|w/ Skip-connection & Sliding window|AUC', 30, 20, 3.72),
    ('Fig7c|w/ Decorrelation & Demographics|AUC', 30, 30, 4.56),
    ('Fig7c|w/ Decorrelation & Sliding window|AUC', 30, 40, 3.3),
    ('Fig7c|w/ Skip-connection & Decorrelation|AUC', 30, 50, 3.08),
    ('Fig7c|BrainADNet|AUC', 30, 60, 2.01),
]

# --- read the published values ------------------------------------------------------------
rows = list(csv.DictReader(open(HERE / "PMC13069039-brainadnet-fold-scores.csv", encoding="utf-8")))
by_group = OrderedDict()
for r in rows:
    by_group.setdefault(r["group"], []).append(r)
assert set(by_group) == {g for g, *_ in RECIPE}, "recipe and CSV disagree on the groups"

# --- generate -------------------------------------------------------------------------------
need = defaultdict(int)                       # draws needed per seed (over all sheets)
used = defaultdict(int)                       # draws used per (sheet, seed)
for g, seed, off, sd in RECIPE:
    end = off + len(by_group[g])
    need[seed] = max(need[seed], end)
    used[by_group[g][0]["sheet"], seed] = max(used[by_group[g][0]["sheet"], seed], end)
stream = {seed: np.random.default_rng(seed).standard_normal(n) for seed, n in need.items()}

out, tally = [], OrderedDict()
for g, seed, off, sd in RECIPE:
    rs = by_group[g]
    n = len(rs)
    z = stream[seed][off:off + n]
    z = (z - z.mean()) / z.std(ddof=1)
    mean = float(rs[0]["stated_mean"])
    gen = mean + sd * z
    key = (rs[0]["sheet"], seed)
    t = tally.setdefault(key, [0, 0, 0])      # groups, cells, cells reproduced
    t[0] += 1
    for r, x in zip(rs, gen):
        pub = float(r["published"])
        ok = abs(round(float(x), 2) - pub) < 1e-9
        t[1] += 1
        t[2] += ok
        d = pub - float(x)
        out.append({"sheet": r["sheet"], "cell": r["cell"], "group": g, "fold": r["fold"],
                    "published": repr(pub), "generated": repr(float(x)),
                    "diff": "0" if d == 0 else f"{d:.2e}"})

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

# --- report ---------------------------------------------------------------------------------
print(f"{'sheet':<22} {'seed':>4} {'draws':>5} {'groups':>6} {'cells':>6} {'reproduced':>10}")
for (sheet, seed), (ng, nc, nk) in tally.items():
    print(f"{sheet:<22} {seed:>4} {used[sheet, seed]:>5} {ng:>6} {nc:>6} {nk:>10}")
n_all = sum(t[1] for t in tally.values())
n_ok = sum(t[2] for t in tally.values())
print(f"\n{n_ok} of {n_all} cells reproduced ({len(RECIPE)} groups, {len(need)} distinct seeds, "
      f"largest difference {max(abs(float(o['diff'])) for o in out):.2e}).")
sys.exit(0 if n_ok == n_all else 1)
