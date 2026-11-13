"""Transcribe the fold-score groups of the supplementary workbook into the long CSV used by
replay.py and checks.py.

Not needed to run the replay (the CSV is committed). To rebuild it, put the workbook in
sources/ (it is not redistributed here) and run:  python transcribe.py   (needs openpyxl)

Source: 43856_2026_1395_MOESM2_ESM.xlsx ("Supplementary data file") of Barman J., Yusuf M.,
Kumar S., Gandhi T. K., Communications Medicine 6, 211 (2026), doi:10.1038/s43856-026-01395-y.
Sheets read: Source Data Fig 3, 4, 6(a), 6 (b), 6(c), 7 (a), 7 (b), 7 (c). Every row of the output
is one published fold score, with the group it belongs to and the mean stated for that group.
"""
import csv
from collections import OrderedDict
from pathlib import Path

import openpyxl

HERE = Path(__file__).resolve().parent
WB = HERE / "sources" / "43856_2026_1395_MOESM2_ESM.xlsx"
OUT = HERE / "PMC13069039-brainadnet-fold-scores.csv"

wb = openpyxl.load_workbook(WB)
rows = []   # dicts


def put(sheet, tag, group, labels, metric, fold, cell, value, mean, mean_cell):
    rows.append({"sheet": sheet, "tag": tag, "group": group, "labels": labels, "metric": metric,
                 "fold": fold, "cell": cell, "published": value, "stated_mean": mean,
                 "stated_mean_cell": mean_cell})


def clean(s):
    return " ".join(str(s).split())


# --- Fig 3: one row per (Atlas, Model); ten folds each for Accuracy, F1 and AUC --------------
ws = wb["Source Data Fig 3"]
for r in range(2, ws.max_row + 1):
    atlas, model = ws.cell(r, 1).value, ws.cell(r, 2).value
    if atlas is None:
        continue
    for metric, c0, cm in (("Accuracy", 3, 13), ("F1", 14, 24), ("AUC", 25, 35)):
        for k in range(10):
            c = ws.cell(r, c0 + k)
            put("Source Data Fig 3", "Fig3", f"Fig3|{atlas}|{model}|{metric}", f"{atlas} | {model}",
                metric, k + 1, c.coordinate, c.value, ws.cell(r, cm).value, ws.cell(r, cm).coordinate)

# --- Fig 4: long format (Dataset, Metric, Method, Fold, Value); means in columns D:F ---------
ws = wb["Source Data Fig 4"]
site = {"Site 21 (rMDD)": "rMDD", "Site 14 (FEDN)": "FEDN", "Site 21 (MDD)": "MDD"}
means = {}
for r in range(3, ws.max_row + 1):
    m, s = ws.cell(r, 1).value, ws.cell(r, 3).value
    if m:
        for metric, c in (("Accuracy", 4), ("F1 Score", 5), ("AUC", 6)):
            means[(site[s], m, metric)] = (ws.cell(r, c).value, ws.cell(r, c).coordinate)
for r in range(3, ws.max_row + 1):
    ds, metric, method, fold, v = (ws.cell(r, c).value for c in (7, 8, 9, 10, 11))
    if ds is None:
        continue
    mv, mc = means[(ds, method, metric)]
    put("Source Data Fig 4", "Fig4", f"Fig4|{ds}|{method}|{metric}", f"{ds} | {method}", metric, fold,
        ws.cell(r, 11).coordinate, v, mv, mc)

# --- Fig 6(a): 33 rows (Metric, Method) x 16 folds; means in B:D of the first 11 rows ---------
ws = wb["Source Data Fig 6(a)"]
mm = {}
for r in range(3, 14):
    for metric, c in (("Accuracy", 2), ("F1", 3), ("AUC", 4)):
        mm[(metric, ws.cell(r, 1).value)] = (ws.cell(r, c).value, ws.cell(r, c).coordinate)
for r in range(3, 36):
    metric, method = ws.cell(r, 5).value, ws.cell(r, 6).value
    mv, mc = mm[(metric, method)]
    for k in range(16):
        c = ws.cell(r, 7 + k)
        put("Source Data Fig 6(a)", "Fig6a", f"Fig6a|{method}|{metric}", method, metric, k + 1,
            c.coordinate, c.value, mv, mc)

# --- Fig 6 (b): (Metric, Group, Fold, Value); Group means in B:D of rows 3-4 -------------------
ws = wb["Source Data Fig 6 (b)"]
# The sheet's column headers say C = "F1 score_mean", D = "AUC_mean"; the folds labelled AUC
# average to column C and those labelled F1 to column D. The mean is taken from the column
# whose value equals the mean of the folds (see checks.py, observation 3).
cols6b = {"Accuracy": 2, "AUC": 3, "F1 Score": 4}
rowof = {"Ours (R*R)": 3, "T*T": 4}
for r in range(3, ws.max_row + 1):
    metric, grp, fold, v = (ws.cell(r, c).value for c in (5, 6, 7, 8))
    if metric is None:
        continue
    mc = ws.cell(rowof[grp], cols6b[metric])
    put("Source Data Fig 6 (b)", "Fig6b", f"Fig6b|{grp}|{metric}", grp, metric, fold,
        ws.cell(r, 8).coordinate, v, mc.value, mc.coordinate)

# --- Fig 6(c): (Metric, Fold, Value); means in B:D of rows 3-5 (Overall, Female, Male) ---------
ws = wb["Source Data Fig 6(c)"]
sub = {"": 3, " (F)": 4, " (M)": 5}
base = {"Accuracy": 2, "F1 Score": 3, "AUC": 4}
for r in range(3, ws.max_row + 1):
    metric, fold, v = (ws.cell(r, c).value for c in (5, 6, 7))
    if metric is None:
        continue
    b, suf = (metric.split(" (")[0], " (" + metric.split(" (")[1]) if " (" in metric else (metric, "")
    mc = ws.cell(sub[suf], base[b])
    put("Source Data Fig 6(c)", "Fig6c", f"Fig6c|{metric}", metric, metric, fold,
        ws.cell(r, 7).coordinate, v, mc.value, mc.coordinate)

# --- Fig 7 (a), (b), (c): (Metric, Method) x 10 folds; means in B:D of the first block --------
for name, tag in (("Source Data Fig 7 (a)", "Fig7a"), ("Source Data Fig 7 (b)", "Fig7b"),
                  ("Source Data Fig 7 (c)", "Fig7c")):
    ws = wb[name]
    mm = {}
    for r in range(3, ws.max_row + 1):
        if ws.cell(r, 1).value:
            for metric, c in (("Accuracy", 2), ("F1 Score", 3), ("AUC", 4)):
                mm[(metric, clean(ws.cell(r, 1).value).replace("Model 5", "Model-5"))] = (
                    ws.cell(r, c).value, ws.cell(r, c).coordinate)
    for r in range(3, ws.max_row + 1):
        metric, method = ws.cell(r, 5).value, clean(ws.cell(r, 6).value)
        if metric is None:
            continue
        key = (metric, method.replace("Model 5", "Model-5"))
        if key not in mm:   # column A and F spell the last Fig 7(a) model name slightly differently
            key = (metric, [k[1] for k in mm if k[0] == metric][-1])
        mv, mc = mm[key]
        for k in range(10):
            c = ws.cell(r, 7 + k)
            put(name, tag, f"{tag}|{method}|{metric}", method, metric, k + 1, c.coordinate, c.value, mv, mc)

cols = ["sheet", "cell", "group", "labels", "metric", "fold", "published", "stated_mean", "stated_mean_cell"]
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
print(len(rows), "values in", len({r["group"] for r in rows}), "groups ->", OUT.name)
