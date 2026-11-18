# Reproducing data in "Enhancing depression diagnosis with augmented brain signal driven decorrelated graph neural networks" with a random number generator

**Summary**

- All 2,583 per-fold scores in the paper's Source Data sheets for Figs 3, 4, 6(a), 6(b), 6(c), 7(a), 7(b) and 7(c) (252 rows of 5, 10 or 16 folds) are reproduced by NumPy's default generator, `np.random.default_rng(seed).standard_normal`, at the printed two decimals.
- Recipe: draw one normal per fold, standardise each row to sample mean 0 and sample SD 1, then scale to the row's stated mean and a two-decimal SD. Rows of one seed take consecutive stream positions (20 seeds, from 1 to 311).
- The paper presents these values as results of "tenfold cross-validation", "5-fold cross-validation" and "leave-one-site-out" evaluation. It does not mention simulated or random scores.
- Rows from different models and figures that share a seed and position are perfectly correlated, for example Fig 3 BrainADNet, Fig 7(a) "GCN" and Fig 7(b) "w/o Decorrelation" (observation 6).

## Paper

Barman J., Yusuf M., Kumar S., Gandhi T. K. "Enhancing depression diagnosis with augmented brain signal driven decorrelated graph neural networks." *Communications Medicine* 2026; 6: 211. [doi:10.1038/s43856-026-01395-y](https://doi.org/10.1038/s43856-026-01395-y) · [Europe PMC](https://europepmc.org/article/PMC/PMC13069039). Affiliation in the XML: Indian Institute of Technology.

## Dataset

The article's Supplementary data file (`43856_2026_1395_MOESM2_ESM.xlsx`) holds one "Source Data" sheet per figure. Each row is one model, atlas or condition, with the score of every cross-validation fold plus a stated mean. `PMC13069039-brainadnet-fold-scores.csv` transcribes all 2,583 fold scores with their cell addresses and stated means.

What the paper says they are:

- Fig 3 (multiclass, three atlases, 14 models, Accuracy/F1/AUC): "Classification results obtained using tenfold cross-validation (n = 10)."
- Fig 4: "Classification results obtained using 5-fold cross-validation (n = 5)."
- Fig 6(a): "Classification performance is obtained using a leave-one-site-out cross-validation strategy across 16 independent sites (n = 16)." Fig 6(b), (c) and Fig 7 use tenfold cross-validation.
- Methods: "The evaluation of classical machine learning, deep learning and generative models is conducted using tenfold cross-validation, with performance measured in terms of Accuracy, AUC, and F1 Score."
- The Data availability statement names only the sheets Dataset_details and p _values of the file. A search of the article for "simulat", "random" and "seed" finds nothing.

## Finding

```python
import numpy as np
rng = np.random.default_rng(1)                  # Fig 3 Accuracy; seed 2 = F1, seed 3 = AUC
z = rng.standard_normal((42, 10))               # 3 atlases x 14 models, 10 folds each
z = (z - z.mean(1, keepdims=True)) / z.std(1, ddof=1, keepdims=True)
scores = np.round(mean[:, None] + sd[:, None] * z, 2)   # mean: the row's "Accuracy Mean" cell
```

- **What is reproduced.** Every fold score of the eight sheets: Fig 3 1,260 cells (126 rows; seeds 1, 2, 3 for Accuracy, F1, AUC; 42 consecutive rows of 10 draws each); Fig 4 135 (27 rows of 5; seeds 42 MDD, 18 rMDD, 28 FEDN); Fig 6(a) 528 (33 rows of 16, seed 42, consecutive); Fig 6(b) 60 (seeds 101, 202, 300); Fig 6(c) 90 (seeds 101-103, 205-207, 309-311); Fig 7(a) 150 and 7(b) 150 (seeds 1, 2, 3); Fig 7(c) 210 (seeds 10, 20, 30).
- **Means and SDs.** The mean is the mean the sheet states for the row. The SD is a two-decimal number per row, listed in `replay.py`. For every one of the 252 rows exactly one two-decimal SD reproduces all cells (observation 4), and it equals the sample SD of the generated values before rounding.
- **No hidden rows.** The 42 rows of each Fig 3 seed use draws 0-419 with no gap. Fig 4 skips two blocks of 15 draws per seed (positions 15-29 and 45-59).
- **Not stated by the paper.** The paper does not say the fold scores were generated, and the means and SDs are not given in the text apart from Table 1 (observation 8).

Run `python replay.py` (NumPy only). It writes `compare.csv`, exits non-zero on any mismatch and ends with:

    2583 of 2583 cells reproduced (252 groups, 20 distinct seeds, largest difference 5.00e-03).

## Published vs generated values

Four of the ten or more folds of six example rows; `compare.csv` has all 2,583 cells with the exact generator output and the difference (largest 0.005, the rounding step).

<table>
<tr><th rowspan="2">group (sheet · row · metric)</th><th rowspan="2">seed, offset</th><th rowspan="2">mean, sd</th><th colspan="2">fold 1</th><th colspan="2">fold 2</th><th colspan="2">fold 3</th><th colspan="2">fold 4</th></tr>
<tr><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th></tr>
<tr><td>Fig 3 · AAL · BrainADNet · Accuracy</td><td>1, 0</td><td>63.38, 3.84</td><td>64.08</td><td>64.08</td><td>66.83</td><td>66.83</td><td>63.99</td><td>63.99</td><td>54.53</td><td>54.53</td></tr>
<tr><td>Fig 3 · Craddock · SVM · AUC</td><td>3, 410</td><td>57.7, 3.5</td><td>58.25</td><td>58.25</td><td>58.94</td><td>58.94</td><td>54.30</td><td>54.30</td><td>61.10</td><td>61.10</td></tr>
<tr><td>Fig 4 · MDD · GATE · Accuracy</td><td>42, 0</td><td>55.76, 6.2</td><td>58.26</td><td>58.26</td><td>51.58</td><td>51.58</td><td>60.48</td><td>60.48</td><td>61.42</td><td>61.42</td></tr>
<tr><td>Fig 6(a) · BrainADNet · AUC</td><td>42, 512</td><td>67.66, 7.16</td><td>65.63</td><td>65.63</td><td>64.09</td><td>64.09</td><td>71.38</td><td>71.38</td><td>67.67</td><td>67.67</td></tr>
<tr><td>Fig 6(c) · Accuracy (F)</td><td>102, 0</td><td>66.77, 3.3</td><td>67.26</td><td>67.26</td><td>71.06</td><td>71.06</td><td>68.08</td><td>68.08</td><td>63.06</td><td>63.06</td></tr>
<tr><td>Fig 7(c) · BrainADNet · F1 Score</td><td>20, 60</td><td>69.53, 2.96</td><td>73.53</td><td>73.53</td><td>71.82</td><td>71.82</td><td>71.90</td><td>71.90</td><td>70.28</td><td>70.28</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. **Stated means.** The stated mean of each row equals the mean of its fold scores to within 0.003 (all 252 rows).
2. **Header mix-up in Fig 6(b).** The sheet labels column C "F1 score_mean" and column D "AUC_mean". The rows labelled AUC average to column C (73.5, 69.5) and the rows labelled F1 to column D (70, 67).
3. **SDs.** The sample SD of the printed folds is within 0.0026 of the recipe SD in every row. 50 of the 252 recipe SDs have only one decimal (for example 2.8, 3.2, 6.2 in Figs 6(b) and 4).
4. **Uniqueness.** In every row of 5, 10 and 16 folds exactly one two-decimal SD in 0.01-20 reproduces the row (27, 192 and 33 rows).
5. **Controls.** With the stream position moved by one draw, 0 of 252 rows reproduce; with 5 random seeds per row, 0 of 1,260 tries do. Standardising with the population SD (ddof=0) reproduces 49 of 252 with a different SD, which is round only by chance; ddof=1 reproduces all 252.
6. **Shared stream positions.** 221 distinct (seed, offset, folds) positions hold 252 rows; 16 positions are used by 47 rows, and all 16 span more than one figure. Rows at one position are affine copies of each other (r ≥ 0.99999): Fig 3 AAL-BrainADNet, Fig 7(a) Model-1 GCN and Fig 7(b) "w/o Decorrelation" (seeds 1, 2, 3); Fig 6(b) "Ours (R*R)" Accuracy and Fig 6(c) Accuracy (seed 101). Fig 4 MDD GATE Accuracy (5 folds) equals the first five folds of Fig 6(a) GCN (r = 1.000000, seed 42).
7. **Same model, different scores.** Fig 7(a) Model 5 and Fig 7(b) BrainADNet are identical in all 30 cells. Fig 7(c) BrainADNet has the same stated means but different fold scores (all 30 differ) and the same SDs. Fig 7(a) "Model 2 + Demographics" and Fig 7(c) "w/ Skip-connection & Demographics" have equal means (64.65, 65.57, 71.41) and no equal fold in 30.
8. **Table 1.** The BrainADNet row of Table 1 (MDD vs. HC, AAL) reads 67.05 ± 2.13, 73.59 ± 2.60, 69.53 ± 3.13. Fig 6(c) "Overall" has these means and exactly these recipe SDs. The Fig 7 BrainADNet rows have the same means but SDs 2.32, 2.01, 2.96.
9. **Fig 6(c) accuracy.** The text defines Accuracy as "the proportion of all depressed individuals (both male and female) correctly classified by the model", a weighted mean of the female and male accuracies on the same folds. The mean overall accuracy is 67.05, above both female (66.77) and male (63.63), and in 4 of 10 folds (1, 4, 7, 9) the overall value lies outside the female-male range.

## Not explained

- **Where the means and SDs come from.** The recipe takes the stated mean and a two-decimal SD per row as inputs. Only the Fig 6(c) "Overall" SDs match numbers printed in the paper (Table 1).
- **Fig 4 draws 15-29 and 45-59** of each seed. They may belong to rows not in the sheet.
- **Sheets not tested by the recipe:** Dataset_details and p_values hold demographics and p-values, not fold scores. The recipe was not applied to them.
- **Why Fig 7(c) BrainADNet differs from Fig 7(a)/(b)** while sharing means and SDs.

## Open checks

- The authors' code repository (reference 85, `https://github.com/yusufm423/decorr-gnn-mdd`) was not inspected.
- No earlier version (preprint or thesis) was found by one web search.
- The article's three tables were screened automatically with no match; that output is not included here.

## Technical notes

- The generator is NumPy's `default_rng` (PCG64); `standard_normal` consumes one draw per value. A shift of one draw or a random seed matches no row (observation 5); no other generator was tried in this repository.
- `replay.py` regenerates `mean + sd * z_std` and compares `round(x, 2)` with the printed value. `compare.csv` holds the unrounded output; "diff" is published minus generated.
- The `rngdetect` screen found the same blocks as affine maps `a + b * z` of raw draws. The sheet-level recipe above gives those maps: `b = sd / std(z)` and `a = mean - b * mean(z)`. The `rng.normal(a, b, n)` lines in the generator-details table below are the roundest such maps the screen found for each block, not the recipe the authors probably ran: they treat the raw draws as having mean `a` and SD `b`, while the recipe standardises them first. The screen's blocks cover 2,130 of the 2,583 cells; the rest follow from the same seeds and positions.
- The ordering of rows in Fig 3 is atlas (AAL, Dosenbach, Craddock) by model (BrainADNet, PopGCN, BNT, VAE, VAE-GAN, BrainGNN, TGCN, BrainNetCNN, GIN, GAT, GCN, RF, LR, SVM), the order of the sheet.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access supplementary-spreadsheet screen, 2026-11-09).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match. It does not establish how or why the values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper
presents as data or results exactly from a standard random-number generator with a
well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
authors probably used that language), so you do not need to trust any detection tool: run
them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and
this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
cell it reports as reproduced equals the published value, and any published cell that does
not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's
output. It does not show how they got there. There can be innocent explanations, such as a
placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
anonymisation. The sections above state what the paper says about the values and what is
still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(1)`, then `rng.normal(62.08, 5.79, 10)` | — | 0–9 | 10 of 10 |
| F1B2 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(1)`, then `rng.normal(54.147, 3.833, 40)` | — | 30–39 | 10 of 10 |
| F1B3 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(1)`, then `rng.normal(56.266, 5.619, 50)` | — | 40–49 | 10 of 10 |
| F1B4 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(1)`, then `rng.normal(54.394, 4.466, 60)` | — | 50–59 | 10 of 10 |
| F1B5 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(1)`, then `rng.normal(55.2899, 4.0865, 80)` | — | 70–79 | 10 of 10 |
| F1B6 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(1)`, then `rng.normal(53.172, 5.202, 90)` | — | 80–89 | 10 of 10 |
| F1B7 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(1)`, then `rng.normal(54.161, 3.671, 100)` | — | 90–99 | 10 of 10 |
| F1B8 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(1)`, then `rng.normal(56.005, 2.757, 110)` | — | 100–109 | 10 of 10 |
| F1B9 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(1)`, then `rng.normal(54.469, 5.071, 140)` | — | 130–139 | 10 of 10 |
| F1B10 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(1)`, then `rng.normal(58.891, 6.064, 150)` | — | 140–149 | 10 of 10 |
| F1B11 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(1)`, then `rng.normal(58.153, 3.725, 160)` | — | 150–159 | 10 of 10 |
| F1B12 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(1)`, then `rng.normal(55.965, 5.167, 180)` | — | 170–179 | 10 of 10 |
| F1B13 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(1)`, then `rng.normal(53.518, 3.677, 190)` | — | 180–189 | 10 of 10 |
| F1B14 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(1)`, then `rng.normal(52.353, 3.528, 200)` | — | 190–199 | 10 of 10 |
| F1B15 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(1)`, then `rng.normal(48.161, 2.831, 210)` | — | 200–209 | 10 of 10 |
| F1B16 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(1)`, then `rng.normal(56.129, 8.152, 220)` | — | 210–219 | 10 of 10 |
| F1B17 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(1)`, then `rng.normal(55.724, 5.475, 230)` | — | 220–229 | 10 of 10 |
| F1B18 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(1)`, then `rng.normal(54.753, 3.69, 250)` | — | 240–249 | 10 of 10 |
| F1B19 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(1)`, then `rng.normal(54.54, 7.43, 260)` | — | 250–259 | 10 of 10 |
| F1B20 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(1)`, then `rng.normal(55.25, 3.07, 270)` | — | 260–269 | 10 of 10 |
| F1B21 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(1)`, then `rng.normal(62.13, 7.32, 290)` | — | 280–289 | 10 of 10 |
| F1B22 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(1)`, then `rng.normal(56.7, 4.163, 300)` | — | 290–299 | 10 of 10 |
| F1B23 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(1)`, then `rng.normal(57.92, 5.97, 310)` | — | 300–309 | 10 of 10 |
| F1B24 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(1)`, then `rng.normal(60.448, 8.503, 330)` | — | 320–329 | 10 of 10 |
| F1B25 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(1)`, then `rng.normal(53.186, 2.632, 340)` | — | 330–339 | 10 of 10 |
| F1B26 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(1)`, then `rng.normal(52.178, 4.972, 350)` | — | 340–349 | 10 of 10 |
| F1B27 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(1)`, then `rng.normal(53.1303, 4.4986, 360)` | — | 350–359 | 10 of 10 |
| F1B28 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(1)`, then `rng.normal(55.591, 3.839, 370)` | — | 360–369 | 10 of 10 |
| F1B29 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(1)`, then `rng.normal(54.721, 5.813, 390)` | — | 380–389 | 10 of 10 |
| F1B30 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(1)`, then `rng.normal(52.587, 2.687, 410)` | — | 400–409 | 10 of 10 |
| F1B31 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(1)`, then `rng.normal(49.638, 2.705, 420)` | — | 410–419 | 10 of 10 |
| F2B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(2)`, then `rng.normal(48.026, 5.699, 20)` | — | 10–19 | 10 of 10 |
| F2B2 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(2)`, then `rng.normal(34.886, 2.092, 30)` | — | 20–29 | 10 of 10 |
| F2B3 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(2)`, then `rng.normal(38.409, 8.795, 40)` | — | 30–39 | 10 of 10 |
| F2B4 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(2)`, then `rng.normal(34.711, 4.61, 50)` | — | 40–49 | 10 of 10 |
| F2B5 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(2)`, then `rng.normal(30.398, 6.053, 60)` | — | 50–59 | 10 of 10 |
| F2B6 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(2)`, then `rng.normal(37.696, 5.862, 80)` | — | 70–79 | 10 of 10 |
| F2B7 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(2)`, then `rng.normal(38.396, 10.607, 90)` | — | 80–89 | 10 of 10 |
| F2B8 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(2)`, then `rng.normal(37.715, 7.554, 100)` | — | 90–99 | 10 of 10 |
| F2B9 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(2)`, then `rng.normal(40.726, 5.125, 110)` | — | 100–109 | 10 of 10 |
| F2B10 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(2)`, then `rng.normal(34.2263, 4.1284, 120)` | — | 110–119 | 10 of 10 |
| F2B11 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(2)`, then `rng.normal(39.374, 4.406, 130)` | — | 120–129 | 10 of 10 |
| F2B12 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(2)`, then `rng.normal(35.79, 3.6, 140)` | — | 130–139 | 10 of 10 |
| F2B13 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(2)`, then `rng.normal(44.485, 4.824, 150)` | — | 140–149 | 10 of 10 |
| F2B14 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(2)`, then `rng.normal(40.608, 3.876, 160)` | — | 150–159 | 10 of 10 |
| F2B15 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(2)`, then `rng.normal(36.841, 4.112, 170)` | — | 160–169 | 10 of 10 |
| F2B16 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(2)`, then `rng.normal(36.418, 7.488, 180)` | — | 170–179 | 10 of 10 |
| F2B17 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(2)`, then `rng.normal(31.633, 6.512, 190)` | — | 180–189 | 10 of 10 |
| F2B18 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(2)`, then `rng.normal(30.918, 5.204, 200)` | — | 190–199 | 10 of 10 |
| F2B19 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(2)`, then `rng.normal(34.146, 2.43, 210)` | — | 200–209 | 10 of 10 |
| F2B20 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(2)`, then `rng.normal(27.69, 6.15, 220)` | — | 210–219 | 10 of 10 |
| F2B21 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(2)`, then `rng.normal(33.8314, 2.1435, 230)` | — | 220–229 | 10 of 10 |
| F2B22 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(2)`, then `rng.normal(29.715, 2.903, 240)` | — | 230–239 | 10 of 10 |
| F2B23 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(2)`, then `rng.normal(36.45, 8.82, 250)` | — | 240–249 | 10 of 10 |
| F2B24 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(2)`, then `rng.normal(34.2855, 5.9611, 260)` | — | 250–259 | 10 of 10 |
| F2B25 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(2)`, then `rng.normal(29.726, 4.896, 280)` | — | 270–279 | 10 of 10 |
| F2B26 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(2)`, then `rng.normal(49.662, 4.996, 290)` | — | 280–289 | 10 of 10 |
| F2B27 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(2)`, then `rng.normal(40.707, 4.079, 300)` | — | 290–299 | 10 of 10 |
| F2B28 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(2)`, then `rng.normal(38.2, 7.318, 310)` | — | 300–309 | 10 of 10 |
| F2B29 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(2)`, then `rng.normal(42.81, 6.198, 320)` | — | 310–319 | 10 of 10 |
| F2B30 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(2)`, then `rng.normal(37.871, 8.932, 330)` | — | 320–329 | 10 of 10 |
| F2B31 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(2)`, then `rng.normal(32.098, 7.284, 340)` | — | 330–339 | 10 of 10 |
| F2B32 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(2)`, then `rng.normal(30.559, 5.307, 360)` | — | 350–359 | 10 of 10 |
| F2B33 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(2)`, then `rng.normal(40.647, 6.278, 370)` | — | 360–369 | 10 of 10 |
| F2B34 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(2)`, then `rng.normal(32.725, 5.387, 380)` | — | 370–379 | 10 of 10 |
| F2B35 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(2)`, then `rng.normal(42.31, 8.09, 390)` | — | 380–389 | 10 of 10 |
| F2B36 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(2)`, then `rng.normal(33.962, 4.668, 400)` | — | 390–399 | 10 of 10 |
| F2B37 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(2)`, then `rng.normal(43.355, 5.158, 410)` | — | 400–409 | 10 of 10 |
| F2B38 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(2)`, then `rng.normal(42.379, 5.623, 420)` | — | 410–419 | 10 of 10 |
| F3B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(3)`, then `rng.normal(60.71, 6.53, 20)` | — | 10–19 | 10 of 10 |
| F3B2 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(3)`, then `rng.normal(66.53, 5.283, 40)` | — | 30–39 | 10 of 10 |
| F3B3 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(3)`, then `rng.normal(59.67, 7.724, 50)` | — | 40–49 | 10 of 10 |
| F3B4 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(3)`, then `rng.normal(54.938, 5.074, 60)` | — | 50–59 | 10 of 10 |
| F3B5 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(3)`, then `rng.normal(60.948, 2.568, 70)` | — | 60–69 | 10 of 10 |
| F3B6 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(3)`, then `rng.normal(62.675, 2.854, 80)` | — | 70–79 | 10 of 10 |
| F3B7 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(3)`, then `rng.normal(62.479, 3.42, 90)` | — | 80–89 | 10 of 10 |
| F3B8 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(3)`, then `rng.normal(61.945, 5.105, 100)` | — | 90–99 | 10 of 10 |
| F3B9 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(3)`, then `rng.normal(64.971, 5.326, 110)` | — | 100–109 | 10 of 10 |
| F3B10 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'AAL' | `rng = np.random.default_rng(3)`, then `rng.normal(57.812, 3.972, 140)` | — | 130–139 | 10 of 10 |
| F3B11 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(3)`, then `rng.normal(71.36, 3.73, 150)` | — | 140–149 | 10 of 10 |
| F3B12 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(3)`, then `rng.normal(62.14, 7.39, 160)` | — | 150–159 | 10 of 10 |
| F3B13 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(3)`, then `rng.normal(67.572, 4.009, 170)` | — | 160–169 | 10 of 10 |
| F3B14 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(3)`, then `rng.normal(55.62, 7.51, 180)` | — | 170–179 | 10 of 10 |
| F3B15 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(3)`, then `rng.normal(55.1, 5.46, 190)` | — | 180–189 | 10 of 10 |
| F3B16 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(3)`, then `rng.normal(54.524, 4.193, 200)` | — | 190–199 | 10 of 10 |
| F3B17 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(3)`, then `rng.normal(57.863, 2.615, 210)` | — | 200–209 | 10 of 10 |
| F3B18 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(3)`, then `rng.normal(59.9185, 11.9464, 220)` | — | 210–219 | 10 of 10 |
| F3B19 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(3)`, then `rng.normal(61.1355, 4.0988, 230)` | — | 220–229 | 10 of 10 |
| F3B20 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(3)`, then `rng.normal(60.954, 5.101, 240)` | — | 230–239 | 10 of 10 |
| F3B21 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(3)`, then `rng.normal(54.577, 4.555, 260)` | — | 250–259 | 10 of 10 |
| F3B22 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(3)`, then `rng.normal(53.706, 6.917, 270)` | — | 260–269 | 10 of 10 |
| F3B23 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Dosenbach' | `rng = np.random.default_rng(3)`, then `rng.normal(46.19, 5.99, 280)` | — | 270–279 | 10 of 10 |
| F3B24 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(3)`, then `rng.normal(72.838, 3.723, 290)` | — | 280–289 | 10 of 10 |
| F3B25 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(3)`, then `rng.normal(61.17, 3.146, 300)` | — | 290–299 | 10 of 10 |
| F3B26 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(3)`, then `rng.normal(70.512, 3.813, 310)` | — | 300–309 | 10 of 10 |
| F3B27 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(3)`, then `rng.normal(68.417, 4.592, 320)` | — | 310–319 | 10 of 10 |
| F3B28 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(3)`, then `rng.normal(61.01, 3.75, 350)` | — | 340–349 | 10 of 10 |
| F3B29 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(3)`, then `rng.normal(55.197, 5.711, 360)` | — | 350–359 | 10 of 10 |
| F3B30 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(3)`, then `rng.normal(66.25, 4.274, 370)` | — | 360–369 | 10 of 10 |
| F3B31 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(3)`, then `rng.normal(57.189, 6.928, 380)` | — | 370–379 | 10 of 10 |
| F3B32 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(3)`, then `rng.normal(67.0336, 4.6356, 390)` | — | 380–389 | 10 of 10 |
| F3B33 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(3)`, then `rng.normal(58.705, 7.653, 400)` | — | 390–399 | 10 of 10 |
| F3B34 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(3)`, then `rng.normal(56, 3.832, 410)` | — | 400–409 | 10 of 10 |
| F3B35 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 3], row 'Craddock' | `rng = np.random.default_rng(3)`, then `rng.normal(56.627, 2.985, 420)` | — | 410–419 | 10 of 10 |
| F4B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6 (b)], column 'Value' | `rng = np.random.default_rng(101)`, then `rng.normal(65.212, 2.987, 20)` | — | 10–19 | 10 of 10 |
| F5B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6 (b)], column 'Value' | `rng = np.random.default_rng(202)`, then `rng.normal(69.079, 4.268, 20)` | — | 10–19 | 10 of 10 |
| F6B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6 (b)], column 'Value' | `rng = np.random.default_rng(300)`, then `rng.normal(67.324, 4.58, 20)` | — | 10–19 | 10 of 10 |
| F7B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'GCN' | `rng = np.random.default_rng(42)`, then `rng.normal(52.97, 8.39, 16)` | — | 0–15 | 16 of 16 |
| F7B2 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'GIN' | `rng = np.random.default_rng(42)`, then `rng.normal(55.51, 10.15, 32)` | — | 16–31 | 16 of 16 |
| F7B3 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'GAT' | `rng = np.random.default_rng(42)`, then `rng.normal(52.6304, 13.8933, 48)` | — | 32–47 | 16 of 16 |
| F7B4 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'BrainNetCNN' | `rng = np.random.default_rng(42)`, then `rng.normal(46.4437, 12.0168, 80)` | — | 64–79 | 16 of 16 |
| F7B5 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'TGCN' | `rng = np.random.default_rng(42)`, then `rng.normal(55.85, 12.586, 96)` | — | 80–95 | 16 of 16 |
| F7B6 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'BNT' | `rng = np.random.default_rng(42)`, then `rng.normal(60.656, 7.32, 112)` | — | 96–111 | 16 of 16 |
| F7B7 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'PopGCN' | `rng = np.random.default_rng(42)`, then `rng.normal(60.146, 4.158, 128)` | — | 112–127 | 16 of 16 |
| F7B8 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'VAE' | `rng = np.random.default_rng(42)`, then `rng.normal(59.4995, 6.4571, 144)` | — | 128–143 | 16 of 16 |
| F7B9 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'VAE-GAN' | `rng = np.random.default_rng(42)`, then `rng.normal(59.872, 9.811, 160)` | — | 144–159 | 16 of 16 |
| F7B10 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'BrainADNet' | `rng = np.random.default_rng(42)`, then `rng.normal(62.4951, 8.4377, 176)` | — | 160–175 | 16 of 16 |
| F7B11 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'F1' | `rng = np.random.default_rng(42)`, then `rng.normal(53.304, 8.6, 192)` | — | 176–191 | 16 of 16 |
| F7B12 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'F1' | `rng = np.random.default_rng(42)`, then `rng.normal(59.2243, 7.7583, 208)` | — | 192–207 | 16 of 16 |
| F7B13 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'F1' | `rng = np.random.default_rng(42)`, then `rng.normal(58.32, 10.374, 224)` | — | 208–223 | 16 of 16 |
| F7B14 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'F1' | `rng = np.random.default_rng(42)`, then `rng.normal(52.452, 6.788, 240)` | — | 224–239 | 16 of 16 |
| F7B15 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'F1' | `rng = np.random.default_rng(42)`, then `rng.normal(46.868, 5.757, 256)` | — | 240–255 | 16 of 16 |
| F7B16 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'F1' | `rng = np.random.default_rng(42)`, then `rng.normal(63.016, 12.884, 272)` | — | 256–271 | 16 of 16 |
| F7B17 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'F1' | `rng = np.random.default_rng(42)`, then `rng.normal(57.756, 6.199, 288)` | — | 272–287 | 16 of 16 |
| F7B18 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'F1' | `rng = np.random.default_rng(42)`, then `rng.normal(63.0434, 3.9152, 304)` | — | 288–303 | 16 of 16 |
| F7B19 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'F1' | `rng = np.random.default_rng(42)`, then `rng.normal(57.423, 7.287, 320)` | — | 304–319 | 16 of 16 |
| F7B20 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'F1' | `rng = np.random.default_rng(42)`, then `rng.normal(59.679, 6.654, 336)` | — | 320–335 | 16 of 16 |
| F7B21 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'F1' | `rng = np.random.default_rng(42)`, then `rng.normal(63.307, 7.981, 352)` | — | 336–351 | 16 of 16 |
| F7B22 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'AUC' | `rng = np.random.default_rng(42)`, then `rng.normal(56.981, 8.304, 368)` | — | 352–367 | 16 of 16 |
| F7B23 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'AUC' | `rng = np.random.default_rng(42)`, then `rng.normal(59.037, 7.025, 384)` | — | 368–383 | 16 of 16 |
| F7B24 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'AUC' | `rng = np.random.default_rng(42)`, then `rng.normal(55.249, 8.791, 400)` | — | 384–399 | 16 of 16 |
| F7B25 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'AUC' | `rng = np.random.default_rng(42)`, then `rng.normal(50.138, 7.395, 416)` | — | 400–415 | 16 of 16 |
| F7B26 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'AUC' | `rng = np.random.default_rng(42)`, then `rng.normal(50.756, 6.457, 432)` | — | 416–431 | 16 of 16 |
| F7B27 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'AUC' | `rng = np.random.default_rng(42)`, then `rng.normal(63.8588, 5.8465, 464)` | — | 448–463 | 16 of 16 |
| F7B28 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'AUC' | `rng = np.random.default_rng(42)`, then `rng.normal(64.357, 5.389, 480)` | — | 464–479 | 16 of 16 |
| F7B29 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'AUC' | `rng = np.random.default_rng(42)`, then `rng.normal(58.966, 13.951, 496)` | — | 480–495 | 16 of 16 |
| F7B30 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'AUC' | `rng = np.random.default_rng(42)`, then `rng.normal(64.8038, 8.3218, 528)` | — | 512–527 | 16 of 16 |
| F7B31 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'BrainGNN' | `rng = np.random.default_rng(42)`, then `rng.normal(48.735, 10.086, 64)` | — | 48–63 | 15 of 15 |
| F7B32 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'AUC' | `rng = np.random.default_rng(42)`, then `rng.normal(65.7, 6.208, 512)` | — | 496–511 | 15 of 15 |
| F7B33 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(a)], row 'AUC' | `rng = np.random.default_rng(42)`, then `rng.normal(56.241, 7.292, 444)` | — | 432–443 | 12 of 12 |
| F8B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(c)], column 'Value' | `rng = np.random.default_rng(102)`, then `rng.normal(65.721, 2.467, 10)` | — | 0–9 | 10 of 10 |
| F9B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(c)], column 'Value' | `rng = np.random.default_rng(103)`, then `rng.normal(64.8977, 3.3509, 10)` | — | 0–9 | 10 of 10 |
| F10B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(c)], column 'Value' | `rng = np.random.default_rng(206)`, then `rng.normal(72.61, 3.653, 10)` | — | 0–9 | 10 of 10 |
| F11B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(c)], column 'Value' | `rng = np.random.default_rng(207)`, then `rng.normal(68.19, 3.158, 10)` | — | 0–9 | 10 of 10 |
| F12B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(c)], column 'Value' | `rng = np.random.default_rng(309)`, then `rng.normal(71.316, 2.655, 10)` | — | 0–9 | 10 of 10 |
| F13B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(c)], column 'Value' | `rng = np.random.default_rng(310)`, then `rng.normal(68.56, 7.21, 10)` | — | 0–9 | 10 of 10 |
| F14B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 6(c)], column 'Value' | `rng = np.random.default_rng(311)`, then `rng.normal(64.9, 6.604, 10)` | — | 0–9 | 10 of 10 |
| F15B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (a)], row 'Model-1: GCN' | `rng = np.random.default_rng(1)`, then `rng.normal(62.03, 6.27, 10)` | — | 0–9 | 10 of 10 |
| F15B2 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (a)], row 'Model-2: Model 1+Skip-connection' | `rng = np.random.default_rng(1)`, then `rng.normal(65.463, 10.95, 20)` | — | 10–19 | 10 of 10 |
| F15B3 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (a)], row 'Model-3: Model 2+Demographics' | `rng = np.random.default_rng(1)`, then `rng.normal(65.553, 3.305, 30)` | — | 20–29 | 10 of 10 |
| F15B4 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (a)], row 'Model-4: Model 3+Decorrelation' | `rng = np.random.default_rng(1)`, then `rng.normal(64.413, 3.522, 40)` | — | 30–39 | 10 of 10 |
| F15B5 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (a)], row 'Model 5: Model 4+Sliding window (BrainADNet)' | `rng = np.random.default_rng(1)`, then `rng.normal(67.722, 3.514, 50)` | — | 40–49 | 10 of 10 |
| F16B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (a)], row 'F1 Score' | `rng = np.random.default_rng(2)`, then `rng.normal(65.039, 10.369, 20)` | — | 10–19 | 10 of 10 |
| F16B2 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (a)], row 'F1 Score' | `rng = np.random.default_rng(2)`, then `rng.normal(66.06, 3.846, 30)` | — | 20–29 | 10 of 10 |
| F16B3 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (a)], row 'F1 Score' | `rng = np.random.default_rng(2)`, then `rng.normal(63.901, 7.872, 40)` | — | 30–39 | 10 of 10 |
| F16B4 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (a)], row 'F1 Score' | `rng = np.random.default_rng(2)`, then `rng.normal(69.3, 2.48, 50)` | — | 40–49 | 10 of 10 |
| F16B5 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (a)], row 'F1 Score' | `rng = np.random.default_rng(2)`, then `rng.normal(62.674, 5.137, 10)` | — | 0–9 | 9 of 9 |
| F17B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (a)], row 'AUC' | `rng = np.random.default_rng(3)`, then `rng.normal(68.659, 1.759, 10)` | — | 0–9 | 10 of 10 |
| F17B2 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (a)], row 'AUC' | `rng = np.random.default_rng(3)`, then `rng.normal(70.857, 7.139, 20)` | — | 10–19 | 10 of 10 |
| F17B3 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (a)], row 'AUC' | `rng = np.random.default_rng(3)`, then `rng.normal(68.996, 5.497, 30)` | — | 20–29 | 10 of 10 |
| F17B4 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (a)], row 'AUC' | `rng = np.random.default_rng(3)`, then `rng.normal(72.85, 3.38, 40)` | — | 30–39 | 10 of 10 |
| F17B5 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (a)], row 'AUC' | `rng = np.random.default_rng(3)`, then `rng.normal(72.802, 2.724, 50)` | — | 40–49 | 10 of 10 |
| F18B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (b)], row 'w/o Skip-connection' | `rng = np.random.default_rng(1)`, then `rng.normal(66.89, 5.37, 20)` | — | 10–19 | 10 of 10 |
| F18B2 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (b)], row 'w/o Decorrelation' | `rng = np.random.default_rng(1)`, then `rng.normal(65.143, 3.286, 10)` | — | 0–9 | 10 of 10 |
| F18B3 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (b)], row 'w/o Demographics' | `rng = np.random.default_rng(1)`, then `rng.normal(63.523, 1.756, 40)` | — | 30–39 | 10 of 10 |
| F18B4 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (b)], row 'BrainADNet' | `rng = np.random.default_rng(1)`, then `rng.normal(67.722, 3.514, 50)` | — | 40–49 | 10 of 10 |
| F19B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (b)], row 'F1 Score' | `rng = np.random.default_rng(2)`, then `rng.normal(67.5043, 5.3386, 20)` | — | 10–19 | 10 of 10 |
| F19B2 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (b)], row 'F1 Score' | `rng = np.random.default_rng(2)`, then `rng.normal(67.78, 2.67, 30)` | — | 20–29 | 10 of 10 |
| F19B3 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (b)], row 'F1 Score' | `rng = np.random.default_rng(2)`, then `rng.normal(63.419, 5.849, 40)` | — | 30–39 | 10 of 10 |
| F19B4 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (b)], row 'F1 Score' | `rng = np.random.default_rng(2)`, then `rng.normal(69.3, 2.48, 50)` | — | 40–49 | 10 of 10 |
| F20B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (b)], row 'AUC' | `rng = np.random.default_rng(3)`, then `rng.normal(70.188, 3.487, 30)` | — | 20–29 | 10 of 10 |
| F20B2 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (b)], row 'AUC' | `rng = np.random.default_rng(3)`, then `rng.normal(70.1196, 2.7138, 40)` | — | 30–39 | 10 of 10 |
| F20B3 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (b)], row 'AUC' | `rng = np.random.default_rng(3)`, then `rng.normal(72.802, 2.724, 50)` | — | 40–49 | 10 of 10 |
| F20B4 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (b)], row 'AUC' | `rng = np.random.default_rng(3)`, then `rng.normal(72.61, 3.91, 20)` | — | 10–19 | 10 of 10 |
| F20B5 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (b)], row 'AUC' | `rng = np.random.default_rng(3)`, then `rng.normal(72.034, 1.713, 10)` | — | 0–9 | 9 of 9 |
| F21B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'w/ Sliding window & Demographics' | `rng = np.random.default_rng(10)`, then `rng.normal(66.332, 3.534, 10)` | — | 0–9 | 10 of 10 |
| F21B2 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'w/ Skip-connection & Demographics' | `rng = np.random.default_rng(10)`, then `rng.normal(67.718, 5.712, 20)` | — | 10–19 | 10 of 10 |
| F21B3 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'w/ Skip-connection & Sliding window' | `rng = np.random.default_rng(10)`, then `rng.normal(63.296, 4.367, 30)` | — | 20–29 | 10 of 10 |
| F21B4 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'w/ Decorrelation & Sliding window' | `rng = np.random.default_rng(10)`, then `rng.normal(63.002, 4.558, 50)` | — | 40–49 | 10 of 10 |
| F21B5 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'BrainADNet' | `rng = np.random.default_rng(10)`, then `rng.normal(68.647, 2.661, 70)` | — | 60–69 | 10 of 10 |
| F22B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'F1 Score' | `rng = np.random.default_rng(20)`, then `rng.normal(67.754, 2.748, 10)` | — | 0–9 | 10 of 10 |
| F22B2 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'F1 Score' | `rng = np.random.default_rng(20)`, then `rng.normal(68.803, 8.557, 20)` | — | 10–19 | 10 of 10 |
| F22B3 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'F1 Score' | `rng = np.random.default_rng(20)`, then `rng.normal(63.044, 2.726, 30)` | — | 20–29 | 10 of 10 |
| F22B4 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'F1 Score' | `rng = np.random.default_rng(20)`, then `rng.normal(66.694, 3.102, 40)` | — | 30–39 | 10 of 10 |
| F22B5 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'F1 Score' | `rng = np.random.default_rng(20)`, then `rng.normal(63.718, 3.4, 50)` | — | 40–49 | 10 of 10 |
| F22B6 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'F1 Score' | `rng = np.random.default_rng(20)`, then `rng.normal(64.097, 5.695, 60)` | — | 50–59 | 10 of 10 |
| F22B7 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'F1 Score' | `rng = np.random.default_rng(20)`, then `rng.normal(69.898, 2.003, 70)` | — | 60–69 | 10 of 10 |
| F23B1 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'AUC' | `rng = np.random.default_rng(30)`, then `rng.normal(70.12, 3.32, 10)` | — | 0–9 | 10 of 10 |
| F23B2 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'AUC' | `rng = np.random.default_rng(30)`, then `rng.normal(67.73, 7.74, 20)` | — | 10–19 | 10 of 10 |
| F23B3 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'AUC' | `rng = np.random.default_rng(30)`, then `rng.normal(70.59, 4.82, 30)` | — | 20–29 | 10 of 10 |
| F23B4 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'AUC' | `rng = np.random.default_rng(30)`, then `rng.normal(71.568, 4.192, 40)` | — | 30–39 | 10 of 10 |
| F23B5 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'AUC' | `rng = np.random.default_rng(30)`, then `rng.normal(68.392, 5.588, 50)` | — | 40–49 | 10 of 10 |
| F23B6 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'AUC' | `rng = np.random.default_rng(30)`, then `rng.normal(68.826, 2.657, 60)` | — | 50–59 | 10 of 10 |
| F23B7 | 43856_2026_1395_MOESM2_ESM.xlsx [Source Data Fig 7 (c)], row 'AUC' | `rng = np.random.default_rng(30)`, then `rng.normal(74.402, 1.788, 70)` | — | 60–69 | 10 of 10 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `PMC13069039-brainadnet-fold-scores.csv` | the 2,583 published fold scores with cell, group and stated mean |
| `replay.py` | regenerates every fold score with NumPy and compares each cell; writes `compare.csv` |
| `checks.py` | the supporting observations and controls above |
| `transcribe.py` | rebuilds the CSV from the workbook (needs `openpyxl` and the workbook in `sources/`) |
| `compare.csv` | published, generated and diff for every cell |
| `requirements.txt` | `numpy` |
| `sources/` | the workbook and the article XML, kept locally, not committed |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Acknowledgements). "Jyotismita Barman is supported by the Tata Consultancy Services Research Scholar Program (TCS-RSP), and Sandeep Kumar is supported by the CRG Government of India (RP04820G)."

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.
