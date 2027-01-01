# Data dictionary and verification

## Experimental keys

Every primary record is keyed by dataset, noise, rate_pct and seed. The two datasets are banking77 and clinc150. The noise names are symmetric, asymmetric and instance (ID). Rates are 20 and 40 percent. Seeds are 42, 52, 62, 72 and 82. These are paired runs across methods. Conditions reuse the same two datasets.

The full training pools contain 10,003 Banking77 and 14,998 CLINC150 requests. The separate validation schedules fit 9,002 Banking77 requests and use 1,001 for selection. CLINC150 uses its full training pool and 2,997 validation requests. Tests use 3,080 and 4,500 labels, respectively. Validation uses original annotations. For CLINC150 the prepared ordering excludes two train/test overlaps and three validation duplicates.

All array indices are zero-based. Load the NPZ files with NumPy and leave pickle loading disabled. This example recovers the changed and unchanged groups.

```python
import numpy as np

with np.load("data/banking77.npz") as a, np.load("data/banking77/asymmetric_40_42.npz") as b:
    M = a["train"] != b["z"]
    H = a["primary"] & ~M
    O = ~M & ~H
    print(M.sum(), H.sum(), O.sum())
```

## Input files

Each dataset NPZ contains integer train and test labels, fit and validation indices (`fit`, `vi`), the original and two-target maps (`orig`, `two`), and MiniLM neighbors and positive similarities (`near`, `sim`). Other fields hold original-label reference probabilities, difficulty, BERT masks, DistilBERT and SVM reference masks and SVM margins. Table 10 varies the quantile of the original reference difficulty, keeping the changed rows and scores fixed. Removing the progress filter includes every row above or tied at the cutoff. The kNN reference uses original labels. Fractional membership at the cutoff matches the primary reference mass before M is removed.

Inside each dataset directory, a file named by noise, rate and seed holds these fields.

| Keys | Contents |
|---|---|
| z, history, T, S | Observed labels, three epochs of observed-label confidence and archived scores |
| fixed_* | Tables 6 and 8 test predictions from the first worker |
| comparison_CE, comparison_S | Five-epoch predictions from the second worker in Table 9 |
| comparison_GCE | Supplementary GCE predictions, exponent 0.7 and five epochs from pretrained BERT |
| comparison_CE_matched, comparison_S_early | Table 9 predictions selected using the original validation labels |
| comparison_CE_val5, comparison_S_val5 | Saved test predictions from epoch five on the validation schedule |
| curve | Fitting-row confidence over ten epochs for Figure 3, structured noise at 40% |
| map1_* through map5_*, two_* | Alternative observed labels and T and S scores for Table 5 |
| T_coef_4, T_coef_5, S_coef_4, S_coef_5 | Coefficients in training order at asymmetric 40% |

Fields for conditional analyses occur only in their respective runs. The script reconstructs TSD as the product T times S. It also computes the fraction of observed-label disagreements among ten neighbors. This baseline differs from the kNN reference used to define H.

## Checks and statistical conventions

- The archived generator in `src/noise.py` replays the original corruption for every seed. The script compares complete label vectors, verifies the count of changes and checks nested uniform masks. See [mask audit](results/seed/mask_audit.csv) and [source-class counts](results/seed/changes_by_class.csv). The upper tail uses the full overlap at each rate and is left empty for nonuniform ID sampling. For the incremental block, subtract the first draw and its reference members from the available population before computing the hypergeometric survival probability. Seed 52 is retained.
- Permutations use seeds 91001 through 91005. Each keeps the original changed rows. The two-target draw uses the training seed plus 81100. Named edges and target counts are in `data/map_edges.csv` and `data/map_indegree.csv`.
- AUROC gives half credit to ties. Queue ties receive fractional inclusion. The bootstrap conditions on trained models. Paired 95% intervals use Student's t with four degrees of freedom and no multiplicity adjustment. Spearman correlations use six condition means per dataset.
- Macro-F1 is the unweighted mean of class F1 values. The original logs store fractions. Rebuilt classification tables report percentages and differences in percentage points. The decomposition in Section 9 separates errors following the class map from the remaining errors before subtracting CE.
- The main comparison uses batches of up to 16, with the denominator computed within each actual batch. The Table 7 replay reconstructs the two training orders and checks every archived coefficient. Permuting weights in Table 8 preserves their distribution. Ratio and class controls do not.
- Figure 3 and Table 1 follow different schedules. Compare `data/epoch_and_error_log.csv` with `results/seed/epochs.csv`. The epoch-three Banking77 means agree at three decimals only. The selection protocol in Table 9 considers epochs four through ten, keeps the earliest best validation score and uses patience two. The script checks the selected epochs and recomputes test F1 from their predictions.
- `data/epoch_logs.csv` and `data/comparison_history.csv` record the distinct schedules. The log names M1, M4 and M5 correspond to the primary comparison, map variants and epoch analysis. The original worker settings under `training/` contain source fingerprints for the training environment. They refer to the original training inputs. Use `SHA256SUMS` for the files in this release.
