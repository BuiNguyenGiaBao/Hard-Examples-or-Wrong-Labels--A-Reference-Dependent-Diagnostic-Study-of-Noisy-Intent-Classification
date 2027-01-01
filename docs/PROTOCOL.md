# Evidence and protocol

## Experimental units

The primary factorial design uses Banking77 and CLINC150, symmetric, asymmetric and instance-dependent corruption at 20% and 40%, and seeds 42, 52, 62, 72 and 82. Each condition has five paired runs. There are 60 dataset, noise, rate and seed combinations. The stored three-seed history is separate. New seeds 72 and 82 have prepared noisy labels and new results, with no historical counterparts.

Input rows are zero-based. The training, validation and test JSON objects contain text and integer labels. The dataset NPZs store fit and vi indices, hard masks, semantic neighbor IDs and similarities, two candidate targets, the original map and observed labels keyed by mechanism, percent and seed. The reference NPZs include original difficulty, reference masks, BERT refits and linear SVM margins. The original BERT references, MPNet targets and MiniLM neighbor graphs are frozen inputs. Their upstream encoder training and graph construction are outside the refit launcher.

Banking77 has 10,003 training rows. The validation branch uses 9,002 fit and 1,001 validation rows. The CLINC150 training order can be reconstructed by removing exact train/test text overlaps at source training indices 12066 and 14018, then sorting stably by intent and encoding labels alphabetically. This yields 14,998 training rows. The initial preprocessing rationale is unknown. Three validation duplicates were excluded, leaving 2,997. See reference/archive_clinc*. The ID mechanism uses the reference difficulty and is a dependent stress test. Validation selects epochs under a pre-existing corruption design.

## M145

- **Corruption.** The replay uses the archived NumPy generator and round(rate × N) rows. Symmetric noise samples a different label. Asymmetric noise uses one fixed alternative per source. ID selection is weighted by exp((difficulty − maximum)/0.25) with clipping as in noise.py. The uniform-sampling tail calculation is omitted for ID. Shared indices across symmetric and asymmetric runs are possible when the same seed and rate are used.
- **Ranking.** M contains changed labels. H contains members of the reference hard set outside M. O is the remainder. T is one minus mean observed-label confidence. S is the positive gap between the strongest neighboring label and the observed label, using ten cosine-weighted neighbors. TSD = T × S is a secondary comparison. Ties receive half credit in AUROC. Seven row/run S values differed by more than 1e-5 between the older archive and graph replay. See data/checks.json. The five-seed runs use the frozen graph consistently.
- **M1.** Three CE epochs are shared, then CE, T, S and TSD run through epochs 4 and 5. Weights are max(0.05, 1 − score), normalized by the actual weight sum in each physical batch of up to 16. Two control cells add two floors, H/O ratio matching, class matching and permutation of temporal weights. The actual loss coefficients are distinct from gradient magnitudes. The original pairwise normalization is not part of the default five-seed tables.
- **M2.** References include the original BERT, a majority of three BERT reruns, DistilBERT and a cross-fitted character TF-IDF LinearSVC. Group labels do not establish independent human correctness. The two sets of 200 forms are blank.
- **M3.** For recall 80% or budgets of 10% and 20%, all items above threshold enter the queue. The boundary tie receives the minimum common fractional inclusion needed to meet the target. Fractional counts are expectations. PR curves use M versus all unchanged rows, with at most 301 displayed points per curve.
- **M4.** At 40% asymmetric noise each alternative mapping keeps the original changed rows. Five conjugated maps use permutation seeds 91001 through 91005. The two-target alternative samples one of two target classes per changed row. The 70 mapping records include 10 original maps shared with M1.
- **M5.** One 10-epoch CE schedule yields cumulative and last-epoch AUROC. Prefixes 1, 3, 5 and 10 are observations along one trajectory. Selection uses the highest validation macro-F1, earliest on ties. These are separate from the early-stopping experiments in M6.
- **M7.** Spearman is descriptive over six condition means per dataset. The scatter plot identifies mechanism and rate. The 12 conditions share data.

M145 has 290 classification arms, 60 original score records, 60 extra map records and 60 curves, totaling 470. Log regeneration uses runs/m145_logs.zip. The array verifier can independently recompute the per-example diagnostics. T and S refer to suspicion scores, so larger values indicate higher review priority.

## M6 and statistical reporting

The fixed-budget branches use full training data. CE and S share three CE epochs before branching. ELR uses beta 0.7 and strength 3, GCE uses q = 0.7. On the separate 10-epoch validation schedule, early stopping freezes selection after two non-improvements. CE_early starts selection at epoch 1. CE_matched and S_early start at epoch 4. CE_val5 and S_val5 use epoch 5 within this schedule. Test predictions are evaluated after selection. There are four jobs and nine prediction sets per configuration.

Both suites use BERT-base-uncased, 128 tokens maximum, dynamic padding, AdamW, peak LR 2e-5 with 6% linear warmup then linear decay, weight decay 0.01 and clipping at 1. M145 normalizes weights in NumPy float64 before converting coefficients to float32. M6 uses tensor operations for that step. Retain the paired comparisons within their original suite.

AUROC, macro-F1 and accuracy are fractions. Columns labeled pp report percentage points. Paired intervals use a two-sided Student-t critical value with four degrees of freedom and sample SD of the five differences. They have no multiple-comparison adjustment. The within-seed M/H bootstrap uses 1,000 separate resamples of M and H with percentile bounds. It does not estimate retraining variation.
