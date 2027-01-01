# Configuration and scope of the replay

| Component | Settings | Evidence |
|---|---|---|
| Primary reference | BERT, original labels, seed 42, three epochs, quantile 0.8, final confidence greater than initial confidence | Archived metadata and exact confidence histories |
| Reference vote | Three BERT fits configured with seeds 42, 52 and 62. Majority requires at least two votes | Configuration and masks. The replay checks the vote against the stored majority |
| DistilBERT reference | distilbert-base-uncased configured for three epochs, seed 52 | Archived job configuration and output mask |
| Reference refit schedule | Configured AdamW, learning rate 0.00002, 6% linear warmup then linear decay, physical batch 2, eight accumulation steps, length 128 | Reference job settings only. Do not apply these settings to the main five-seed models |
| Character SVM | Word-boundary character 3–5 grams, sublinear TF–IDF, minimum document frequency 2, linear SVC with C=1. Five shuffled stratified splits, seed 210 | [Reference source](training/m145/rebuild_svm.py) and saved margins |
| Mapping and neighborhood | Frozen all-mpnet-base-v2 class map and all-MiniLM-L6-v2 neighbor graph, 10 neighbors, self excluded | Prepared maps, neighbor indices and similarities |
| Main model | bert-base-uncased, AdamW, epsilon 1e-8, weight decay 0.01, 6% warmup, peak 0.00002, linear decay, clipping 1, length 128, training batch 16, evaluation batch 64, FP16 mixed precision | [Main settings](training/m145/m145_settings.json) |
| GPU environment | Two Tesla T4 devices for separate jobs, PyTorch 2.11.0+cu130, Transformers 4.46.3, NumPy 2.1.3 | Run settings, separate from CPU replay dependencies |
| Validation | 9,002 fitting and 1,001 validation rows on Banking77. CLINC150 uses its separate validation data, with 2,997 rows retained. Original validation labels. Checkpoints eligible from epoch four with patience two | Prepared indices, epoch histories and [worker](training/m6/worker.py) |
| GCE | Exponent 0.7, five epochs from pretrained BERT, no common CE warmup | [Comparison settings](training/m6/m6_settings.json) and prediction vectors |

The primary reference metadata match the archived training counts and probability histories. The refit and DistilBERT settings above describe the archived job definitions. The release has the output masks and lacks an individual execution log tying each refit to a configuration. The archived SVM training script requires the original utterances. It documents feature construction and is outside the CPU replay.

The 710 checked prediction vectors consist of 290 fixed-budget and control runs, 300 comparison records including GCE and the selected checkpoints, and 120 epoch-five snapshots from the longer schedules. Some records share a training history. They do not constitute 710 independent fits.
