# Historical DAPT / TAPT experiment audit

**Scope:** the completed domain-adaptation experiment in `AI-Paper-main/maib-bert-pretraining-server`, not the original paper's architecture study and not the newer frozen-BERT run on Colab. Sources are pinned to commit `203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55`. No training was run for this audit.

The experiment used **two data sources, three encoder initializations and one supervised classification task**. DAPT used a separate unlabeled corpus during masked language modeling (MLM). TAPT reused the labeled dataset's training **text**, without labels, during MLM. Every classifier was then trained on the same labeled MAIB training split. No classifier was trained or tested on external-corpus labels.

![Historical data and encoders](01_data_and_encoders.png)

![Historical architecture and evaluation](02_model_and_evaluation.png)

[Download the complete PDF report](dapt_tapt_complete_experiment_report.pdf) · [Download the seven-page charts supplement](historical_dapt_tapt_charts.pdf) · [Download only the two maps](dapt_tapt_experiment_maps.pdf) · [Per-seed results](per_seed_results.csv) · [Class-by-split counts](class_split_counts.csv) · [Recorded data and MLM provenance](provenance.json)

## 1. Dataset A: labeled MAIB incident type reports

- **Input:** [`baker-street/maib-incident-reports-5K`](https://huggingface.co/datasets/baker-street/maib-incident-reports-5K), file `maib-incident-reports-dataset.jsonl`, using `text` and `label`. The code downloads the file by dataset name; it does not pin a Hugging Face revision in the historical run.
- **Preparation:** normalize whitespace, merge case-only label variants, remove conflicting and exact duplicates. The saved run started with **5,768** reports and **11** classes; it dropped **one exact duplicate**, **no conflicting-label duplicates**, `Hull Failure` (3) and `Non-accidental Event` (2) under its 20-example minimum. **5,762** records across **9** remaining classes entered the split.
- **Split:** stratified 70/15/15 with split seed **42**, using the same two-step split for every supervised run: **4,033 train / 864 validation / 865 test**. Original test text/order fingerprint: `19d5663b5380a57f`. The run checked expected counts per test class; the fingerprint refers to ordered normalized test texts. The split seed is separate from the model seeds.
- **Use:** the train texts alone supplied TAPT's 4,033 MLM examples (268,908 words). Train text and labels supplied supervised learning. The 864 validation texts supplied fixed-mask MLM checkpoint selection, and their labels were used for supervised validation only. The 865 test labels were not used for training or checkpoint selection.

Sources: [preparation code](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/step1_prepare_data.py), [data summary](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/reports/data_summary.json), and [corpus construction](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/step2_build_corpus.py).

## 2. Dataset B: external, unlabeled maritime text

- **Sources:** older MAIB investigation reports, safety bulletins, and MAIB Safety Digests. The [download script](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/step0_download_sources.py) uses the [GOV.UK reports collection](https://www.gov.uk/maib-reports) and [Safety Digests collection](https://www.gov.uk/government/collections/maib-safety-digests); its defaults are **1990–2020**. That is the downloader's configured range, not a document-by-document historical manifest. The audited Git tree does not contain that download manifest or the extracted corpus.
- **Actual retained corpus:** **1,348 files** yielded **74,231** text chunks. Filtering removed **176** short chunks and **1,008** duplicates. The saved overlap check reported **0** exact and **0** near-copy removals against labeled train, validation and test texts. Retained: **73,047 chunks**, of which **61,238** were from reports and **11,809** from digests. The saved near-copy check used 8-word n-grams with a 50% threshold relative to the smaller n-gram set. That check does not rule out different descriptions of the same incident.
- **Split:** shuffle with seed **42**, reserve about 5% for external MLM validation: **69,395 train / 3,652 validation**. The pretraining logs record **9,231,654** words in the external training corpus; train + validation totaled **9,717,377** words in the corpus summary.
- **Use:** external training chunks were used **only for DAPT MLM**. External validation chunks were monitored as a second MLM evaluation set, not as the classifier test set.

Sources: [external corpus summary](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/reports/corpus_summary.json), [corpus-processing rules](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/step2_build_corpus.py), and [DAPT run output](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/reports/pretrain_external.json).

## 3. Stage 1: the two actual MLM runs

Both started independently from **`bert-base-uncased`**. The repository code supports **DAPT → TAPT**, but the completed result set contains no evidence that the sequential variant was trained or evaluated.

| Run | Actual training input | Epochs run / selected | Stop condition | Recorded training time |
|---|---|---:|---|---:|
| DAPT (`bert-maib-external`) | 69,395 external chunks | 3 / 3 | Hit the 3-epoch override; marked not converged | 757.7 min |
| TAPT (`bert-maib-task`) | 4,033 labeled-train texts, labels ignored | 17 / 14 | Early stopped, patience 3; cap 50 | 234.7 min |

**Actual recipe:** MLM seed **42**; WordPiece maximum **192**; **15%** of eligible tokens selected; special and padded tokens excluded. Selected tokens are approximately **80%** replaced by `[MASK]`, **10%** by a random token and **10%** unchanged. AdamW LR **5e-5**, weight decay **0.01**, linear warmup **6%**, mixed precision. These runs used **batch 8 × 4 gradient accumulation = 32 effective** on an **NVIDIA GeForce GTX 960**. The generic server default is batch 32 × 1; that is **not** what the saved runs used. The notebook's later T4 usage is unrelated to these results.

**Selection:** both runs used fixed-mask **labeled validation text loss**, with a required improvement of **0.01**. DAPT's patience setting was 2, but the explicit cap stopped it first. TAPT kept epoch 14 even though epoch 17's rounded loss was marginally lower; that change was below the improvement threshold.

| Evaluation text | Original BERT before adaptation | After DAPT | After TAPT |
|---|---:|---:|---:|
| Labeled validation text | 8.21 | 4.56 | 3.16 |
| External validation chunks | 15.34 | 4.56 | 15.10 |

These values are **perplexity**, not classification accuracy. Compare improvements on the same evaluation set; lower perplexity does not guarantee better classification scores.

Sources: [actual TAPT result](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/reports/pretrain_task.json), [actual DAPT result](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/reports/pretrain_external.json), [MLM implementation](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/step3_pretrain_mlm.py), [settings](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/config.py), [execution log](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/background_output.txt).

## 4. Stage 2: nine-class supervised classification

Three starting encoders: **base**, **DAPT** and **TAPT**. The MLM head is not used by the classifiers. Each trainable encoder was paired with both heads:

- **Plain BERT + CE:** take the final-layer `[CLS]` vector (768 features), dropout 0.1, then a linear 768 → 9 layer; use ordinary cross-entropy.
- **BERT + BiLSTM + Attention + WCE:** pass token states through a packed one-layer bidirectional LSTM, 128 units per direction (256 features/token). Additive attention is a 256 → 128 projection, tanh, then a scalar score per token. Mask padded positions and use softmax and a weighted sum. Apply dropout 0.1 and a linear 256 → 9 layer; use weighted cross-entropy with inverse class frequencies from training. The head computes in float32 even when the encoder uses AMP.
- **Training:** seeds **1, 2, 3**, cap **5 epochs**, patience **2** on validation macro-F1. Dynamic padding; maximum **192** tokens; batch **8 × 4** accumulation; eval batch **64**; AdamW encoder LR **2e-5**, head LR **1e-3**, weight decay **0.01**; warmup **10%** then linear decay; mixed precision with gradient scaling and gradient clipping at **1.0**. Select the best validation epoch, then score the same held-out split once.
- **What actually ran:** **18 results**, consisting of **14 runs** from the completed thesis pipeline and **four reused base controls** (both heads, seeds 1 and 2). The 14 newly produced result files record the GTX 960; the reused files say CUDA but do not record a GPU model. Two of the 18 runs stopped at four epochs; all others ran five. Best epoch by seed and recorded duration are in [the CSV](per_seed_results.csv). The BiLSTM-without-attention option is implemented in the code but is not in this run's result grid. **No frozen encoder was part of this old experiment.**

Sources: [architecture](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/models.py), [losses](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/losses.py), [trainer](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/step4_finetune.py), [experiment runner](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/step5_run_all.py), [18 result files](https://github.com/The-Dark-Lord2002/AI-Paper/tree/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/results).

## 5. What the completed runs showed

Held-out scores are mean ± **sample** standard deviation over three seeds, rounded as in the repository.

| Head | Initialization | Macro-F1 | Accuracy | Critical-class recall |
|---|---|---:|---:|---:|
| Plain + CE | Base | 0.901 ± 0.008 | 0.929 ± 0.005 | 0.867 ± 0.011 |
| Plain + CE | DAPT | 0.901 ± 0.003 | 0.929 ± 0.001 | 0.846 ± 0.011 |
| Plain + CE | TAPT | **0.916 ± 0.003** | **0.939 ± 0.001** | 0.867 ± 0.003 |
| BiLSTM + Attention + WCE | Base | 0.910 ± 0.009 | 0.931 ± 0.007 | 0.870 ± 0.012 |
| BiLSTM + Attention + WCE | DAPT | 0.905 ± 0.011 | 0.930 ± 0.005 | 0.868 ± 0.011 |
| BiLSTM + Attention + WCE | TAPT | 0.911 ± 0.004 | 0.933 ± 0.004 | 0.873 ± 0.022 |

Critical-class recall equally weights Fire / Explosion, Capsizing / Listing, and Flooding / Foundering. TAPT versus base improved the plain head by **0.0143 macro-F1**; the paired bootstrap reported **95% CI [+0.0007, +0.0277]** and **p = 0.042** (unadjusted in the saved analysis). For the hybrid, TAPT minus base was **+0.0014** and its interval crossed zero. DAPT did not show a clear gain. The archived significance analysis used **2,000 paired bootstrap resamples** of the test set for the seed-averaged difference and exact McNemar tests per seed. Comparing the two classifier heads against one another changes both architecture and loss, so it is not a clean attention-only ablation.

**Audit check:** recomputed validation and test metrics from saved confusion matrices for all 18 runs; matched test class support and saved prediction column totals; reproduced all six aggregate rows at the precision in the original comparison. This audit did not independently reconstruct ordered labels from raw texts, rerun model training or verify checkpoint bytes. The exact historical model/data revision SHAs, raw PDF inventory and exported weights are not recorded or stored in the artifacts audited. Publication here adds only the audit, figures and derived verification files, not raw reports or checkpoints.

Sources: [original results](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/reports/comparison.md), [significance CSV](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/reports/significance.csv), [metric and significance implementation](https://github.com/The-Dark-Lord2002/AI-Paper/blob/203fc960dbf4d46b5a475ad2d4c5d11c3ce26a55/AI-Paper-main/maib-bert-pretraining-server/step6_compare.py).
