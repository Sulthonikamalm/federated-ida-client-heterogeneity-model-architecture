# Final V2 Training Report

Status eksekusi: COMPLETE. Status teknis: PASS. Status interpretasi ilmiah: WARNING.

Planned=108; completed=108; failed=0; per-round records=10800; final checkpoints=108. Seluruh bobot dilatih ulang dari initialization V2; tidak ada checkpoint V1 yang digunakan.

## Dataset dan partisi

NHANES 2017–2018, cohort A 1751/98 IDA; training1260/70, monitoring140/8, test351/20 hanya metadata. Fitur, encoding, scaler, label, dan split asli dipertahankan; transformasi frozen cocok tepat dengan NPZ.

| scenario         |   alpha |   client |   n |   IDA |   non_IDA |   IDA_proportion |   local_optimizer_steps |   last_batch_size | zero_IDA   | single_class   |
|:-----------------|--------:|---------:|----:|------:|----------:|-----------------:|------------------------:|------------------:|:-----------|:---------------|
| iid              |   nan   |        1 | 420 |    23 |       397 |       0.0547619  |                      28 |                 4 | False      | False          |
| iid              |   nan   |        2 | 420 |    23 |       397 |       0.0547619  |                      28 |                 4 | False      | False          |
| iid              |   nan   |        3 | 420 |    24 |       396 |       0.0571429  |                      28 |                 4 | False      | False          |
| noniid_alpha_0p5 |     0.5 |        1 | 249 |    51 |       198 |       0.204819   |                      16 |                25 | False      | False          |
| noniid_alpha_0p5 |     0.5 |        2 | 856 |    14 |       842 |       0.0163551  |                      54 |                24 | False      | False          |
| noniid_alpha_0p5 |     0.5 |        3 | 155 |     5 |       150 |       0.0322581  |                      10 |                27 | False      | False          |
| noniid_alpha_0p1 |     0.1 |        1 |  68 |    68 |         0 |       1          |                       6 |                 4 | False      | True           |
| noniid_alpha_0p1 |     0.1 |        2 | 996 |     2 |       994 |       0.00200803 |                      64 |                 4 | False      | False          |
| noniid_alpha_0p1 |     0.1 |        3 | 196 |     0 |       196 |       0          |                      14 |                 4 | True       | True           |

## Arsitektur dan algoritma

| model   |   parameter_count | normalization               | residual_connection   |
|:--------|------------------:|:----------------------------|:----------------------|
| LR      |                 9 | none                        | False                 |
| MLP     |               833 | none                        | False                 |
| MLP_LN  |               929 | LayerNorm(32),LayerNorm(16) | False                 |
| ResMLP  |              2945 | none                        | True                  |

Unit tests PASS untuk empat model, output batch1/32/partial, backward, SGD, serialization, finite gradients, seed pairing, dan ketiga algoritma. FedNova actual-step normalization diuji terhadap hitungan manual dan hubungan equal-step dengan FedAvg.

## Monitoring round100

Seluruh 36 konfigurasi ditampilkan di bawah, tanpa pemilihan pemenang. Mean dan sample SD tiga seed dihitung setelah inferensi masing-masing run. Kolom numerik lengkap, termasuk AP, precision, recall, MCC, ROC-AUC, dan n_defined, tersedia pada round100_summary_v2.csv.

### iid

| model   | algorithm   |   monitoring_f1_mean |   monitoring_f1_sd |   monitoring_recall_mean |   monitoring_roc_auc_mean |   monitoring_mcc_mean |   monitoring_log_loss_mean |
|:--------|:------------|---------------------:|-------------------:|-------------------------:|--------------------------:|----------------------:|---------------------------:|
| LR      | FedAvg      |             0.666667 |          0         |                 1        |                  0.991477 |              0.685344 |                  0.18153   |
| MLP     | FedAvg      |             0.787302 |          0.0219943 |                 1        |                  0.992424 |              0.792508 |                  0.101982  |
| MLP_LN  | FedAvg      |             0.807663 |          0.0896656 |                 0.875    |                  0.994003 |              0.799591 |                  0.0651248 |
| ResMLP  | FedAvg      |             0.888889 |          0         |                 1        |                  0.995581 |              0.887625 |                  0.0612342 |
| LR      | FedNova     |             0.666667 |          0         |                 1        |                  0.991477 |              0.685344 |                  0.18153   |
| MLP     | FedNova     |             0.787302 |          0.0219943 |                 1        |                  0.992424 |              0.792508 |                  0.101982  |
| MLP_LN  | FedNova     |             0.839035 |          0.0375941 |                 0.958333 |                  0.992424 |              0.83817  |                  0.0663613 |
| ResMLP  | FedNova     |             0.888889 |          0         |                 1        |                  0.995581 |              0.887625 |                  0.0612342 |
| LR      | FedProx     |             0.666667 |          0         |                 1        |                  0.991477 |              0.685344 |                  0.181596  |
| MLP     | FedProx     |             0.787302 |          0.0219943 |                 1        |                  0.992424 |              0.792508 |                  0.102029  |
| MLP_LN  | FedProx     |             0.796698 |          0.0786483 |                 0.916667 |                  0.99274  |              0.791468 |                  0.0769788 |
| ResMLP  | FedProx     |             0.888889 |          0         |                 1        |                  0.995581 |              0.887625 |                  0.061178  |

### noniid_alpha_0p5

| model   | algorithm   |   monitoring_f1_mean |   monitoring_f1_sd |   monitoring_recall_mean |   monitoring_roc_auc_mean |   monitoring_mcc_mean |   monitoring_log_loss_mean |
|:--------|:------------|---------------------:|-------------------:|-------------------------:|--------------------------:|----------------------:|---------------------------:|
| LR      | FedAvg      |             0.727273 |        1.35974e-16 |                 1        |                  0.991162 |              0.738549 |                  0.13578   |
| MLP     | FedAvg      |             0.785575 |        0.053063    |                 0.916667 |                  0.994003 |              0.779961 |                  0.0685633 |
| MLP_LN  | FedAvg      |             0.830065 |        0.0558432   |                 0.916667 |                  0.991477 |              0.823175 |                  0.0602688 |
| ResMLP  | FedAvg      |             0.776471 |        0.062253    |                 0.791667 |                  0.994003 |              0.764249 |                  0.0644739 |
| LR      | FedNova     |             0.666667 |        0           |                 1        |                  0.99274  |              0.685344 |                  0.165648  |
| MLP     | FedNova     |             0.801337 |        0.040117    |                 1        |                  0.993056 |              0.805517 |                  0.0947115 |
| MLP_LN  | FedNova     |             0.8577   |        0.0270105   |                 1        |                  0.993056 |              0.857913 |                  0.0694817 |
| ResMLP  | FedNova     |             0.847495 |        0.0842943   |                 0.916667 |                  0.994949 |              0.840377 |                  0.065758  |
| LR      | FedProx     |             0.727273 |        1.35974e-16 |                 1        |                  0.991162 |              0.738549 |                  0.13589   |
| MLP     | FedProx     |             0.785575 |        0.053063    |                 0.916667 |                  0.994003 |              0.779961 |                  0.0686936 |
| MLP_LN  | FedProx     |             0.851508 |        0.033679    |                 0.958333 |                  0.992424 |              0.848148 |                  0.0576401 |
| ResMLP  | FedProx     |             0.776471 |        0.062253    |                 0.791667 |                  0.994003 |              0.764249 |                  0.0644693 |

### noniid_alpha_0p1

| model   | algorithm   |   monitoring_f1_mean |   monitoring_f1_sd |   monitoring_recall_mean |   monitoring_roc_auc_mean |   monitoring_mcc_mean |   monitoring_log_loss_mean |
|:--------|:------------|---------------------:|-------------------:|-------------------------:|--------------------------:|----------------------:|---------------------------:|
| LR      | FedAvg      |             0.615385 |          0         |                 0.5      |                  0.983902 |              0.615913 |                  0.0862798 |
| MLP     | FedAvg      |             0.586081 |          0.025378  |                 0.5      |                  0.987689 |              0.575745 |                  0.0722359 |
| MLP_LN  | FedAvg      |             0.638889 |          0.127294  |                 0.583333 |                  0.987374 |              0.632089 |                  0.0817035 |
| ResMLP  | FedAvg      |             0.5      |          0         |                 0.375    |                  0.988321 |              0.511918 |                  0.0775786 |
| LR      | FedNova     |             0.666667 |          0         |                 1        |                  0.99274  |              0.685344 |                  0.155752  |
| MLP     | FedNova     |             0.801337 |          0.040117  |                 1        |                  0.991162 |              0.805517 |                  0.0921621 |
| MLP_LN  | FedNova     |             0.842105 |          0         |                 1        |                  0.99274  |              0.843056 |                  0.0705084 |
| ResMLP  | FedNova     |             0.790123 |          0.171067  |                 1        |                  0.994949 |              0.798837 |                  0.110504  |
| LR      | FedProx     |             0.615385 |          0         |                 0.5      |                  0.983902 |              0.615913 |                  0.0863492 |
| MLP     | FedProx     |             0.549451 |          0.0792429 |                 0.458333 |                  0.988005 |              0.540555 |                  0.0726544 |
| MLP_LN  | FedProx     |             0.638889 |          0.127294  |                 0.583333 |                  0.988636 |              0.632089 |                  0.0792365 |
| ResMLP  | FedProx     |             0.5      |          0         |                 0.375    |                  0.988321 |              0.511918 |                  0.0777076 |

Undefined metric counts: {'monitoring_log_loss': 0, 'monitoring_precision': 134, 'monitoring_recall': 0, 'monitoring_f1': 0, 'monitoring_specificity': 0, 'monitoring_roc_auc': 0, 'monitoring_average_precision': 0, 'monitoring_mcc': 147, 'monitoring_brier': 0}.

## Runtime

Total waktu 108 run yang tercatat=855.007 detik; rerata per run=7.917 detik. Waktu orchestration sesi ini termasuk validasi/resume=859.458 detik. Hardware=; CPU satu thread, clients sequential. Waktu ini adalah computational runtime simulasi, bukan latency komunikasi jaringan. Runtime per konfigurasi ada di runtime_summary_v2.csv.

## Reproducibility dan QA

| check                          | status   | evidence                                                                                                                              |
|:-------------------------------|:---------|:--------------------------------------------------------------------------------------------------------------------------------------|
| QA1 Completeness               | PASS     | 108/108 runs, 10800/10800 records, 108/108 verified checkpoints                                                                       |
| QA2 Methodological consistency | PASS     | Frozen common features/scaler/splits; common protocol; partition hashes; V1 preservation verified                                     |
| QA3 Federated correctness      | PASS     | Unit tests: weighted FedAvg, detached full-parameter FedProx, actual-step FedNova and toy equal/unequal-step arithmetic               |
| QA4 Monitoring validity        | PASS     | Global 140/8 each round; unweighted BCE; no-grad; threshold0.50; confusion support validated                                          |
| QA5 Checkpoint integrity       | PASS     | Every completed checkpoint reloaded, metadata/file/state hashes and exact stored monitoring scores verified                           |
| QA6 Publication data readiness | PASS     | Method tables I-III, round100 data IV-VI and 3600-point convergence export; no final publication figure created                       |
| Scientific interpretation      | WARNING  | Historical test exposure; 8 monitoring positives; one fixed realization per distribution; model capacity differs; CPU simulation only |

Seed42/123/456; partition seed42; checkpoint file/state hashes, configuration, dan prediksi monitoring diverifikasi. Notebook source hash mengecualikan execution outputs untuk rerun yang idempoten. Manifest SHA-256 eksternal menghindari circular self-hash.

## Observasi dan batas interpretasi

Pada iid, rerata IDA F1 round100 antar konfigurasi berada pada 0.6667–0.8889. Pada noniid_alpha_0p1, rerata IDA F1 round100 antar konfigurasi berada pada 0.5000–0.8421. Pada noniid_alpha_0p5, rerata IDA F1 round100 antar konfigurasi berada pada 0.6667–0.8577. Rentang ini deskriptif monitoring, bukan estimasi generalisasi. Delapan kasus monitoring membuat recall diskret pada kelipatan1/8. Partisi hanya satu realisasi per alpha sehingga variasi seed tidak mengukur ketidakpastian partisi. ResMLP mempunyai kapasitas lebih besar; efek residual tidak terisolasi. Alpha0.1 tidak harus menurunkan semua metrik. FL merupakan simulasi, tanpa jaminan privasi formal atau implementasi klinis. Fixed test pernah dibuka di V1 sebelum rancangan V2; hasil V2 tidak diklaim sebagai konfirmasi independen. Tidak ada inferensi test, threshold optimization, LLM, atau figure publikasi dalam tahap ini.

## Next stage

READY untuk audit dan input 04_Evaluation_V2.ipynb serta P01_Conference_Visualizations.ipynb. Notebook lanjutan belum dibuat/dijalankan. Kontrak input dan inventaris path aktual ada di DATA_HANDOFF_V2.md serta output_inventory_v2.json.

## Post-execution IID numerical sensitivity audit

WARNING: replay independen MLP_LN IID seed456 menunjukkan perbedaan float32 pada lintasan FedAvg/FedNova meskipun actual steps sama. Agregasi pada input identik tetap allclose, dan200 hash state dua lintasan100 round direproduksi tepat. Jangan mengatribusikan perbedaan IID ini pada manfaat step normalization. Lihat IID_NUMERICAL_SENSITIVITY_AUDIT.md dan CSV/JSON diagnosis. Tidak ada perubahan primary results atau protokol.

## Verified hardware receipt

Nama CPU dari Win32_Processor: AMD Ryzen 7 5800HS with Radeon Graphics. 8 physical cores dan 16 logical processors tersedia; training memakai satu thread. Nama CPU ditambahkan sesudah eksekusi karena platform.processor/PROCESSOR_IDENTIFIER kosong. Receipt: hardware_inventory_v2.json. Tidak ada perubahan konfigurasi numerik.
