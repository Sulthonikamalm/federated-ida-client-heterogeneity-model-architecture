# Final Evaluation V2 Report

Status:COMPLETE. Technical QA:PASS untuk seluruh analisis monitoring. Scientific status:WARNING. Test status:EXECUTED_DESCRIPTIVE_POSTHOC.

## Input verification

108 checkpoint hashes,metadata,finite parameters,model reload dan monitoring scores diverifikasi;10800 round records,108 round100 rows,36 konfigurasi,3600 convergence records lengkap. Seluruh primary training artifacts dan Notebook01–03 tetap tidak berubah.

## iid monitoring round100

| algorithm   | model   | f1              | recall          | roc_auc         | mcc             | precision       | average_precision   | log_loss        |
|:------------|:--------|:----------------|:----------------|:----------------|:----------------|:----------------|:--------------------|:----------------|
| FedAvg      | LR      | 0.6667 ± 0.0000 | 1.0000 ± 0.0000 | 0.9915 ± 0.0009 | 0.6853 ± 0.0000 | 0.5000 ± 0.0000 | 0.8616 ± 0.0083     | 0.1815 ± 0.0009 |
| FedAvg      | MLP     | 0.7873 ± 0.0220 | 1.0000 ± 0.0000 | 0.9924 ± 0.0019 | 0.7925 ± 0.0200 | 0.6496 ± 0.0296 | 0.8827 ± 0.0350     | 0.1020 ± 0.0019 |
| FedAvg      | MLP_LN  | 0.8077 ± 0.0897 | 0.8750 ± 0.1250 | 0.9940 ± 0.0036 | 0.7996 ± 0.0972 | 0.7563 ± 0.1072 | 0.9052 ± 0.0571     | 0.0651 ± 0.0313 |
| FedAvg      | ResMLP  | 0.8889 ± 0.0000 | 1.0000 ± 0.0000 | 0.9956 ± 0.0005 | 0.8876 ± 0.0000 | 0.8000 ± 0.0000 | 0.9302 ± 0.0014     | 0.0612 ± 0.0069 |
| FedProx     | LR      | 0.6667 ± 0.0000 | 1.0000 ± 0.0000 | 0.9915 ± 0.0009 | 0.6853 ± 0.0000 | 0.5000 ± 0.0000 | 0.8616 ± 0.0083     | 0.1816 ± 0.0009 |
| FedProx     | MLP     | 0.7873 ± 0.0220 | 1.0000 ± 0.0000 | 0.9924 ± 0.0019 | 0.7925 ± 0.0200 | 0.6496 ± 0.0296 | 0.8827 ± 0.0350     | 0.1020 ± 0.0020 |
| FedProx     | MLP_LN  | 0.7967 ± 0.0786 | 0.9167 ± 0.1443 | 0.9927 ± 0.0014 | 0.7915 ± 0.0894 | 0.7071 ± 0.0350 | 0.8926 ± 0.0259     | 0.0770 ± 0.0049 |
| FedProx     | ResMLP  | 0.8889 ± 0.0000 | 1.0000 ± 0.0000 | 0.9956 ± 0.0005 | 0.8876 ± 0.0000 | 0.8000 ± 0.0000 | 0.9302 ± 0.0014     | 0.0612 ± 0.0066 |
| FedNova     | LR      | 0.6667 ± 0.0000 | 1.0000 ± 0.0000 | 0.9915 ± 0.0009 | 0.6853 ± 0.0000 | 0.5000 ± 0.0000 | 0.8616 ± 0.0083     | 0.1815 ± 0.0009 |
| FedNova     | MLP     | 0.7873 ± 0.0220 | 1.0000 ± 0.0000 | 0.9924 ± 0.0019 | 0.7925 ± 0.0200 | 0.6496 ± 0.0296 | 0.8827 ± 0.0350     | 0.1020 ± 0.0019 |
| FedNova     | MLP_LN  | 0.8390 ± 0.0376 | 0.9583 ± 0.0722 | 0.9924 ± 0.0057 | 0.8382 ± 0.0320 | 0.7563 ± 0.1072 | 0.8666 ± 0.1114     | 0.0664 ± 0.0340 |
| FedNova     | ResMLP  | 0.8889 ± 0.0000 | 1.0000 ± 0.0000 | 0.9956 ± 0.0005 | 0.8876 ± 0.0000 | 0.8000 ± 0.0000 | 0.9302 ± 0.0014     | 0.0612 ± 0.0069 |

## noniid_alpha_0p5 monitoring round100

| algorithm   | model   | f1              | recall          | roc_auc         | mcc             | precision       | average_precision   | log_loss        |
|:------------|:--------|:----------------|:----------------|:----------------|:----------------|:----------------|:--------------------|:----------------|
| FedAvg      | LR      | 0.7273 ± 0.0000 | 1.0000 ± 0.0000 | 0.9912 ± 0.0005 | 0.7385 ± 0.0000 | 0.5714 ± 0.0000 | 0.8603 ± 0.0077     | 0.1358 ± 0.0001 |
| FedAvg      | MLP     | 0.7856 ± 0.0531 | 0.9167 ± 0.0722 | 0.9940 ± 0.0014 | 0.7800 ± 0.0581 | 0.6879 ± 0.0467 | 0.9216 ± 0.0160     | 0.0686 ± 0.0076 |
| FedAvg      | MLP_LN  | 0.8301 ± 0.0558 | 0.9167 ± 0.0722 | 0.9915 ± 0.0009 | 0.8232 ± 0.0603 | 0.7593 ± 0.0525 | 0.8047 ± 0.0508     | 0.0603 ± 0.0077 |
| FedAvg      | ResMLP  | 0.7765 ± 0.0623 | 0.7917 ± 0.0722 | 0.9940 ± 0.0014 | 0.7642 ± 0.0668 | 0.7672 ± 0.0957 | 0.9100 ± 0.0091     | 0.0645 ± 0.0036 |
| FedProx     | LR      | 0.7273 ± 0.0000 | 1.0000 ± 0.0000 | 0.9912 ± 0.0005 | 0.7385 ± 0.0000 | 0.5714 ± 0.0000 | 0.8603 ± 0.0077     | 0.1359 ± 0.0001 |
| FedProx     | MLP     | 0.7856 ± 0.0531 | 0.9167 ± 0.0722 | 0.9940 ± 0.0014 | 0.7800 ± 0.0581 | 0.6879 ± 0.0467 | 0.9216 ± 0.0160     | 0.0687 ± 0.0075 |
| FedProx     | MLP_LN  | 0.8515 ± 0.0337 | 0.9583 ± 0.0722 | 0.9924 ± 0.0028 | 0.8481 ± 0.0372 | 0.7684 ± 0.0373 | 0.8402 ± 0.0957     | 0.0576 ± 0.0117 |
| FedProx     | ResMLP  | 0.7765 ± 0.0623 | 0.7917 ± 0.0722 | 0.9940 ± 0.0014 | 0.7642 ± 0.0668 | 0.7672 ± 0.0957 | 0.9100 ± 0.0091     | 0.0645 ± 0.0039 |
| FedNova     | LR      | 0.6667 ± 0.0000 | 1.0000 ± 0.0000 | 0.9927 ± 0.0005 | 0.6853 ± 0.0000 | 0.5000 ± 0.0000 | 0.8891 ± 0.0052     | 0.1656 ± 0.0003 |
| FedNova     | MLP     | 0.8013 ± 0.0401 | 1.0000 ± 0.0000 | 0.9931 ± 0.0014 | 0.8055 ± 0.0368 | 0.6698 ± 0.0560 | 0.9046 ± 0.0250     | 0.0947 ± 0.0082 |
| FedNova     | MLP_LN  | 0.8577 ± 0.0270 | 1.0000 ± 0.0000 | 0.9931 ± 0.0020 | 0.8579 ± 0.0257 | 0.7515 ± 0.0420 | 0.8715 ± 0.0594     | 0.0695 ± 0.0099 |
| FedNova     | ResMLP  | 0.8475 ± 0.0843 | 0.9167 ± 0.0722 | 0.9949 ± 0.0014 | 0.8404 ± 0.0886 | 0.7889 ± 0.0949 | 0.9239 ± 0.0116     | 0.0658 ± 0.0091 |

## noniid_alpha_0p1 monitoring round100

| algorithm   | model   | f1              | recall          | roc_auc         | mcc             | precision       | average_precision   | log_loss        |
|:------------|:--------|:----------------|:----------------|:----------------|:----------------|:----------------|:--------------------|:----------------|
| FedAvg      | LR      | 0.6154 ± 0.0000 | 0.5000 ± 0.0000 | 0.9839 ± 0.0000 | 0.6159 ± 0.0000 | 0.8000 ± 0.0000 | 0.7823 ± 0.0000     | 0.0863 ± 0.0003 |
| FedAvg      | MLP     | 0.5861 ± 0.0254 | 0.5000 ± 0.0000 | 0.9877 ± 0.0033 | 0.5757 ± 0.0348 | 0.7111 ± 0.0770 | 0.8206 ± 0.0390     | 0.0722 ± 0.0066 |
| FedAvg      | MLP_LN  | 0.6389 ± 0.1273 | 0.5833 ± 0.1909 | 0.9874 ± 0.0014 | 0.6321 ± 0.1125 | 0.7381 ± 0.0206 | 0.8063 ± 0.0161     | 0.0817 ± 0.0203 |
| FedAvg      | ResMLP  | 0.5000 ± 0.0000 | 0.3750 ± 0.0000 | 0.9883 ± 0.0005 | 0.5119 ± 0.0000 | 0.7500 ± 0.0000 | 0.8247 ± 0.0137     | 0.0776 ± 0.0081 |
| FedProx     | LR      | 0.6154 ± 0.0000 | 0.5000 ± 0.0000 | 0.9839 ± 0.0000 | 0.6159 ± 0.0000 | 0.8000 ± 0.0000 | 0.7823 ± 0.0000     | 0.0863 ± 0.0003 |
| FedProx     | MLP     | 0.5495 ± 0.0792 | 0.4583 ± 0.0722 | 0.9880 ± 0.0030 | 0.5406 ± 0.0839 | 0.6889 ± 0.1018 | 0.8232 ± 0.0362     | 0.0727 ± 0.0072 |
| FedProx     | MLP_LN  | 0.6389 ± 0.1273 | 0.5833 ± 0.1909 | 0.9886 ± 0.0016 | 0.6321 ± 0.1125 | 0.7381 ± 0.0206 | 0.8187 ± 0.0250     | 0.0792 ± 0.0215 |
| FedProx     | ResMLP  | 0.5000 ± 0.0000 | 0.3750 ± 0.0000 | 0.9883 ± 0.0005 | 0.5119 ± 0.0000 | 0.7500 ± 0.0000 | 0.8247 ± 0.0137     | 0.0777 ± 0.0083 |
| FedNova     | LR      | 0.6667 ± 0.0000 | 1.0000 ± 0.0000 | 0.9927 ± 0.0005 | 0.6853 ± 0.0000 | 0.5000 ± 0.0000 | 0.8852 ± 0.0086     | 0.1558 ± 0.0035 |
| FedNova     | MLP     | 0.8013 ± 0.0401 | 1.0000 ± 0.0000 | 0.9912 ± 0.0005 | 0.8055 ± 0.0368 | 0.6698 ± 0.0560 | 0.8595 ± 0.0126     | 0.0922 ± 0.0016 |
| FedNova     | MLP_LN  | 0.8421 ± 0.0000 | 1.0000 ± 0.0000 | 0.9927 ± 0.0024 | 0.8431 ± 0.0000 | 0.7273 ± 0.0000 | 0.8836 ± 0.0407     | 0.0705 ± 0.0094 |
| FedNova     | ResMLP  | 0.7901 ± 0.1711 | 1.0000 ± 0.0000 | 0.9949 ± 0.0014 | 0.7988 ± 0.1538 | 0.6737 ± 0.2188 | 0.9188 ± 0.0205     | 0.1105 ± 0.0940 |

## Monitoring selection

ResMLP/FedProx/iid. Mean F1=0.888889;recall=1.000000;unweighted log-loss=0.061178. Tie-break trace lengkap tersimpan sebelum akses test pada selection/model_selection_v2.json.

## Historically exposed internal test,descriptive post-hoc

|   seed |   tp |   fp |   fn |   tn |   precision |   recall |       f1 |   specificity |   roc_auc |   average_precision |      mcc |   log_loss |     brier |
|-------:|-----:|-----:|-----:|-----:|------------:|---------:|---------:|--------------:|----------:|--------------------:|---------:|-----------:|----------:|
|     42 |   20 |   13 |    0 |  318 |    0.606061 |     1    | 0.754717 |      0.960725 |  0.991843 |            0.877758 | 0.763058 |   0.144933 | 0.0351278 |
|    123 |   19 |   13 |    1 |  318 |    0.59375  |     0.95 | 0.730769 |      0.960725 |  0.991239 |            0.868293 | 0.733409 |   0.130548 | 0.0321561 |
|    456 |   20 |   14 |    0 |  317 |    0.588235 |     1    | 0.740741 |      0.957704 |  0.991541 |            0.8571   | 0.75057  |   0.136342 | 0.0334716 |

| scenario   | algorithm   | model   |   n_seeds |   precision_mean |   precision_sd |   precision_n_defined |   recall_mean |   recall_sd |   recall_n_defined |   f1_mean |     f1_sd |   f1_n_defined |   specificity_mean |   specificity_sd |   specificity_n_defined |   roc_auc_mean |   roc_auc_sd |   roc_auc_n_defined |   average_precision_mean |   average_precision_sd |   average_precision_n_defined |   mcc_mean |   mcc_sd |   mcc_n_defined |   log_loss_mean |   log_loss_sd |   log_loss_n_defined |   brier_mean |   brier_sd |   brier_n_defined |
|:-----------|:------------|:--------|----------:|-----------------:|---------------:|----------------------:|--------------:|------------:|-------------------:|----------:|----------:|---------------:|-------------------:|-----------------:|------------------------:|---------------:|-------------:|--------------------:|-------------------------:|-----------------------:|------------------------------:|-----------:|---------:|----------------:|----------------:|--------------:|---------------------:|-------------:|-----------:|------------------:|
| iid        | FedProx     | ResMLP  |         3 |         0.596015 |     0.00912601 |                     3 |      0.983333 |   0.0288675 |                  3 |  0.742076 | 0.0120296 |              3 |           0.959718 |       0.00174426 |                       3 |       0.991541 |  0.000302115 |                   3 |                 0.867717 |              0.0103412 |                             3 |   0.749012 | 0.014886 |               3 |        0.137274 |    0.00723773 |                    3 |    0.0335852 |  0.0014891 |                 3 |

## Scientific discussion

# Scientific Interpretation

# Comparative Analysis

Seluruh perubahan berikut dihitung pada tingkat seed sebelum diringkas. Unit perbandingan adalah training seed yang dipasangkan pada dataset tetap; tidak ada uji signifikansi.

## iid

FedAvg; LR:F1=0.6667±0.0000, recall=1.0000,loss=0.1815; MLP:F1=0.7873±0.0220, recall=1.0000,loss=0.1020; MLP_LN:F1=0.8077±0.0897, recall=0.8750,loss=0.0651; ResMLP:F1=0.8889±0.0000, recall=1.0000,loss=0.0612.

FedProx; LR:F1=0.6667±0.0000, recall=1.0000,loss=0.1816; MLP:F1=0.7873±0.0220, recall=1.0000,loss=0.1020; MLP_LN:F1=0.7967±0.0786, recall=0.9167,loss=0.0770; ResMLP:F1=0.8889±0.0000, recall=1.0000,loss=0.0612.

FedNova; LR:F1=0.6667±0.0000, recall=1.0000,loss=0.1815; MLP:F1=0.7873±0.0220, recall=1.0000,loss=0.1020; MLP_LN:F1=0.8390±0.0376, recall=0.9583,loss=0.0664; ResMLP:F1=0.8889±0.0000, recall=1.0000,loss=0.0612.

## noniid_alpha_0p5

FedAvg; LR:F1=0.7273±0.0000, recall=1.0000,loss=0.1358; MLP:F1=0.7856±0.0531, recall=0.9167,loss=0.0686; MLP_LN:F1=0.8301±0.0558, recall=0.9167,loss=0.0603; ResMLP:F1=0.7765±0.0623, recall=0.7917,loss=0.0645.

FedProx; LR:F1=0.7273±0.0000, recall=1.0000,loss=0.1359; MLP:F1=0.7856±0.0531, recall=0.9167,loss=0.0687; MLP_LN:F1=0.8515±0.0337, recall=0.9583,loss=0.0576; ResMLP:F1=0.7765±0.0623, recall=0.7917,loss=0.0645.

FedNova; LR:F1=0.6667±0.0000, recall=1.0000,loss=0.1656; MLP:F1=0.8013±0.0401, recall=1.0000,loss=0.0947; MLP_LN:F1=0.8577±0.0270, recall=1.0000,loss=0.0695; ResMLP:F1=0.8475±0.0843, recall=0.9167,loss=0.0658.

## noniid_alpha_0p1

FedAvg; LR:F1=0.6154±0.0000, recall=0.5000,loss=0.0863; MLP:F1=0.5861±0.0254, recall=0.5000,loss=0.0722; MLP_LN:F1=0.6389±0.1273, recall=0.5833,loss=0.0817; ResMLP:F1=0.5000±0.0000, recall=0.3750,loss=0.0776.

FedProx; LR:F1=0.6154±0.0000, recall=0.5000,loss=0.0863; MLP:F1=0.5495±0.0792, recall=0.4583,loss=0.0727; MLP_LN:F1=0.6389±0.1273, recall=0.5833,loss=0.0792; ResMLP:F1=0.5000±0.0000, recall=0.3750,loss=0.0777.

FedNova; LR:F1=0.6667±0.0000, recall=1.0000,loss=0.1558; MLP:F1=0.8013±0.0401, recall=1.0000,loss=0.0922; MLP_LN:F1=0.8421±0.0000, recall=1.0000,loss=0.0705; ResMLP:F1=0.7901±0.1711, recall=1.0000,loss=0.1105.

## Algorithm contrasts

FedProx minus FedAvg: 1 positive, 2 negative, 9 approximately equal descriptive F1 differences across matched strata.

FedNova minus FedAvg: 8 positive, 1 negative, 3 approximately equal descriptive F1 differences across matched strata.

FedNova minus FedProx: 8 positive, 1 negative, 3 approximately equal descriptive F1 differences across matched strata.

## Architecture contrasts

MLP minus LR: 7 positive, 2 negative, 0 approximately equal descriptive F1 differences across matched strata.

MLP_LN minus MLP: 9 positive, 0 negative, 0 approximately equal descriptive F1 differences across matched strata.

ResMLP minus MLP: 4 positive, 5 negative, 0 approximately equal descriptive F1 differences across matched strata.

## Scenario contrasts

noniid_alpha_0p5 minus iid: 6 positive, 5 negative, 1 approximately equal descriptive F1 differences across matched strata.

noniid_alpha_0p1 minus iid: 2 positive, 9 negative, 1 approximately equal descriptive F1 differences across matched strata.

noniid_alpha_0p1 minus noniid_alpha_0p5: 0 positive, 10 negative, 2 approximately equal descriptive F1 differences across matched strata.

## Interpretation

Tidak ada algoritma atau arsitektur yang ditetapkan unggul universal. FedProx memakai objective lokal berbeda dengan biaya komputasi tambahan; manfaat teramati harus dibaca per model/scenario. FedNova menormalkan actual optimizer steps, yang berbeda pada kedua Non-IID. Pada MLP_LN IID, perbedaan FedAvg/FedNova dapat berasal dari amplifikasi pembulatan float32, sesuai audit training, bukan manfaat normalisasi equal-step. ResMLP dan MLP_LN memiliki parameter tambahan, sehingga perbandingan bukan ablasi komponen terisolasi. Loss dan F1 tidak mengukur aspek yang identik. Seluruh interpretasi memakai monitoring, bukan test.

## Monitoring-selected configuration

ResMLP/FedProx/iid; mean IDA F1=0.8889,recall=1.0000,log-loss=0.0612. Aturan utama berasal dari V1;perluasan urutan V2 bersifat editorial pasca-hoc. Tidak ada pemilihan best individual seed.

Pada test deskriptif, F1=0.7421±0.0120,recall=0.9833±0.0289, precision=0.5960±0.0091,ROC-AUC=0.9915±0.0003. Perbedaan monitoring/test dapat berkaitan dengan variasi sampel,sedikit kasus positif,seleksi banyak konfigurasi,dan keputusan threshold. Perubahan itu sendiri tidak membuktikan penyebab overfitting tertentu. Confusion counts setiap seed disajikan terpisah.

## Batas interpretasi

V2 dikembangkan setelah test V1 diketahui. Evaluasi memakai historically exposed fixed internal test set dan bersifat deskriptif pasca-hoc. Monitoring8 positif,test20 positif;siklus NHANES sama;seleksi dari36 konfigurasi dapat menghasilkan optimism pada monitoring. Seed bukan sampel pasien independen;round bukan ulangan independen;tidak dibuat p-value atau CI populasi dari SD3 seed. Satu realized partition per alpha tidak mengukur ketidakpastian partisi. Label skew,quantity skew,dan local steps berubah bersama. ResMLP/MLP-LN menambah kapasitas sehingga bukan ablasi komponen terisolasi. Sensitivitas float32 MLP_LN IID tidak ditafsirkan sebagai manfaat normalisasi equal-step. Simulasi CPU bukan deployment klinis dan tidak memberi jaminan privasi formal. Tidak ada threshold optimization atau calibration fitting.

## Quality assurance

| check                                | status   | evidence                                                                                                                       |
|:-------------------------------------|:---------|:-------------------------------------------------------------------------------------------------------------------------------|
| QA1 Experiment completeness          | PASS     | 108 runs,36 configurations,three seeds,100 rounds;full grid verified                                                           |
| QA2 Metric integrity                 | PASS     | 10800 confusion metrics,108 checkpoint inferences,36 seed summaries,undefined n_defined preserved                              |
| QA3 Scenario integrity               | PASS     | Frozen memberships,hashes,client counts,step counts verified;no generator called                                               |
| QA4 Scientific comparison            | PASS     | Seed-paired deltas;no significance claims;capacity/quantity/label/step effects discussed                                       |
| QA5 Monitoring selection             | PASS     | V1 primary rule;editorial V2 order fixed before selection/test;all3 seeds retained                                             |
| QA6 Internal test integrity          | PASS     | EXECUTED_DESCRIPTIVE_POSTHOC;selected configuration only;threshold0.50;no retraining                                           |
| QA7 Publication tables               | PASS     | CSV numeric values plus formatted/LaTeX tables;all36 monitoring configurations                                                 |
| QA8 Visualization readiness          | PASS     | 3600 convergence rows,36 curves,100 rounds,n_seeds3                                                                            |
| QA9 Artifact preservation            | PASS     | 2145 protected file hashes unchanged;sealed metadata verified                                                                  |
| Historical/scientific interpretation | WARNING  | Historically exposed test;post-hoc V2;8/20 monitoring/test positives;one partition;capacity differences;IID MLP_LN sensitivity |

## Outputs and readiness

CSV/LaTeX TablesI–VII exported;TableVIII exported only for executed test. All36 monitoring configurations remain available in numeric form with sample SD/ddof1,n_defined,and all per-seed values. Runtime comes from original CPU simulation. Detailed paired scenario/algorithm/architecture comparisons are under metrics/. READY for audit and P01_Conference_Visualizations.ipynb data input;paper drafting may proceed after review with all warnings retained. P01 and paper not created at this stage. Complete output paths and SHA-256 are in manifests/evaluation_artifact_manifest.json.
