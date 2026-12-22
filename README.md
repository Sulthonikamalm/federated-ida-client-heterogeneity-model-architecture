# Federated Learning with Effects of Client Heterogeneity and Model Architecture for Iron-Deficiency Anemia Screening

Sulthonika Mahfudz Al Mujahidin, Yohanes Setiawan, and Philip Tobianto Daely

2026 3rd BTS-I2C · Paper 1571382057

Suggested GitHub repository name `Federated-Learning-Client-Heterogeneity-Model-Architecture-IDA-Screening` (72 characters).

## Study and evidence

The experiment compares local model architectures and aggregation algorithms under three simulated NHANES training allocations. It includes 108 federated runs, 12 pooled centralized runs, and an exploratory temporal analysis of one frozen checkpoint.

| Evidence | File |
| --- | --- |
| Client allocations | [Client distribution](results_v2/partitions/client_distribution_report.csv) |
| Federated monitoring | [Round 100 summary](results_v2/metrics/training/round100_summary_v2.csv) and [all rounds](results_v2/metrics/training/all_rounds_v2.csv) |
| Centralized reference | [Monitoring summary](results_v2/centralized_baseline/metrics/centralized_monitoring_summary.csv) and [internal test comparison](results_v2/centralized_baseline/metrics/internal_comparison_summary.csv) |
| Timing and paired comparisons | [Wilcoxon results](results_v2/deployment_selection/metrics/wilcoxon_results.csv) and [policy comparison](results_v2/deployment_selection/policy_revision/tables/complete_policy_comparison.csv) |
| Temporal evaluation | [Metrics](results_v2/external_temporal_validation/metrics/external_metrics_summary.csv) and [confidence intervals](results_v2/external_temporal_validation/metrics/external_metric_confidence_intervals.csv) |

## Verify the archived results

```sh
python scripts/check_conference_results.py
```

This check uses only the saved CSV files and Python's standard library. It validates the run structure and recalculates the rounded comparison values. It does not train a model.

## Source and reproduction

Training entry point in the original workspace is `python results_v2/code/execute_notebook_v2.py`. The centralized runner is `python scripts/centralized_baseline.py --stage all`. Install the pinned dependencies using `python -m pip install -r requirements-training.txt`. The notebooks are supplied with cell outputs stripped.

Do full reruns from the original project workspace, which contains the frozen data, preprocessing, original executed notebooks, checkpoints, protected manifests, and historical dependencies the runners verify. This lean repository holds the conference code and reported evidence. Participant records, split membership, individual predictions, model checkpoints, and local documents are kept in the original workspace or in the Git-ignored `_local/` folder. Public NHANES source files are available from [CDC NHANES](https://wwwn.cdc.gov/nchs/nhanes/). A fresh clone can audit the published aggregates using the command above.

The clients are simulated. The internal and temporal cohorts had prior exploratory exposure, and the results are descriptive. This study does not establish clinical readiness.

## Original workspace

The original workspace is at `../skripsi/_local/proyek-induk/`. The final PowerPoint files are in its `conference_presentation_submission/` folder.
