# Federated Learning with Effects of Client Heterogeneity and Model Architecture for Iron-Deficiency Anemia Screening

**Sulthonika Mahfudz Al Mujahidin · Yohanes Setiawan · Philip Tobianto Daely**

Telkom University, Surabaya Campus

Presented at [2026 3rd BTS-I2C](https://bts.unmuhjember.ac.id/) · EDAS paper 1571382057

[Research question](#research-question) · [Study design](#study-design) · [Results](#results) · [Verify the results](#verify-the-results) · [Cite this work](#cite-this-work)

This repository contains the code and aggregate results from a controlled study of iron-deficiency anemia (IDA) screening on NHANES. We compared **three federated aggregation rules and four local model architectures** across three client data allocations, with pooled centralized training as a reference.

**Main finding.** ResMLP had the highest monitoring F1 in the balanced allocation. MLP with layer normalization and FedNova led in both uneven allocations. On the internal test, the selected federated model found more IDA cases, while centralized ResMLP achieved higher precision and F1.

## Research question

Routine blood counts may help flag people who need further assessment for IDA. In a federated setup, clients train locally and send model updates to a server. If IDA cases are concentrated at one client, the clients learn from different mixes of cases. Different record counts can also give clients different numbers of local training steps.

We asked **how the aggregation rule and local architecture affect screening under these conditions**. All three allocations came from the same training records, which gave us a common basis for comparison. The three clients were simulated from NHANES. Differences between actual hospitals, such as laboratory procedures or patient populations, require a multisite study.

## Study design

![Diagram showing the server distributing a model to three simulated clients and combining their updates after local training](docs/federated-round.svg)

The blue arrows show model distribution. The green arrows show updates returned to the server. Each client trains on its own assigned records for two local epochs.

| Component | Protocol |
| --- | --- |
| Development cohort | NHANES 2017–2018, 1,751 adults aged 20–44, including 98 participants meeting the study’s IDA criteria |
| Fixed splits | Training **1,260** (70 IDA), monitoring **140** (8 IDA), internal test **351** (20 IDA) |
| Outcome and predictors | The IDA label uses hemoglobin and ferritin with an inflammation adjustment based on hs-CRP. The model uses age, sex, and six routine blood count measures. |
| Federated training | **108 runs** from 3 rules × 4 architectures × 3 allocations × 3 seeds. Each run uses 100 rounds with full client participation. |
| Centralized reference | **12 runs** from the same 4 architectures × 3 seeds, training on the pooled records through epoch 200. |
| Selection and evaluation | Select the federated configuration on monitoring at round 100. Compare the two ResMLP approaches on the fixed internal test. Evaluate one frozen federated checkpoint on two other NHANES cycles. |
| Decision threshold | **0.50**, fixed for the reported comparisons |

<details>
<summary>Compare the three client allocations</summary>

<br>

Each cell shows **IDA cases / total training records**. The final column lists the number of local optimizer steps per round for clients 1, 2, and 3.

| Training allocation | Client 1 | Client 2 | Client 3 | Local steps |
| --- | ---: | ---: | ---: | --- |
| IID | 23 / 420 | 23 / 420 | 24 / 420 | 28, 28, 28 |
| Non-IID, α = 0.5 | 51 / 249 | 14 / 856 | 5 / 155 | 16, 54, 10 |
| Non-IID, α = 0.1 | 68 / 68 | 2 / 996 | 0 / 196 | 6, 64, 14 |

All three allocations use the same 1,260 training records and 70 IDA cases. The most uneven split places almost all IDA cases in the client that takes the fewest steps. The recorded allocations are in the [client distribution table](results_v2/partitions/client_distribution_report.csv).

</details>

<details>
<summary>See what each algorithm and model changes</summary>

<br>

| Aggregation rule | Role in the comparison |
| --- | --- |
| **FedAvg** | Weights each trained local model by the client's number of training records. |
| **FedProx** | Adds a penalty during local training to limit drift from the shared model, then uses the same sample-weighted server average. |
| **FedNova** | Normalizes updates by local step count to account for unequal workloads. |

The local models are **logistic regression (LR)**, a basic **multilayer perceptron (MLP)**, **MLP with layer normalization (MLP-LN)**, and a **residual MLP (ResMLP)**. They accept the same eight inputs and differ in architecture and parameter count. The labels and model inputs are kept separate, and the scaler uses training data only.

[Architecture specifications](results_v2/reports/local_model_architectures.csv) · [Training protocol](results_v2/configs/training_protocol_v2.json)

</details>

## Results

### Monitoring across client allocations

| Allocation | Highest mean IDA F1 | Architecture and aggregation |
| --- | ---: | --- |
| IID | **0.8889 ± 0.0000** | ResMLP with FedAvg, FedProx, or FedNova |
| Non-IID, α = 0.5 | **0.8577 ± 0.0270** | MLP-LN with FedNova |
| Non-IID, α = 0.1 | **0.8421 ± 0.0000** | MLP-LN with FedNova |

Values are mean ± sample standard deviation across three training seeds at round 100. All runs used the same monitoring participants.

In the α = 0.1 split, **FedNova found all eight monitoring cases across all four architectures**, while FedAvg and FedProx each found **three of eight** with ResMLP. FedNova’s treatment of unequal step counts may help explain this pattern. Client size and case mix changed together, so the experiment cannot isolate their effects. [Full monitoring table](results_v2/metrics/training/round100_summary_v2.csv)

### Selected federated model versus centralized ResMLP

Among the balanced ResMLP configurations, all three rules tied on mean monitoring F1 and recall. FedProx had the lowest unweighted monitoring log-loss, which broke the tie. The small loss difference served as a selection rule.

| Internal test on the same 351 records | Mean precision | Mean recall | F1, mean ± SD |
| --- | ---: | ---: | ---: |
| Federated ResMLP / FedProx / IID | 0.5960 | **0.9833** | 0.7421 ± 0.0120 |
| Centralized ResMLP | **0.6396** | 0.9167 | **0.7534 ± 0.0206** |

The selected federated model found more cases and raised more false alarms. The test cohort had been examined in earlier exploratory work. This comparison describes the observed trade-off on that cohort. [Internal results by seed](results_v2/centralized_baseline/metrics/internal_comparison_per_seed.csv)

### Exploratory results across NHANES cycles

The temporal evaluation held **ResMLP / FedProx / IID, seed 42, round 100**, its scaler, and the 0.50 cutoff fixed. The two cohorts comprised nonpregnant women aged 20–44.

| NHANES cycle | Participants / IDA | F1 (95% bootstrap interval) | ROC-AUC | Missed cases | False positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2015–2016 | 1,060 / 130 | 0.7619 (0.7148–0.8084) | 0.9790 | 18 | 52 |
| August 2021–August 2023 | 974 / 92 | 0.6850 (0.6343–0.7342) | 0.9721 | 5 | 75 |

The later cohort had fewer missed cases and more false positives. In both cohorts, the mean predicted probability exceeded the observed IDA proportion. For example, in the later cohort the model averaged **16.62%** while **9.45%** of participants met the IDA label. The intervals describe participant-level uncertainty for one checkpoint. [Temporal metrics](results_v2/external_temporal_validation/metrics/external_metrics_summary.csv) · [Intervals](results_v2/external_temporal_validation/metrics/external_metric_confidence_intervals.csv) · [Calibration summary](results_v2/external_temporal_validation/metrics/calibration_overall.csv)

<details>
<summary>Timing, statistical comparisons, and limits</summary>

<br>

- **Timing.** Logistic regression with FedAvg at α = 0.5 trained in about 5.01 seconds. The selected ResMLP took about 12.45 seconds and had higher monitoring F1. All 36 configurations met the exploratory 1 ms model-only inference limit on one CPU.
- **Paired tests.** Testable F1 and training-time contrasts yielded a Holm-adjusted p-value of 0.75 with three paired seeds. Under IID with FedAvg, the MLP versus ResMLP latency contrast had an adjusted p-value of 0.0234 across eight paired sessions. The result concerns model latency on the measured host. [Wilcoxon results](results_v2/deployment_selection/metrics/wilcoxon_results.csv)
- **Study limits.** Each scenario uses one realized allocation and all three seeds share the same eight IDA cases in the monitoring group. The internal and temporal cohorts had prior exploratory exposure. The models remain research prototypes and require independent evaluation and further calibration checks before clinical use.

</details>

## Verify the results

Clone the repository and run this check with Python. It reads the saved CSV files using the standard library.

```bash
git clone https://github.com/Sulthonikamalm/federated-ida-client-heterogeneity-model-architecture.git
cd federated-ida-client-heterogeneity-model-architecture
python scripts/check_conference_results.py
```

The script checks the 108 federated runs, 12 centralized runs, selected internal metrics, and error counts for both temporal cohorts.

| Research step | Source |
| --- | --- |
| Explore and prepare data | [EDA](notebooks/01_EDA_Anemia.ipynb) · [Preprocessing](notebooks/02_Data_Preprocessing.ipynb) |
| Train and evaluate FL | [Training notebook](notebooks/03_Federated_Training_V2.ipynb) · [Evaluation notebook](notebooks/04_Evaluation_V2.ipynb) |
| Fit centralized reference | [Baseline runner](scripts/centralized_baseline.py) · [Centralized monitoring summary](results_v2/centralized_baseline/metrics/centralized_monitoring_summary.csv) |
| Analyze timing and select a model | [Statistical analysis](notebooks/04.e_Statistical_And_Deployment_Model_Selection_V2.ipynb) · [Selection policy](notebooks/04.e.1_Deployment_Selection_Policy_Revision_V2.ipynb) |
| Evaluate the frozen checkpoint | [Temporal notebook](notebooks/04.f_External_Temporal_Validation_V2.ipynb) |

<details>
<summary>Full reruns in the original workspace</summary>

<br>

The public clone contains source and aggregate evidence. Full reruns use the original workspace with the frozen data, preprocessing, executed notebook history, checkpoints, and protected manifests. Notebook cell outputs are stripped in this repository. Public survey source data are available from [CDC NHANES](https://wwwn.cdc.gov/nchs/nhanes/).

```bash
python -m pip install -r requirements-training.txt
python results_v2/code/execute_notebook_v2.py
python scripts/centralized_baseline.py --stage all
```

Run these commands in the original workspace. In the local project layout it is at `../skripsi/_local/proyek-induk/`. Participant-level records, split membership, individual predictions, model checkpoints, and local conference documents remain outside this public repository.

</details>

## Cite this work

Sulthonika Mahfudz Al Mujahidin, Yohanes Setiawan, and Philip Tobianto Daely, “Federated Learning with Effects of Client Heterogeneity and Model Architecture for Iron-Deficiency Anemia Screening,” presented at the 2026 3rd Beyond Technology Summit on Informatics International Conference (BTS-I2C), Jember, Indonesia, 19 December 2026. EDAS paper 1571382057.

```bibtex
@misc{almujahidin2026federatedida,
  author       = {Al Mujahidin, Sulthonika Mahfudz and Setiawan, Yohanes and Daely, Philip Tobianto},
  title        = {Federated Learning with Effects of Client Heterogeneity and
                  Model Architecture for Iron-Deficiency Anemia Screening},
  year         = {2026},
  month        = dec,
  howpublished = {Presented at the 2026 3rd Beyond Technology Summit on
                  Informatics International Conference (BTS-I2C), Jember, Indonesia},
  note         = {EDAS paper 1571382057}
}
```

Use [CITATION.cff](CITATION.cff) to cite the code and results. Use the proceedings citation once an official publication record with a DOI and page numbers is available.
