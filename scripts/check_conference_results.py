"""Check the archived aggregate results without retraining."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "results_v2"


def records(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


rounds = defaultdict(set)
all_rounds = records("metrics/training/all_rounds_v2.csv")
for row in all_rounds:
    round_number = int(row["round"])
    assert round_number not in rounds[row["run_id"]]
    rounds[row["run_id"]].add(round_number)

assert len(rounds) == 108 and len(all_rounds) == 10800
assert all(trail == set(range(1, 101)) for trail in rounds.values())
summary = records("metrics/training/round100_summary_v2.csv")
assert len(summary) == 36 and all(int(row["n_seeds"]) == 3 for row in summary)

central = records("centralized_baseline/metrics/monitoring_per_seed.csv")
internal = records("centralized_baseline/metrics/internal_comparison_per_seed.csv")
assert len(central) == 12 and len(internal) == 3
for key, expected in {"fl_recall": 0.9833, "centralized_recall": 0.9167,
                      "fl_f1": 0.7421, "centralized_f1": 0.7534}.items():
    assert round(mean(float(row[key]) for row in internal), 4) == expected

temporal = records("external_temporal_validation/metrics/external_metrics_summary.csv")
assert sorted((int(row["fn"]), int(row["fp"])) for row in temporal) == [(5, 75), (18, 52)]

print("Verified 108 federated runs, 12 centralized runs, and two temporal cohorts.")
