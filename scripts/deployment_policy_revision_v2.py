"""Companion analysis for Notebook 04.e.1. Reuses measured V2 results."""

from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

import deployment_selection_v2 as original


ROOT = original.ROOT
BASE = original.OUT
OUT = BASE / "policy_revision"
NOTEBOOK = "notebooks/04.e.1_Deployment_Selection_Policy_Revision_V2.ipynb"
VERSION = "04.e.1-v2"
STATUS = "PROVISIONAL — SUPERVISOR APPROVAL REQUIRED"
CONFIG = original.CONFIG
SEEDS = original.SEEDS
F1 = original.F1
RECALL = original.RECALL
LOSS = "monitoring_log_loss_mean"
MEDIAN = original.LAT + "_mean"
P95 = "inference_latency_p95_ms_mean"
TRAIN = original.TRAIN + "_mean"
MAX_MEDIAN = "max_seed_median_ms"
MAX_P95 = "max_seed_p95_ms"
BUDGETS = [1.0, 5.0, 20.0]
TOLERANCES = [0.01, 0.02, 0.05]
RECALL_FLOORS = [None, 0.875, 1.0]
PERFORMANCE_COLUMNS = [F1, RECALL, LOSS, P95, TRAIN, "fixed_order"]
PERFORMANCE_ASCENDING = [False, False, True, True, True, True]
FIGURES = ["performance_latency_tradeoff", "composite_score_decomposition",
           "policy_ranking_comparison", "f1_tolerance_frontier"]
check = original.check
sha = original.sha
json_in = original.json_in


def write_json(path, value):
    original.json_out(path, {"analysis_version": VERSION, **value})


def write_report(stage, filename, title, body):
    original.report(stage, filename, title, body)


def configuration_id(frame):
    return frame.model + "_" + frame.scenario + "_" + frame.algorithm


def caption(row):
    return original.label(tuple(row[key] for key in CONFIG))


def write_csv(stage, name, data):
    data.to_csv(stage / name, index=False)


def prepare_stage(folder):
    stage = Path(folder) / "policy_revision"
    for name in ["configs", "tables", "figures", "selection", "reports", "manifests", "metrics"]:
        (stage / name).mkdir(parents=True)
    write_json(stage / "configs/revised_policy_protocol.json", {
        "analysis_type": "Post-hoc deployment policy analysis",
        "approval_status": STATUS, "approved": False,
        "policy_a": "Reuse archived original 60/30/10 composite scores and ranks",
        "policy_b": {
            "feasibility": "Verified checkpoint, frozen inputs, finite quality, three seeds, CPU compatibility",
            "primary_exploratory_latency_budget_ms": 1.0,
            "latency_gate": "Maximum seed-specific P95 <= budget; all three checkpoints must satisfy it",
            "clinical_recall_minimum": None, "clinical_f1_minimum": None,
            "stability_gate": "Three valid seeds required; SD/minimum reported, no invented clinical cutoff",
            "ranking_columns": PERFORMANCE_COLUMNS, "ascending": PERFORMANCE_ASCENDING,
            "quality_ties": "Exact archived float64 values; no implicit practical-equivalence tolerance",
        },
        "policy_c": "Verify three-criterion Pareto membership; retain all nondominated candidates without a winner",
        "checkpoint_seed_policy": 42, "threshold": 0.5,
        "fixed_configuration_order": "Historical Notebook 04 order",
        "new_training_runs": 0, "new_benchmark_calls": 0, "new_statistical_tests": 0,
    })
    write_json(stage / "configs/policy_assumptions.json", {
        "latency_service_requirement_approved": False,
        "minimum_screening_performance_approved": False,
        "f1_tolerance_approved": False, "supervisor_approval_evidence": None,
        "latency_aggregation": {
            "median_ms": "Archived arithmetic mean of three checkpoint medians",
            "p95_ms": "Archived arithmetic mean of three checkpoint P95s",
            "feasibility_guard": "Maximum of three checkpoint medians or P95s, as labeled",
        },
        "clinical_caution": original.CLINICAL,
        "historical_exposure": original.HISTORY,
        "input_scope": "Monitoring round 100, original training runtime, original CPU timing and manifests",
        "historical_manifest_scope": "Original 04.e manifest covers its listed artifacts; revision has a separate manifest",
    })
    write_json(stage / "configs/policy_sensitivity_settings.json", {
        "exploratory_model_latency_budgets_ms": BUDGETS,
        "latency_statistics": [MAX_MEDIAN, MAX_P95], "exploratory_recall_floors": RECALL_FLOORS,
        "recall_gate_options": ["mean_across_seeds", "every_seed"],
        "absolute_f1_tolerances": TOLERANCES,
        "tolerance_selection": "F1 >= global maximum minus tolerance, then feasibility, then latency ascending",
        "tolerance_latency_preferences": [P95, MEDIAN],
        "tolerance_ties": "Other latency statistic, runtime, F1 descending, then fixed order",
        "filtered_composite_normalization": "Reuse full-36 normalization and archived scores after filtering",
        "new_composite_weights": None, "original_sensitivity_results": "Reuse all 04.e weight and stability records",
    })
    return stage


@dataclass
class Inputs:
    frames: dict
    docs: dict
    texts: dict
    master: pd.DataFrame
    summary: pd.DataFrame
    protected: dict
    historical: dict
    identity: dict
    original_winner: str
    historical_winner: str


def audit_inputs(stage):
    manifest = BASE / "manifests/deployment_selection_sha256_manifest.txt"
    check(manifest.is_file(), "Manifest 04.e tidak tersedia")
    hashes = {}
    frames, docs, texts = {}, {}, {}
    entries = [line.split("  ", 1) for line in manifest.read_text(encoding="utf-8").splitlines()]
    for checksum, relative in entries:
        path = (BASE / relative).resolve()
        check(path.is_relative_to(BASE) and not path.is_relative_to(OUT), "Manifest historis keluar dari lingkup 04.e")
        check(path.is_file() and sha(path) == checksum, f"Artefak historis berubah atau hilang: {relative}")
        hashes[path.relative_to(ROOT).as_posix()] = checksum
        if path.suffix == ".csv":
            frames[relative] = pd.read_csv(path)
        elif path.suffix == ".json":
            docs[relative] = json_in(path)
        elif path.suffix in (".md", ".txt"):
            texts[relative] = path.read_text(encoding="utf-8")
    listed = {relative for _, relative in entries}
    actual = {path.relative_to(BASE).as_posix() for path in BASE.rglob("*")
              if path.is_file() and not path.is_relative_to(OUT) and path != manifest}
    check(listed == actual and len(entries) == len(listed), "Inventaris 04.e tidak lengkap atau memiliki duplikat")
    hashes[manifest.relative_to(ROOT).as_posix()] = sha(manifest)
    for relative, digest in docs["manifests/input_sha256.json"].items():
        check(sha(ROOT / relative) == digest, f"Input V2 berubah sejak 04.e: {relative}")
        hashes[relative] = digest
    # Snapshot protected notebooks as opaque bytes, without parsing their evaluation outputs.
    for path in (ROOT / "notebooks").glob("*.ipynb"):
        if path.name != Path(NOTEBOOK).name:
            hashes[path.relative_to(ROOT).as_posix()] = sha(path)
    hashes["scripts/deployment_selection_v2.py"] = sha(ROOT / "scripts/deployment_selection_v2.py")
    historical = json_in(ROOT / original.HISTORICAL)
    identity = json_in(ROOT / original.TRAIN_LOCK)
    pipeline = json_in(ROOT / original.PIPELINE)
    contract = json_in(ROOT / original.CONTRACT)
    check(pipeline["feature_order"] == contract["feature_order"]
          and len(pipeline["feature_order"]) == 8
          and not set(pipeline["feature_order"]) & set(contract["forbidden"])
          and pipeline["fit_scope"] == "fixed training only"
          and identity["config"]["threshold"] == 0.5, "Kontrak fitur, scaler atau threshold berbeda")
    with np.load(ROOT / original.MONITOR, allow_pickle=False) as payload:
        check(payload["X"].shape == (140, 8) and payload["X"].dtype == np.float32
              and np.isfinite(payload["X"]).all() and payload["y"].shape == (140,)
              and set(payload["y"]) == {0, 1} and payload["y"].sum() == 8, "Kohort monitoring tidak cocok")
    master = frames["metrics/complete_108_run_comparison.csv"].copy()
    summary = frames["metrics/complete_36_configuration_summary.csv"].copy()
    source = pd.read_csv(ROOT / original.TRAIN_METRICS / "round100_per_seed_v2.csv")
    runtime = pd.read_csv(ROOT / original.TRAIN_METRICS / "training_runtime_v2.csv")
    expected_keys = pd.MultiIndex.from_product(
        [original.SCENARIOS, original.ALGORITHMS, list(original.MODELS), SEEDS], names=[*CONFIG, "seed"]).sort_values()
    check(len(summary) == 36 and len(master) == 108
          and master.set_index([*CONFIG, "seed"], verify_integrity=True).sort_index().index.equals(expected_keys),
          "36 konfigurasi atau 108 seed tidak lengkap")
    source = source.set_index(original.KEY, verify_integrity=True).sort_index()
    indexed = master.set_index(original.KEY, verify_integrity=True).sort_index()
    runtime = runtime.set_index(original.KEY, verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(indexed[[*original.MONITORING, *original.CONFUSION, "round"]],
                                  source[[*original.MONITORING, *original.CONFUSION, "round"]])
    np.testing.assert_array_equal(indexed[original.TRAIN], runtime.run_runtime_seconds)
    check(master["round"].eq(100).all() and master.checkpoint_status.eq("PASS").all()
          and master.benchmark_status.eq("PASS").all() and np.isfinite(master[original.MONITORING]).all().all(),
          "Metrik atau status run tidak valid")
    check(master.tp.add(master.fn).eq(8).all() and master.fp.add(master.tn).eq(132).all(),
          "Confusion counts tidak cocok dengan 8 IDA dan 132 non-IDA")
    np.testing.assert_allclose(master.monitoring_f1, 2 * master.tp / (2 * master.tp + master.fp + master.fn))
    np.testing.assert_allclose(master.monitoring_recall, master.tp / 8)
    np.testing.assert_allclose(master.monitoring_precision, master.tp / (master.tp + master.fp))
    np.testing.assert_allclose(master.monitoring_specificity, master.tn / 132)
    groups = master.groupby(CONFIG)
    archival = summary.set_index(CONFIG, verify_integrity=True).sort_index()
    for name in [*original.MONITORING, original.TRAIN, original.LAT,
                 "inference_latency_p95_ms", "inference_latency_mean_ms"]:
        values = groups[name]
        for suffix, calculation in (("mean", values.mean()), ("sd", values.std()), ("n_valid", values.count())):
            np.testing.assert_allclose(archival[f"{name}_{suffix}"], calculation, rtol=1e-10, atol=1e-12)
    raw = frames["metrics/inference_benchmark_raw.csv"]
    benchmark_protocol = docs["configs/benchmark_protocol.json"]
    expected_calls = pd.MultiIndex.from_product(
        [range(1, 9), sorted(master.run_id), range(1, 151)], names=["block", "run_id", "invocation"])
    check(raw.set_index(expected_calls.names, verify_integrity=True).sort_index().index.equals(expected_calls)
          and np.isfinite(raw.latency_ms).all() and raw.latency_ms.gt(0).all()
          and benchmark_protocol["sessions"] == 8 and benchmark_protocol["batch_size"] == 1,
          "Pengukuran benchmark asli tidak lengkap")
    cp = master.set_index("run_id", verify_integrity=True).sort_index()
    for col, observed in (
        (original.LAT, raw.groupby("run_id").latency_ms.median()),
        ("inference_latency_mean_ms", raw.groupby("run_id").latency_ms.mean()),
        ("inference_latency_p95_ms", raw.groupby("run_id").latency_ms.quantile(.95)),
    ):
        np.testing.assert_allclose(cp[col], observed, rtol=1e-10, atol=1e-12)
    recorded = frames["metrics/inference_benchmark_per_checkpoint.csv"].set_index("run_id").sort_index()
    pd.testing.assert_frame_equal(cp[recorded.columns], recorded)
    config_latency = frames["metrics/inference_benchmark_per_configuration.csv"].set_index(CONFIG).sort_index()
    np.testing.assert_allclose(archival[config_latency.columns], config_latency)
    check(cp.benchmark_repetitions.eq(1200).all(), "Jumlah benchmark asli tidak cocok")
    manifest_cp = pd.DataFrame(json_in(ROOT / original.CHECKPOINTS)["checkpoints"]).set_index("run_id")
    check(set(manifest_cp.index) == set(cp.index), "Manifest checkpoint tidak mencakup seluruh run")
    for rid, record in cp.iterrows():
        entry = manifest_cp.loc[rid]
        check(entry.path == record.checkpoint_path and entry.checkpoint_sha256 == record.checkpoint_sha256
              and hashes[record.checkpoint_path] == entry.checkpoint_sha256
              and entry.state_sha256 == record.state_sha256, f"Identitas checkpoint tidak cocok: {rid}")

    summary["configuration_id"] = configuration_id(summary)
    master["configuration_id"] = configuration_id(master)
    order = historical["selection_rule"]["fixed_configuration_order"]
    check(len(set(order)) == 36 and set(order) == set(summary.configuration_id), "Urutan deterministik berbeda")
    summary["fixed_order"] = summary.configuration_id.map({key: i for i, key in enumerate(order)})
    for name, function in [("min_seed_f1", "min"), ("min_seed_recall", "min"),
                           (MAX_MEDIAN, "max"), (MAX_P95, "max")]:
        source_column = {"min_seed_f1": "monitoring_f1", "min_seed_recall": "monitoring_recall",
                         MAX_MEDIAN: original.LAT, MAX_P95: "inference_latency_p95_ms"}[name]
        values = groups[source_column].agg(function)
        summary[name] = summary.set_index(CONFIG).index.map(values)
    for name in original.CONFUSION:
        summary[f"{name}_mean"] = summary.set_index(CONFIG).index.map(groups[name].mean())
    summary["base_feasible"] = summary.n_seeds.eq(3)
    check(summary.base_feasible.all(), "Kandidat belum layak secara teknis")
    selection = docs["selection/deployment_model_selection_v2.json"]
    a_id = f"{selection['selected_configuration']['model']}_{selection['selected_configuration']['scenario']}_{selection['selected_configuration']['algorithm']}"
    h_id = f"{historical['selected_model']}_{historical['selected_scenario']}_{historical['selected_algorithm']}"
    write_json(stage / "manifests/protected_inputs_sha256.json", {"files": hashes})
    write_report(stage, "INPUT_AUDIT", "Audit sumber revisi kebijakan", f"""
**PASS.** {len(listed) + 1} berkas asli 04.e diverifikasi sesuai SHA-256 dan dibaca sesuai tipenya.
Seluruh 36 konfigurasi dan 108 run cocok dengan monitoring round 100, runtime asli, dan manifest
checkpoint. Berkas notebook terdahulu diperiksa sebagai checksum tanpa mengurai hasil test.
Delapan IDA dan 132 non-IDA cocok dengan setiap confusion matrix.

Sebanyak {len(raw):,} catatan waktu asli menghasilkan median, mean, dan P95 yang cocok dengan
ringkasan checkpoint. Tiap checkpoint memiliki 1.200 pengukuran pada delapan sesi.
Feature contract, scaler dan input monitoring tetap cocok dengan manifest beku.
Hasil Wilcoxon dibaca dari CSV arsip. Manifest revisi memiliki lingkup direktori sendiri.
""")
    return Inputs(frames, docs, texts, master, summary, hashes, historical, identity, a_id, h_id)


@dataclass
class Policies:
    complete: pd.DataFrame
    decomposition: pd.DataFrame
    frontier: pd.DataFrame
    feasibility: pd.DataFrame
    scenarios: pd.DataFrame
    scenario_summary: pd.DataFrame
    tolerance_ranks: pd.DataFrame
    tolerance_summary: pd.DataFrame
    policy_comparison: pd.DataFrame
    performance_winner: str
    runtime_alternative: str


def ranked(frame, columns=PERFORMANCE_COLUMNS, ascending=PERFORMANCE_ASCENDING):
    ordered = frame.sort_values(columns, ascending=ascending, kind="stable").reset_index(drop=True)
    ordered.insert(0, "policy_rank", np.arange(1, len(ordered) + 1))
    return ordered


def baseline_audit(stage, data):
    archived = data.frames["metrics/composite_score_ranking.csv"].copy()
    archived["configuration_id"] = configuration_id(archived)
    check(archived["rank"].tolist() == list(range(1, 37)), "Ranking komposit asli tidak berurutan")
    columns = [F1, MEDIAN, TRAIN]
    ranges = archived[columns].agg(["min", "max"])
    expected = (archived[columns] - ranges.loc["min"]) / (ranges.loc["max"] - ranges.loc["min"])
    expected.iloc[:, 1:] = 1 - expected.iloc[:, 1:]
    expected.columns = original.COMPONENTS
    np.testing.assert_allclose(archived[original.COMPONENTS], expected, rtol=1e-12, atol=1e-12)
    weights = data.docs["configs/composite_scoring_policy.json"]["weights"]
    check(weights["primary"] == [0.6, 0.3, 0.1]
          and all(np.isclose(sum(values), 1) for values in weights.values()), "Bobot asli tidak cocok")
    expected_score = expected.to_numpy() @ weights["primary"]
    np.testing.assert_allclose(archived.composite_score, expected_score, rtol=1e-12, atol=1e-12)
    summary = data.summary.merge(archived[["configuration_id", "rank", *original.COMPONENTS,
                                          "composite_score", "pareto_status", "dominated_by_count"]],
                                 on="configuration_id", validate="one_to_one").rename(columns={"rank": "original_composite_rank"})
    for component, weight in zip(original.COMPONENTS, weights["primary"]):
        summary[component + "_contribution"] = summary[component] * weight
    # Verify membership independently of the original vectorized implementation.
    pareto_counts = []
    for point in summary[columns].to_numpy():
        dominating = summary[F1].ge(point[0]) & summary[MEDIAN].le(point[1]) & summary[TRAIN].le(point[2])
        strictly_better = summary[F1].gt(point[0]) | summary[MEDIAN].lt(point[1]) | summary[TRAIN].lt(point[2])
        pareto_counts.append(int((dominating & strictly_better).sum()))
    check(np.array_equal(pareto_counts, summary.dominated_by_count), "Status Pareto asli tidak cocok dengan data")
    write_csv(stage, "metrics/normalization_ranges.csv",
              ranges.T.rename_axis("criterion").reset_index().assign(
                  direction=["maximize", "minimize", "minimize"], original_weight=weights["primary"]))
    return summary


def scenario_rankings(summary):
    ranks, records = [], []
    for budget, latency, floor, mode in product(
            BUDGETS, [MAX_MEDIAN, MAX_P95], RECALL_FLOORS, ["mean_across_seeds", "every_seed"]):
        floor_key = "none" if floor is None else f"{floor:g}"
        scenario = f"{latency}_budget{budget:g}_recall{floor_key}_{mode}"
        recall = RECALL if mode == "mean_across_seeds" else "min_seed_recall"
        feasible = summary.base_feasible & summary[latency].le(budget)
        if floor is not None:
            feasible &= summary[recall].ge(floor)
        eligible = summary.loc[feasible]
        performance = ranked(eligible).assign(policy="performance_first")
        composite = ranked(eligible, ["original_composite_rank"], [True]).assign(policy="filtered_composite")
        combined = pd.concat([performance, composite], ignore_index=True).assign(
            scenario_id=scenario, latency_budget_ms=budget, latency_gate=latency,
            exploratory_recall_floor=np.nan if floor is None else floor, recall_gate=mode)
        ranks.append(combined)
        for policy in ["performance_first", "filtered_composite"]:
            ordered = combined.loc[combined.policy.eq(policy)]
            winner = ordered.iloc[0].configuration_id if not ordered.empty else None
            records.append({"scenario_id": scenario, "policy": policy, "latency_budget_ms": budget,
                            "latency_gate": latency, "exploratory_recall_floor": floor,
                            "recall_gate": mode, "eligible_configurations": len(eligible),
                            "recommended_configuration": winner})
    return pd.concat(ranks, ignore_index=True), pd.DataFrame(records)


def analyze_policies(stage, data):
    summary = baseline_audit(stage, data)
    performance = ranked(summary.loc[summary.base_feasible & summary[MAX_P95].le(BUDGETS[0])])
    check(len(performance) == 36, "Kondisi aktual berbeda dari seluruh kandidat yang layak")
    summary = summary.merge(performance[["configuration_id", "policy_rank"]], on="configuration_id",
                            validate="one_to_one").rename(columns={"policy_rank": "performance_first_rank"})
    perf_id = performance.iloc[0].configuration_id
    top_f1 = summary.loc[summary[F1].eq(summary[F1].max())]
    runtime_id = ranked(top_f1, [TRAIN, P95, "fixed_order"], [True, True, True]).iloc[0].configuration_id
    summary["candidate_roles"] = ""
    roles = [(data.original_winner, "original_composite_winner"),
             (data.historical_winner, "historical_monitoring_selection"),
             (perf_id, "performance_first"),
             (runtime_id, "highest_f1_lowest_runtime")]
    for cid, role in roles:
        summary.loc[summary.configuration_id.eq(cid), "candidate_roles"] += role + " "
    summary.loc[summary.pareto_status.eq("nondominated"), "candidate_roles"] += "pareto_frontier"
    decomposition = summary[["configuration_id", *CONFIG, "candidate_roles", "original_composite_rank", F1,
                             MEDIAN, TRAIN, *original.COMPONENTS,
                             *[component + "_contribution" for component in original.COMPONENTS], "composite_score"]]
    frontier = summary.loc[summary.pareto_status.eq("nondominated")].sort_values("performance_first_rank")
    write_csv(stage, "tables/composite_decomposition.csv", decomposition)
    write_csv(stage, "metrics/pareto_nondominated.csv", frontier)
    write_csv(stage, "metrics/performance_first_ranking.csv", performance)
    write_csv(stage, "metrics/f1_first_ranking.csv", ranked(summary))

    feasibility = pd.concat([summary[["configuration_id", *CONFIG, MEDIAN, P95, MAX_MEDIAN, MAX_P95,
                                     F1, RECALL]].assign(
        latency_budget_ms=budget,
        mean_median_within_budget=summary[MEDIAN].le(budget),
        mean_p95_within_budget=summary[P95].le(budget),
        every_seed_median_within_budget=summary[MAX_MEDIAN].le(budget),
        every_seed_p95_within_budget=summary[MAX_P95].le(budget))
        for budget in BUDGETS], ignore_index=True)
    write_csv(stage, "tables/practical_latency_feasibility.csv", feasibility)
    scenarios, scenario_summary = scenario_rankings(summary)
    write_csv(stage, "metrics/feasibility_policy_rankings.csv", scenarios)
    write_csv(stage, "metrics/feasibility_scenario_summary.csv", scenario_summary)

    tolerance_ranks, tolerance_records = [], []
    f1_max = summary[F1].max()
    for tolerance, latency in product(TOLERANCES, [P95, MEDIAN]):
        eligible = summary.loc[summary[F1].ge(f1_max - tolerance) & summary.base_feasible
                               & summary[MAX_P95].le(BUDGETS[0])]
        other_latency = MEDIAN if latency == P95 else P95
        ranked_eligible = ranked(eligible, [latency, other_latency, TRAIN, F1, "fixed_order"],
                                 [True, True, True, False, True])
        ranked_eligible["f1_tolerance"] = tolerance
        ranked_eligible["latency_preference"] = latency
        tolerance_ranks.append(ranked_eligible)
        winner = ranked_eligible.iloc[0]
        tolerance_records.append({
            "absolute_f1_tolerance": tolerance, "monitoring_f1_max": f1_max,
            "minimum_eligible_f1": f1_max - tolerance, "eligible_configurations": len(eligible),
            "latency_preference": latency, "best_eligible_latency_ms": winner[latency],
            "recommended_configuration": winner.configuration_id, F1: winner[F1], RECALL: winner[RECALL],
            TRAIN: winner[TRAIN], MEDIAN: winner[MEDIAN], P95: winner[P95],
            "f1_sacrificed": f1_max - winner[F1], "approval_status": STATUS,
        })
    tolerance_ranks = pd.concat(tolerance_ranks, ignore_index=True)
    tolerance_summary = pd.DataFrame(tolerance_records)
    write_csv(stage, "metrics/f1_tolerance_full_rankings.csv", tolerance_ranks)
    write_csv(stage, "tables/f1_tolerance_sensitivity.csv", tolerance_summary)

    weight_ranks = data.frames["metrics/weight_sensitivity_ranking.csv"].copy()
    weight_ranks["configuration_id"] = configuration_id(weight_ranks)
    performance_weight = weight_ranks.loc[weight_ranks.weight_scenario.eq("performance_oriented")]
    rows = [
        {"policy": "A_original_composite", "configuration_id": data.original_winner,
         "policy_rank": 1, "decision_role": "Historical 04.e policy baseline"},
        {"policy": "B_performance_first", "configuration_id": perf_id,
         "policy_rank": 1, "decision_role": "Conditional recommendation under exact quality hierarchy"},
        {"policy": "feasibility_filtered_composite", "configuration_id": data.original_winner,
         "policy_rank": 1, "decision_role": "1 ms max-seed P95 gate; fixed full-36 normalization"},
        {"policy": "archived_performance_oriented", "configuration_id": performance_weight.iloc[0].configuration_id,
         "policy_rank": 1, "decision_role": "Archived 75/20/5 policy"},
        *[{"policy": "C_pareto_frontier", "configuration_id": cid, "policy_rank": np.nan,
           "decision_role": "Nondominated trade-off; no unique Pareto winner"} for cid in frontier.configuration_id],
    ]
    comparison = pd.DataFrame(rows).merge(summary, on="configuration_id", validate="many_to_one")
    write_csv(stage, "tables/policy_ranking_comparison.csv", comparison)
    complete = summary.sort_values("performance_first_rank")
    # Keep numeric values alongside formatted F1 so the table is directly reusable.
    complete["Monitoring F1 mean ± SD"] = complete.apply(
        lambda row: f"{row[F1]:.4f} ± {row.monitoring_f1_sd:.4f}", axis=1)
    write_csv(stage, "tables/complete_policy_comparison.csv", complete)
    return Policies(complete, decomposition, frontier, feasibility, scenarios, scenario_summary,
                    tolerance_ranks, tolerance_summary, comparison, perf_id, runtime_id)


def practical_analysis(stage, data, policies):
    summary = policies.complete
    reference = summary.set_index("configuration_id", drop=False).loc[data.original_winner]
    relevant = summary.loc[summary.performance_first_rank.le(10)
                           | summary.configuration_id.eq(data.original_winner)
                           | summary.pareto_status.eq("nondominated")]
    differences = relevant[["configuration_id", *CONFIG, F1, RECALL, MEDIAN, P95, TRAIN,
                            "fp_mean", "fn_mean"]].copy()
    for column in [F1, RECALL, MEDIAN, P95, TRAIN, "fp_mean", "fn_mean"]:
        differences[f"{column}_minus_original"] = differences[column] - reference[column]
    differences["median_latency_change_percent"] = (differences[MEDIAN] / reference[MEDIAN] - 1) * 100
    differences["p95_latency_change_percent"] = (differences[P95] / reference[P95] - 1) * 100
    differences["reference_configuration"] = reference.configuration_id
    write_csv(stage, "metrics/top_candidate_tradeoffs_vs_original.csv", differences)
    best = summary.set_index("configuration_id", drop=False).loc[policies.performance_winner]
    minimum_recall = summary.loc[summary[RECALL].eq(1), ["configuration_id", F1, "fp_mean", "fn_mean"]]
    write_csv(stage, "metrics/recall_one_false_positive_comparison.csv", minimum_recall)

    pairs = []
    important = set(relevant.configuration_id)
    left = data.master.loc[data.master.configuration_id.isin(important)]
    ref = data.master.loc[data.master.configuration_id.eq(reference.configuration_id)].set_index("seed")
    for record in left.to_dict("records"):
        baseline = ref.loc[record["seed"]]
        pairs.append({**{k: record[k] for k in ["configuration_id", *CONFIG, "seed", *original.CONFUSION,
                                               *original.MONITORING, original.LAT, "inference_latency_p95_ms"]},
                      "fp_minus_original_same_seed": int(record["fp"] - baseline.fp),
                      "fn_minus_original_same_seed": int(record["fn"] - baseline.fn)})
    write_csv(stage, "metrics/candidate_confusion_per_seed.csv", pd.DataFrame(pairs))
    preprocessing = data.frames["metrics/preprocessing_benchmark_raw.csv"].preprocessing_ms
    components = [
        ("Model forward and sigmoid", "MEASURED", float(reference[MEDIAN]),
         f"Archived {data.original_winner}; CPU eager PyTorch; loaded model; prebuilt tensor"),
        ("Numeric preprocessing and tensor conversion", "MEASURED", float(preprocessing.median()), "Separate timer; frozen numeric raw row"),
        ("Deployed backend runtime and request dispatch", "NOT MEASURED", None, "Website backend has not been integrated"),
        ("Form input parsing and validation", "NOT MEASURED", None, "No application request path measured"),
        ("Checkpoint loading and cold startup", "NOT MEASURED", None, "Outside original model-only timing"),
        ("Serialization", "NOT MEASURED", None, "HTTP encoding and response construction"),
        ("API overhead", "NOT MEASURED", None, "Routing and middleware"),
        ("Network overhead", "NOT MEASURED", None, "Request and response transport"),
        ("Browser rendering", "NOT MEASURED", None, "Client rendering"),
        ("End-to-end website response", "NOT MEASURED", None, "Requires a measured integrated request"),
    ]
    write_csv(stage, "metrics/application_latency_components.csv",
              pd.DataFrame(components, columns=["component", "measurement_status", "median_ms", "scope"]))
    write_report(stage, "PRACTICAL_LATENCY_ANALYSIS", "Latensi absolut dan kelayakan eksploratif", f"""
Pada 36 konfigurasi, mean median checkpoint berkisar {summary[MEDIAN].min():.6f} sampai
{summary[MEDIAN].max():.6f} ms. Rerata P95 checkpoint berkisar {summary[P95].min():.6f} sampai
{summary[P95].max():.6f} ms. Nilai P95 maksimum pada satu checkpoint adalah
{data.master.inference_latency_p95_ms.max():.6f} ms. Seluruh kandidat memenuhi anggaran
model-only 1, 5 dan 20 ms, bahkan saat batas diterapkan pada seed dengan P95 terbesar.

Dibanding {caption(reference)}, {caption(best)} menambah mean median
{best[MEDIAN] - reference[MEDIAN]:.6f} ms atau
{(best[MEDIAN] / reference[MEDIAN] - 1) * 100:.2f}% relatif terhadap LR. Rasio latency
{best[MEDIAN] / reference[MEDIAN]:.3f} kali menyatakan perbedaan komputasi model pada host
terukur. Selisih absolutnya {1000 * (best[MEDIAN] - reference[MEDIAN]):.3f} mikrodetik.

Kelayakan seluruh model berlaku pada anggaran eksploratif yang dipakai. Persyaratan layanan
website masih memerlukan persetujuan. Median preprocessing terpisah {preprocessing.median():.6f} ms.
Backend aplikasi, serialisasi, API, jaringan, browser, startup dan waktu respons gabungan
berstatus NOT MEASURED. Dampak penghematan mikrodetik pada pengalaman pengguna memerlukan
pengukuran jalur website lengkap. Nilai komponen yang belum diukur disimpan sebagai kosong.
""")
    return differences


def sensitivity_analysis(stage, data, policies):
    archived = data.frames["metrics/weight_sensitivity_ranking.csv"].copy()
    archived["configuration_id"] = configuration_id(archived)
    stability = data.frames["metrics/ranking_stability.csv"].copy()
    stability["configuration_id"] = configuration_id(stability)
    check(len(archived) == 144 and archived.groupby("weight_scenario")["rank"].apply(
        lambda x: sorted(x) == list(range(1, 37))).all(), "Sensitivitas bobot historis tidak lengkap")
    check(len(stability) == 612 and stability.groupby(["sensitivity", "case"])["rank"].apply(
        lambda x: sorted(x) == list(range(1, 37))).all(), "Sensitivitas stabilitas historis tidak lengkap")
    write_csv(stage, "metrics/archived_weight_sensitivity.csv", archived)
    write_csv(stage, "metrics/archived_ranking_stability.csv", stability)
    matrix = archived.pivot(index="configuration_id", columns="weight_scenario", values="rank")
    matrix.columns = [f"archived_{column}_rank" for column in matrix.columns]
    matrix = policies.complete.set_index("configuration_id")[
        [*CONFIG, "original_composite_rank", "performance_first_rank", "pareto_status"]].join(matrix)
    matrix["performance_minus_original_rank"] = matrix.performance_first_rank - matrix.original_composite_rank
    write_csv(stage, "metrics/policy_rank_matrix.csv", matrix.reset_index())

    revised = []
    summary = policies.complete
    for seed in SEEDS:
        columns = ["monitoring_f1", "monitoring_recall", "monitoring_log_loss",
                   "inference_latency_p95_ms", original.TRAIN]
        remaining = data.master.loc[data.master.seed.ne(seed)]
        means = remaining.groupby(CONFIG)[columns].mean().add_suffix("_mean").reset_index()
        means["configuration_id"] = configuration_id(means)
        frame = summary.drop(columns=[f"{name}_mean" for name in columns]).merge(
            means[["configuration_id", *[f"{name}_mean" for name in columns]]],
            on="configuration_id", validate="one_to_one")
        limit = remaining.groupby("configuration_id").inference_latency_p95_ms.max()
        frame[MAX_P95] = frame.configuration_id.map(limit)
        ordered = ranked(frame.loc[frame[MAX_P95].le(BUDGETS[0])])
        revised.append(ordered.assign(sensitivity="leave_one_seed_out", case=str(seed), n_training_seeds=2))
    blocks = data.frames["metrics/inference_benchmark_per_checkpoint_block.csv"]
    for block, measured in blocks.groupby("block"):
        group = measured.groupby(CONFIG).block_p95_ms
        block_summary = group.mean().rename(P95).reset_index()
        block_summary["configuration_id"] = configuration_id(block_summary)
        frame = summary.drop(columns=P95).merge(block_summary[["configuration_id", P95]],
                                                on="configuration_id", validate="one_to_one")
        limit = group.max()
        frame[MAX_P95] = frame.set_index(CONFIG).index.map(limit)
        ordered = ranked(frame.loc[frame[MAX_P95].le(BUDGETS[0])])
        revised.append(ordered.assign(sensitivity="single_benchmark_session", case=str(block), n_training_seeds=3))
    revised = pd.concat(revised, ignore_index=True)
    write_csv(stage, "metrics/performance_first_stability.csv",
              revised[["sensitivity", "case", "policy_rank", "configuration_id", *CONFIG,
                       F1, RECALL, LOSS, P95, TRAIN, "n_training_seeds"]])
    winners = []
    for source, frame, rank_column in (
        ("archived_composite", stability, "rank"), ("performance_first", revised, "policy_rank")):
        winner = frame.loc[frame[rank_column].eq(1)]
        for sensitivity, group in winner.groupby("sensitivity", sort=False):
            for cid, count in group.configuration_id.value_counts().items():
                winners.append({"decision_rule": source, "sensitivity": sensitivity,
                                "configuration_id": cid, "wins": count, "cases": len(group)})
    winner_table = pd.DataFrame(winners)
    write_csv(stage, "metrics/stability_winner_counts.csv", winner_table)
    write_csv(stage, "metrics/archived_wilcoxon_summary.csv", data.frames["metrics/wilcoxon_results.csv"])
    weight_winners = archived.loc[archived["rank"].eq(1), ["weight_scenario", "configuration_id", "composite_score"]]
    write_csv(stage, "metrics/archived_weight_winners.csv", weight_winners)
    details = "\n".join(f"- {row.weight_scenario} memilih {row.configuration_id} dengan skor {row.composite_score:.6f}."
                        for row in weight_winners.itertuples())
    details += "\n" + "\n".join(
        f"- {row.decision_rule}, {row.sensitivity} memberi {row.configuration_id} {row.wins}/{row.cases} posisi pertama."
        for row in winner_table.itertuples())
    retained = winner_table.loc[winner_table.decision_rule.eq("performance_first")
                                & winner_table.sensitivity.eq("leave_one_seed_out")
                                & winner_table.configuration_id.eq(policies.performance_winner), "wins"].sum()
    write_report(stage, "POLICY_SENSITIVITY_REPORT", "Sensitivitas kebijakan dan pengukuran", f"""
{details}

Hasil komposit memakai empat skenario bobot asli, enam transfer bobot 0,05, tiga kasus
leave-one-seed-out, dan delapan sesi asli. Pergantian posisi pertama menunjukkan ketergantungan
pada preferensi dan timing. Perbandingan performance-first memakai data yang sama dengan
urutan kualitas yang tetap. Variasi sesi berpengaruh setelah metrik kualitas yang lebih awal
seri, atau jika latency gate terlanggar.

Analisis leave-one-seed-out menyisakan dua seed pada kohort monitoring yang sama. Analisis ini
menggambarkan kepekaan terhadap seed. Latensi delapan sesi berasal dari satu host sehingga
hasilnya bersyarat pada lingkungan tersebut.

Kandidat performance-first utama tetap pertama pada {int(retained)}/3 kasus leave-one-seed-out.
Pemilihan kandidat sensitif terhadap seed yang dipertahankan. Stabilitas terhadap sesi latency
tidak mengatasi ketidakstabilan kualitas monitoring ketika satu seed dikeluarkan.

Sembilan hasil Wilcoxon lama ditampilkan kembali sebagai bukti tambahan. F1 dan runtime
memiliki tiga pasangan seed. Uji baru berjumlah nol. Ranking kebijakan diperoleh melalui
aturan keputusan yang dinyatakan pada protokol revisi.
""")
    return matrix.reset_index(), winner_table


def candidate_manifests(stage, data, policies):
    import torch

    summary = policies.complete.set_index("configuration_id", drop=False)
    tolerance_winners = set(policies.tolerance_summary.recommended_configuration)
    candidates = list(dict.fromkeys(
        [policies.performance_winner, policies.runtime_alternative,
         *sorted(tolerance_winners, key=lambda cid: int(summary.loc[cid].fixed_order))]))
    functions = original.frozen_functions(json_in(ROOT / original.NB03)["cells"], data.identity)
    pipeline = json_in(ROOT / original.PIPELINE)
    feature_contract = json_in(ROOT / original.CONTRACT)
    architectures = pd.read_csv(ROOT / original.ARCHITECTURES).set_index("model", verify_integrity=True)
    rows, manifests = [], []
    for cid in candidates:
        row = summary.loc[cid]
        all_seeds = data.master.loc[data.master.configuration_id.eq(cid)].set_index("seed", drop=False, verify_integrity=True)
        selected = all_seeds.loc[42]
        cp = torch.load(ROOT / selected.checkpoint_path, map_location="cpu", weights_only=True)
        check(sha(ROOT / selected.checkpoint_path) == selected.checkpoint_sha256
              and original.sha(ROOT / original.PIPELINE) == data.protected[original.PIPELINE]
              and cp["feature_order"] == pipeline["feature_order"] == feature_contract["feature_order"]
              and cp["configuration"]["threshold"] == 0.5 and cp["final_round"] == 100
              and cp["state_sha256"] == functions["state_hash"](cp["state_dict"]) == selected.state_sha256
              and all(cp[key] == selected[key] for key in [*CONFIG, "seed", "run_id"]),
              f"Verifikasi checkpoint seed 42 gagal: {cid}")
        model = functions[original.MODELS[row.model]]().cpu().eval()
        model.load_state_dict(cp["state_dict"], strict=True)
        check(all(torch.isfinite(tensor).all() for tensor in model.state_dict().values())
              and sum(p.numel() for p in model.parameters()) == int(row.parameter_count)
              == int(architectures.loc[row.model, "parameter_count"]), f"State atau arsitektur berbeda: {cid}")
        metrics = {}
        for name in original.MONITORING:
            value = float(cp["final_monitoring_metrics"][name])
            np.testing.assert_allclose(value, selected[name], rtol=0, atol=1e-12)
            metrics[name] = {"seed42": value, "three_seed_mean": float(row[name + "_mean"]),
                             "seed42_minus_mean": value - float(row[name + "_mean"])}
        quality_policy = "Exact performance-first hierarchy" if cid == policies.performance_winner else (
            "Highest mean F1; lowest original training runtime" if cid == policies.runtime_alternative
            else "Exploratory F1 tolerance with P95 preference")
        rows.append({
            "configuration_id": cid, **{key: row[key] for key in CONFIG}, "decision_policy": quality_policy,
            "monitoring_f1_mean": row[F1], "monitoring_recall_mean": row[RECALL],
            "monitoring_log_loss_mean": row[LOSS], "seed42_f1": selected.monitoring_f1,
            "seed42_recall": selected.monitoring_recall,
            "seed42_f1_minus_configuration_mean": selected.monitoring_f1 - row[F1],
            "seed42_log_loss": selected.monitoring_log_loss,
            "seed42_log_loss_minus_configuration_mean": selected.monitoring_log_loss - row[LOSS],
            "mean_seed_median_latency_ms": row[MEDIAN], "mean_seed_p95_latency_ms": row[P95],
            "seed42_median_latency_ms": selected[original.LAT], "seed42_p95_latency_ms": selected.inference_latency_p95_ms,
            "training_runtime_mean_seconds": row[TRAIN], "parameter_count": int(row.parameter_count),
            "pareto_status_f1_median_runtime": row.pareto_status,
            "seed_policy": "Fixed seed 42, conditional on policy approval", "approval_status": STATUS,
            "limitations": "Eight monitoring positives, three seeds, one timing host, website response NOT MEASURED",
        })
        manifests.append({
            "configuration_id": cid, "configuration": {key: row[key] for key in CONFIG},
            "decision_policy": quality_policy, "checkpoint_seed": 42, "checkpoint_path": selected.checkpoint_path,
            "checkpoint_sha256": selected.checkpoint_sha256, "state_sha256": selected.state_sha256,
            "architecture_class": original.MODELS[row.model], "architecture_notebook": original.NB03,
            "architecture_source_sha256": data.identity["notebook_source_sha256"],
            "parameter_count": int(row.parameter_count), "decision_threshold": 0.5,
            "pareto_status_f1_median_runtime": row.pareto_status,
            "feature_order": pipeline["feature_order"], "feature_contract_path": original.CONTRACT,
            "feature_contract_sha256": data.protected[original.CONTRACT],
            "frozen_scaler_path": original.PIPELINE, "frozen_scaler_sha256": data.protected[original.PIPELINE],
            "seed_specific_monitoring": metrics,
            "seed_specific_latency": {"median_ms": float(selected[original.LAT]),
                                      "p95_ms": float(selected.inference_latency_p95_ms)},
            "approval_status": STATUS, "approved": False, "locked": False, "temporal_validation_ready": False,
        })
    recommendation = {
        "approval_status": STATUS, "analysis_type": "Post-hoc deployment policy analysis",
        "approved": False, "locked": False, "temporal_validation_ready": False,
        "performance_first_conditional_candidate": policies.performance_winner,
        "conditional_candidates": manifests,
        "stability_winner_counts": pd.read_csv(stage / "metrics/stability_winner_counts.csv").to_dict("records"),
        "pending_decisions": ["Approve the performance hierarchy and quality tie handling",
                              "Define model and application latency requirements",
                              "Define acceptable screening performance and any F1 sacrifice",
                              "Approve configuration and deterministic seed 42 before a revised lock"],
        "clinical_caution": original.CLINICAL, "historical_test_exposure": original.HISTORY,
    }
    write_json(stage / "selection/provisional_deployment_recommendation_v2.json", recommendation)
    write_csv(stage, "tables/deployment_recommendation.csv", pd.DataFrame(rows))
    write_json(stage / "selection/deployment_policy_revision_v2.json", {
        "approval_status": STATUS, "approved": False, "locked": False,
        "original_composite_baseline": data.original_winner,
        "historical_monitoring_baseline": data.historical_winner,
        "performance_first_conditional_candidate": policies.performance_winner,
        "highest_f1_runtime_alternative": policies.runtime_alternative,
        "f1_tolerance_candidates": sorted(tolerance_winners),
        "pareto_configuration_ids": policies.frontier.configuration_id.tolist(),
        "policy_protocol": "configs/revised_policy_protocol.json",
        "provisional_recommendation": "selection/provisional_deployment_recommendation_v2.json",
        "historical_lock_path": "results_v2/deployment_selection/selection/external_validation_lock_v2.json",
        "revised_lock_path": None, "temporal_validation_ready": False,
        "held_out_datasets_used": [], "threshold": 0.5, "seed_policy": 42,
    })
    return pd.DataFrame(rows), recommendation


def reports(stage, data, policies, recommendation, stability):
    lookup = policies.complete.set_index("configuration_id", drop=False)
    lr = lookup.loc[data.original_winner]
    history = lookup.loc[data.historical_winner]
    best = lookup.loc[policies.performance_winner]
    runtime = lookup.loc[policies.runtime_alternative]
    f1_gap = best[F1] - lr[F1]
    latency_gap = best[MEDIAN] - lr[MEDIAN]
    retained = int(stability.loc[stability.decision_rule.eq("performance_first")
                                & stability.sensitivity.eq("leave_one_seed_out")
                                & stability.configuration_id.eq(policies.performance_winner), "wins"].sum())
    check(recommendation["approval_status"] == STATUS and not recommendation["approved"],
          "Status persetujuan draft tidak konsisten")
    pareto_note = (
        f"Pada ruang F1, median inferensi, dan runtime, kandidat performance-first berstatus "
        f"{best.pareto_status} dengan {int(best.dominated_by_count)} kandidat yang mendominasi. "
        "Hierarki B memasukkan log-loss sebelum waktu, sedangkan frontier tiga kriteria tersebut "
        "menilai F1 dan kedua waktu. Perbedaan ruang keputusan ini menjelaskan hasil yang berbeda."
    )
    normalization = pd.read_csv(stage / "metrics/normalization_ranges.csv")
    range_lines = "\n".join(
        f"- {row.criterion} mempunyai minimum {row.min:.9f}, maksimum {row.max:.9f}, dan bobot {row.original_weight:.2f}."
        for row in normalization.itertuples())
    write_report(stage, "ORIGINAL_POLICY_AUDIT", "Audit kebijakan komposit awal", f"""
{caption(lr)} memimpin dengan skor {lr.composite_score:.6f}, peringkat
{int(lr.original_composite_rank)}. Kontribusi F1 {lr.f1_norm_contribution:.6f},
inferensi {lr.inference_efficiency_contribution:.6f}, dan runtime
{lr.training_efficiency_contribution:.6f}. Untuk {caption(history)}, kontribusi yang sama
adalah {history.f1_norm_contribution:.6f}, {history.inference_efficiency_contribution:.6f},
dan {history.training_efficiency_contribution:.6f}, menghasilkan {history.composite_score:.6f}.

{range_lines}

Pada kandidat F1 tertinggi, F1 memberi kontribusi {best.f1_norm_contribution:.6f}.
Kehilangan kontribusi F1 akibat memilih LR sebesar
{best.f1_norm_contribution - lr.f1_norm_contribution:.6f} dapat dikompensasi oleh perbedaan
komponen efisiensi dalam rentang min–max tersebut. Rentang inferensi penuh hanya
{normalization.set_index('criterion').loc[MEDIAN, 'max'] - normalization.set_index('criterion').loc[MEDIAN, 'min']:.6f} ms.
Min–max memberi keuntungan besar untuk posisi relatif dalam rentang ini, meski seluruh kandidat
memenuhi anggaran model-only yang diperiksa.

Audit merekonstruksi nilai normalisasi dan kontribusi untuk memeriksa kesesuaian dengan arsip.
Kebijakan A menggunakan skor dan ranking asli. Bobot menyatakan preferensi keputusan.
Relevansi waktu terhadap website perlu dinilai dengan latency budget dan pengukuran sistem.
""")
    write_report(stage, "PERFORMANCE_EFFICIENCY_TRADEOFF", "Kualitas skrining dan efisiensi", f"""
Pada monitoring yang sama, {caption(lr)} memiliki F1 {lr[F1]:.6f}, recall {lr[RECALL]:.6f},
dan FP rerata {lr.fp_mean:.3f}. {caption(best)} memiliki F1 {best[F1]:.6f},
recall {best[RECALL]:.6f}, dan FP rerata {best.fp_mean:.3f}. Selisih F1 absolut
{f1_gap:.6f} terjadi bersama penurunan FP rerata {lr.fp_mean - best.fp_mean:.3f}.
Selisih FN rerata {best.fn_mean - lr.fn_mean:.3f}. Per-seed confusion counts tersedia pada
metrics/candidate_confusion_per_seed.csv.

Kebijakan B memakai mean F1, recall, log-loss, P95, runtime, lalu urutan konfigurasi historis.
Kebijakan ini memilih {caption(best)}. Tiga konfigurasi ResMLP IID mempunyai F1 dan recall
yang sama pada ketiga seed, dengan 8 TP, 2 FP, 0 FN dan 130 TN pada setiap run.
Perbedaan log-loss rerata terhadap {caption(runtime)} sebesar
{runtime[LOSS] - best[LOSS]:.9f} membuat hierarki eksak memilih {best.algorithm}.

{caption(runtime)} adalah alternatif F1 tertinggi dengan runtime terkecil
{runtime[TRAIN]:.6f} s, dibanding {best[TRAIN]:.6f} s pada kandidat B.
Keduanya memerlukan mean median sekitar {runtime[MEDIAN]:.6f} dan {best[MEDIAN]:.6f} ms.
Keputusan menerima selisih log-loss kecil demi runtime offline lebih rendah perlu dibahas
dengan dosen. Bukti monitoring ini terbatas pada delapan kasus IDA dan tiga seed.

{pareto_note}

Toleransi F1 0,01, 0,02 dan 0,05 menghasilkan beberapa alternatif sesuai preferensi median atau
P95. Nilai toleransi menyatakan pengurangan absolut pada F1. Kelayakan klinisnya masih
memerlukan dasar dan persetujuan. Recall satu pada delapan kasus menggambarkan pengamatan
monitoring yang tersedia. Satu perubahan prediksi pada kasus IDA menggeser recall seed 0,125.
""")
    tolerance_lines = "\n".join(
        f"- ΔF1 {row.absolute_f1_tolerance:.2f}, {row.latency_preference} memberi {row.eligible_configurations} kandidat "
        f"dan memilih {row.recommended_configuration}."
        for row in policies.tolerance_summary.itertuples())
    write_report(stage, "SUPERVISOR_DECISION_BRIEF", "Bahan konsultasi keputusan model", f"""
**{STATUS}**

1. Composite 60/30/10 memilih {caption(lr)} dengan skor {lr.composite_score:.6f}.
   Kontribusi efisiensi inferensi dan runtime masing-masing
   {lr.inference_efficiency_contribution:.6f} dan {lr.training_efficiency_contribution:.6f}.
2. Dibanding mean F1 tertinggi {best[F1]:.6f}, LR mengorbankan {f1_gap:.6f} F1 absolut.
   FP monitoring bertambah {lr.fp_mean - best.fp_mean:.3f} per seed dan FN tetap sama pada kandidat ini.
3. Penghematan median model-only LR terhadap kandidat B sebesar {latency_gap:.6f} ms
   atau {latency_gap * 1000:.3f} mikrodetik. Perbandingan relatifnya {best[MEDIAN] / lr[MEDIAN]:.3f} kali.
4. Semua 36 konfigurasi memenuhi anggaran 1, 5 dan 20 ms pada median dan P95,
   termasuk P95 maksimum antar-seed. Waktu respons website berstatus NOT MEASURED.
5. Performance-first eksak memilih {caption(best)}. Performance-oriented 75/20/5 dari
   analisis lama dan alternatif highest-F1 dengan runtime terkecil menunjuk {caption(runtime)}.
   Pareto menyisakan {len(policies.frontier)} kandidat yang mempunyai trade-off.
6. Monitoring hanya memiliki delapan IDA. F1 dan confusion counts tiga seed berbagi
   peserta yang sama. Kandidat performance-first utama tetap pertama pada {retained}/3 kasus
   leave-one-seed-out. Rekomendasi konfigurasi sensitif terhadap seed.
   Kandidat B berstatus {best.pareto_status} pada ruang F1, median dan runtime karena
   prioritas log-loss berada sebelum efisiensi pada kebijakan B.
7. Rekomendasi kondisional utama mengikuti kebijakan B. Alternatif hemat runtime mengikuti
   {caption(runtime)}. Toleransi F1 dengan P95 dipaparkan bersama alternatif median pada tabel D.
8. Dosen perlu menyepakati prioritas kualitas, perlakuan terhadap seri atau metrik yang dekat,
   kebutuhan latency sistem, minimum performa, dan toleransi F1 yang diterima.
9. Kebijakan revisi belum disetujui. Draft checkpoint seed 42 telah diverifikasi.
   Handoff resmi menuju 04.f menunggu keputusan dan lock revisi yang disetujui.
""")
    revised_stability = stability.loc[stability.decision_rule.eq("performance_first")]
    stability_text = "\n".join(
        f"- {row.sensitivity} memberi {row.configuration_id} {row.wins}/{row.cases} kemenangan."
        for row in revised_stability.itertuples())
    write_report(stage, "FINAL_POLICY_REVISION_REPORT", "04.e.1 · Revisi kebijakan pemilihan deployment", f"""
**Analisis COMPLETE. Status keputusan {STATUS}.**

## Temuan utama

Kebijakan A tetap menunjuk {caption(lr)} dengan skor {lr.composite_score:.6f}.
Kebijakan B, setelah kelayakan eksploratif 1 ms memakai P95 maksimum antar-seed,
menunjuk {caption(best)} dengan F1 {best[F1]:.6f} ± {best.monitoring_f1_sd:.6f},
recall {best[RECALL]:.6f}, dan log-loss rerata {best[LOSS]:.9f}.
Kebijakan C memuat {len(policies.frontier)} konfigurasi nondominated.
Keputusan historis monitoring tetap tercatat sebagai {caption(history)}.

| Kriteria | Composite awal | Performance-first |
| --- | --- | --- |
| Mean F1 monitoring | {lr[F1]:.6f} | {best[F1]:.6f} |
| Mean recall | {lr[RECALL]:.6f} | {best[RECALL]:.6f} |
| Mean FP per seed | {lr.fp_mean:.3f} | {best.fp_mean:.3f} |
| Mean FN per seed | {lr.fn_mean:.3f} | {best.fn_mean:.3f} |
| Mean median model-only (ms) | {lr[MEDIAN]:.6f} | {best[MEDIAN]:.6f} |
| Mean P95 checkpoint (ms) | {lr[P95]:.6f} | {best[P95]:.6f} |
| Mean runtime 100 round (s) | {lr[TRAIN]:.6f} | {best[TRAIN]:.6f} |

Pemilihan berdasarkan hierarki kualitas mempertahankan selisih F1 {f1_gap:.6f} dengan
tambahan median model-only {latency_gap:.6f} ms. Semua 36 kandidat memenuhi anggaran
eksploratif 1, 5, dan 20 ms. Persyaratan layanan website belum ditetapkan.

## Sensitivitas dan alternatif

{tolerance_lines}

{stability_text}

Kandidat utama tetap pertama pada {retained}/3 kasus leave-one-seed-out. Pemilihan konfigurasi
performance-first belum robust terhadap seed yang dipertahankan, meskipun ranking per sesi
timing stabil. Leave-one-seed-out memberi analisis sensitivitas pada kohort yang sama.

Hasil sensitivitas bobot dan timing komposit lama tetap menunjukkan bahwa pilihan komposit
bergantung pada preferensi dan sesi. Kandidat B mengikuti log-loss sebagai tie-break
sebelum efisiensi. Alternatif {caption(runtime)} mempunyai F1 dan recall sama, dengan
runtime {runtime[TRAIN]:.6f} s dan mean median {runtime[MEDIAN]:.6f} ms.
Selisih loss rerata terhadap B sebesar {runtime[LOSS] - best[LOSS]:.9f}.

{pareto_note}

## Bukti dan batas interpretasi

Median tabel adalah rerata tiga median checkpoint. P95 tabel adalah rerata tiga P95 checkpoint.
Latency gate memakai seed dengan nilai terbesar. Nilai tersebut merupakan pengukuran model
CPU batch 1 pada satu host. Preprocessing ditiming terpisah. Serialization, backend aplikasi,
API, jaringan, rendering browser, startup serta respons end-to-end berstatus NOT MEASURED.

Semua F1 dan confusion counts berasal dari monitoring round 100 pada threshold 0,50.
Kohort monitoring memiliki delapan IDA. Leave-one-seed-out berbagi peserta yang sama.
Sembilan hasil Wilcoxon asli dipertahankan dan dipakai sebagai bukti tambahan, dengan unit
analisis yang tetap. Tiga pasangan seed membatasi inferensi F1 dan runtime.

## Handoff dan QA

Semua 36 konfigurasi masuk tabel A. Kontribusi normalisasi diperiksa terhadap skor arsip.
Checkpoint rekomendasi seed 42 diperiksa melalui SHA-256, hash state, strict reload,
parameter finite, urutan fitur dan scaler. Metrik seed 42 ditampilkan terpisah dari rerata seed.
Tabel A–F dan empat gambar PDF/SVG/PNG memakai data yang sama. Sumber dan seluruh hasil
historis diverifikasi ulang dengan checksum sebelum hasil revisi diterbitkan.

Draft manifest berada di selection/provisional_deployment_recommendation_v2.json.
Persetujuan kebijakan, konfigurasi dan checkpoint diperlukan sebelum lock revisi menuju 04.f.
{original.CLINICAL} {original.HISTORY}
""")


def figures(stage, data, policies, matrix):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    colors = json_in(ROOT / original.STYLE)["algorithm_colors"]
    frame = policies.complete
    lookup = frame.set_index("configuration_id", drop=False)
    marks = dict(zip(original.MODELS, ["o", "s", "^", "D"]))
    lr, historic = lookup.loc[data.original_winner], lookup.loc[data.historical_winner]
    with plt.rc_context({"font.family": "Arial", "font.size": 8, "axes.labelsize": 8.5,
                         "axes.titlesize": 9, "grid.color": "#e0e5e9", "grid.linewidth": .5,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": VERSION}):
        def export(fig, name):
            for extension in ["pdf", "svg", "png"]:
                metadata = {"CreationDate": None, "ModDate": None} if extension == "pdf" else (
                    {"Date": None} if extension == "svg" else {})
                fig.savefig(stage / "figures" / f"{name}.{extension}", dpi=450, metadata=metadata)
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.16, 4.1))
        for (_, algorithm, model), group in frame.groupby(CONFIG):
            ax.scatter(group[MEDIAN], group[F1], s=30, marker=marks[model], color=colors[algorithm],
                       edgecolor="white", linewidth=.4, zorder=3)
        ax.scatter(policies.frontier[MEDIAN], policies.frontier[F1], s=95, facecolor="none",
                   edgecolor="#243341", linewidth=.7, zorder=4)
        ax.scatter(lr[MEDIAN], lr[F1], marker="*", s=155, facecolor="#b62942", edgecolor="white", zorder=5)
        ax.scatter(historic[MEDIAN], historic[F1], marker="X", s=100, facecolor="#243341", edgecolor="white", zorder=5)
        ax.annotate("Original composite\nLR · FedAvg · α=0.5", xy=(lr[MEDIAN], lr[F1]),
                    xytext=(.017, .755), fontsize=8, arrowprops={"arrowstyle": "-", "color": "#65717c"})
        ax.annotate("Historical monitoring\nResMLP · FedProx · IID", xy=(historic[MEDIAN], historic[F1]),
                    xytext=(.033, .905), fontsize=8, arrowprops={"arrowstyle": "-", "color": "#65717c"})
        ax.set(xlabel="Model-only latency (ms, mean of seed medians)", ylabel="Monitoring IDA F1 (mean across seeds)",
               ylim=(.47, .95), xlim=(.009, .069))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y")
        handles = [Line2D([], [], marker="o", color=color, linestyle="none", label=name) for name, color in colors.items()]
        handles += [Line2D([], [], marker=mark, color="#65717c", linestyle="none", label=model.replace("_", "-"))
                    for model, mark in marks.items()]
        handles.append(Line2D([], [], marker="o", color="#243341", markerfacecolor="none",
                              linestyle="none", label="Pareto"))
        fig.legend(handles=handles, ncol=8, loc="lower center", frameon=False, fontsize=7.3,
                   columnspacing=.9, handletextpad=.3)
        fig.text(.5, .105, "36 configurations at exact coordinates; overlapping points are retained.",
                 ha="center", color="#65717c", fontsize=7.3)
        fig.subplots_adjust(left=.1, right=.98, top=.98, bottom=.25)
        export(fig, FIGURES[0])

        selected_ids = list(dict.fromkeys([data.original_winner, data.historical_winner,
                                           policies.runtime_alternative,
                                           *policies.tolerance_summary.recommended_configuration,
                                           *policies.frontier.head(5).configuration_id]))
        relevant = lookup.loc[selected_ids].sort_values("composite_score")
        fig, ax = plt.subplots(figsize=(7.16, max(3.2, .33 * len(relevant) + 1.0)), layout="constrained")
        left = np.zeros(len(relevant))
        labels = [caption(row) for _, row in relevant.iterrows()]
        for col, color, text in zip(original.COMPONENTS, ["#3274a1", "#e1974c", "#72a675"],
                                    ["Normalized F1 × 0.60", "Inference efficiency × 0.30", "Training efficiency × 0.10"]):
            values = relevant[col + "_contribution"]
            ax.barh(labels, values, left=left, color=color, label=text)
            left += values.to_numpy()
        ax.set(xlim=(0, 1), xlabel="Original composite score", title="Contributions under full-36 min–max normalization")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right", frameon=False, fontsize=7)
        export(fig, FIGURES[1])

        ranking_columns = ["original_composite_rank", "performance_first_rank",
                           "archived_balanced_rank", "archived_performance_oriented_rank",
                           "archived_website_latency_oriented_rank"]
        relevant = matrix.loc[matrix[ranking_columns].min(axis=1).le(5)].sort_values("performance_first_rank")
        values = relevant[ranking_columns].to_numpy()
        fig, ax = plt.subplots(figsize=(7.16, max(3.2, .29 * len(relevant) + 1)), layout="constrained")
        heat = ax.imshow(values, cmap="Blues_r", vmin=1, vmax=36, aspect="auto")
        ax.set_xticks(range(len(ranking_columns)), ["Composite", "Performance-first", "Balanced", "75/20/5", "Website latency"])
        ax.set_yticks(range(len(relevant)), [original.label(tuple(row[key] for key in CONFIG))
                                           for _, row in relevant.iterrows()])
        ax.set_title("Ranks for configurations reaching the top five in any listed policy", pad=10)
        ax.tick_params(length=0, labelsize=7.4)
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, str(int(value)), ha="center", va="center",
                    color="white" if heat.norm(value) < .5 else "#243341", fontsize=7.3)
        export(fig, FIGURES[2])

        tolerance = policies.tolerance_summary
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9), layout="constrained")
        counts = tolerance.drop_duplicates("absolute_f1_tolerance")
        positions = np.arange(len(TOLERANCES))
        axes[0].bar(positions, counts.eligible_configurations, color="#3274a1", width=.55)
        axes[0].set_xticks(positions, [f"{value:.2f}" for value in TOLERANCES])
        axes[0].set(xlabel="Absolute F1 tolerance", ylabel="Eligible configurations")
        axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
        for i, count in enumerate(counts.eligible_configurations):
            axes[0].text(i, count + .12, str(count), ha="center")
        axes[0].set_ylim(0, counts.eligible_configurations.max() + 1.3)
        for key, color, name in [(P95, "#b16539", "P95 preference"), (MEDIAN, "#3274a1", "Median preference")]:
            values = tolerance.loc[tolerance.latency_preference.eq(key)]
            axes[1].plot(positions, values.best_eligible_latency_ms, marker="o", color=color, label=name)
        axes[1].set_xticks(positions, [f"{value:.2f}" for value in TOLERANCES])
        axes[1].set(xlabel="Absolute F1 tolerance", ylabel="Best eligible latency (ms)")
        axes[1].legend(frameon=False, fontsize=7)
        for ax in axes:
            ax.grid(axis="y")
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        export(fig, FIGURES[3])


def verify_revision_manifest(folder):
    manifest = folder / "manifests/policy_revision_sha256_manifest.txt"
    entries = [line.split("  ", 1) for line in manifest.read_text(encoding="utf-8").splitlines()]
    actual = {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file() and path != manifest}
    check({name for _, name in entries} == actual and len(entries) == len(actual), "Inventaris revisi tidak lengkap")
    for checksum, name in entries:
        check(sha(folder / name) == checksum, f"Hash artefak revisi berbeda: {name}")


def finalize(stage, data, policies, recommendation):
    import importlib.metadata

    checks = [
        ("all_configurations", len(policies.complete) == 36 and policies.complete.configuration_id.nunique() == 36),
        ("all_seeds", len(data.master) == 108 and data.master.groupby(CONFIG).seed.nunique().eq(3).all()),
        ("f1_tolerances", set(policies.tolerance_summary.absolute_f1_tolerance) == set(TOLERANCES)
         and len(policies.tolerance_summary) == len(TOLERANCES) * 2),
        ("latency_budgets", len(policies.feasibility) == 36 * len(BUDGETS)
         and policies.feasibility.every_seed_p95_within_budget.all()),
        ("all_feasibility_scenarios", len(policies.scenario_summary) == len(BUDGETS) * 2 * len(RECALL_FLOORS) * 2 * 2),
        ("pareto", set(policies.frontier.configuration_id) == set(policies.complete.loc[
            policies.complete.pareto_status.eq("nondominated"), "configuration_id"])),
        ("old_composite", policies.complete.original_composite_rank.min() == 1
         and policies.complete.loc[policies.complete.original_composite_rank.eq(1), "configuration_id"].item() == data.original_winner),
        ("provisional_status", recommendation["approval_status"] == STATUS and recommendation["approved"] is False
         and recommendation["locked"] is False and recommendation["temporal_validation_ready"] is False),
        ("no_unapproved_lock", not (stage / "selection/revised_external_validation_lock_v2.json").exists()),
        ("deterministic_seed", all(item["checkpoint_seed"] == 42 and item["decision_threshold"] == 0.5
                                  and not item["locked"] for item in recommendation["conditional_candidates"])),
        ("figures", all((stage / "figures" / f"{name}.{extension}").is_file()
                        and (stage / "figures" / f"{name}.{extension}").stat().st_size > 0
                        for name, extension in product(FIGURES, ["pdf", "svg", "png"]))),
    ]
    pd.DataFrame(checks, columns=["check", "passed"]).to_csv(stage / "manifests/quality_assurance.csv", index=False)
    check(all(passed for _, passed in checks), f"QA gagal: {[name for name, passed in checks if not passed]}")
    contribution_cols = [name + "_contribution" for name in original.COMPONENTS]
    np.testing.assert_allclose(policies.complete[contribution_cols].sum(axis=1), policies.complete.composite_score,
                               rtol=0, atol=1e-12)
    for relative, checksum in data.protected.items():
        check(sha(ROOT / relative) == checksum, f"Input historis berubah saat revisi: {relative}")
    original_stats = data.frames["metrics/wilcoxon_results.csv"]
    reproduced_stats = pd.read_csv(stage / "metrics/archived_wilcoxon_summary.csv")
    pd.testing.assert_frame_equal(original_stats, reproduced_stats)
    write_json(stage / "manifests/reproducibility.json", {
        "notebook_path": NOTEBOOK,
        "notebook_source_sha256": original.source_hash(json_in(ROOT / NOTEBOOK)["cells"]),
        "script_path": Path(__file__).relative_to(ROOT).as_posix(), "script_sha256": sha(Path(__file__)),
        "preserved_input_files": len(data.protected),
        "source_manifest": "results_v2/deployment_selection/manifests/deployment_selection_sha256_manifest.txt",
        "source_manifest_sha256": data.protected[
            "results_v2/deployment_selection/manifests/deployment_selection_sha256_manifest.txt"],
        "new_training_runs": 0, "new_benchmark_calls": 0, "new_statistical_tests": 0,
        "packages": {name: importlib.metadata.version(name)
                     for name in ["torch", "numpy", "pandas", "matplotlib", "nbformat", "nbclient"]},
        "approval_status": STATUS, "approved": False,
    })
    manifest = stage / "manifests/policy_revision_sha256_manifest.txt"
    manifest.write_text("".join(f"{sha(path)}  {path.relative_to(stage).as_posix()}\n"
                                for path in sorted(stage.rglob("*")) if path.is_file() and path != manifest),
                        encoding="utf-8")
    verify_revision_manifest(stage)
    if OUT.exists():
        verify_revision_manifest(OUT)
        existing = {path.relative_to(OUT) for path in OUT.rglob("*") if path.is_file()}
        current = {path.relative_to(stage) for path in stage.rglob("*") if path.is_file()}
        check(existing == current, "Inventaris revisi yang sudah terbit berbeda; perlu versi analisis baru")
        files = [path for path in sorted(stage.rglob("*")) if path.is_file() and path != manifest]
        for path in [*files, manifest]:
            path.replace(OUT / path.relative_to(stage))
    else:
        stage.replace(OUT)
    verify_revision_manifest(OUT)
    return OUT / "reports/FINAL_POLICY_REVISION_REPORT.md"
