"""Notebook 04.e. Audit frozen V2 inputs, measure inference, and lock a candidate."""

import ast
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "results_v2"
OUT = V2 / "deployment_selection"
NOTEBOOK = "notebooks/04.e_Statistical_And_Deployment_Model_Selection_V2.ipynb"
NB03 = "notebooks/03_Federated_Training_V2.ipynb"
NB04 = "notebooks/04_Evaluation_V2.ipynb"
TRAIN_CODE = "results_v2/code/training_v2.py"
PREP = "data/processed/preprocessing"
PIPELINE = f"{PREP}/frozen_pipeline.json"
CONTRACT = f"{PREP}/feature_contract.json"
MONITOR = f"{PREP}/monitoring.npz"
MONITOR_RAW = "data/processed/monitoring_raw.csv"
PREP_MANIFEST = "results/reports/preprocessing/preprocessing_manifest.json"
TRAIN_METRICS = "results_v2/metrics/training"
TRAIN_LOCK = "results_v2/manifests/experiment_lock_v2.json"
TRAIN_PROTOCOL = "results_v2/configs/training_protocol_v2.json"
CHECKPOINTS = "results_v2/manifests/checkpoint_manifest_v2.json"
RUNS = "results_v2/manifests/run_manifest_v2.json"
HISTORICAL = "results_v2/evaluation/selection/model_selection_v2.json"
EVAL_REPORT = "results_v2/evaluation/reports/FINAL_EVALUATION_V2_REPORT.md"
STYLE = "results_v2/evaluation/handoff/visualization_style_contract.json"
ARCHITECTURES = "results_v2/reports/local_model_architectures.csv"
EXPERIMENT = "results_v2/reports/experimental_configuration_v2.json"
ENVIRONMENT = "results_v2/reports/environment_v2.json"
CONFIG = ["scenario", "algorithm", "model"]
KEY = ["run_id", *CONFIG, "seed"]
MODELS = {"LR": "LogisticRegression", "MLP": "MLP",
          "MLP_LN": "MLPLayerNorm", "ResMLP": "ResidualMLP"}
ALGORITHMS = ["FedAvg", "FedProx", "FedNova"]
SCENARIOS = ["iid", "noniid_alpha_0p5", "noniid_alpha_0p1"]
SEEDS = [42, 123, 456]
ROUND, THRESHOLD = 100, 0.5
MONITORING = [f"monitoring_{metric}" for metric in (
    "f1", "precision", "recall", "specificity", "roc_auc", "average_precision", "mcc", "log_loss")]
CONFUSION = ["tp", "fp", "fn", "tn"]
TRAIN = "train_runtime_seconds"
LAT = "inference_latency_median_ms"
F1 = "monitoring_f1_mean"
RECALL = "monitoring_recall_mean"
DECISION_COLUMNS = [F1, LAT + "_mean", TRAIN + "_mean"]
WEIGHTS = {"primary": [0.60, 0.30, 0.10], "balanced": [0.50, 0.30, 0.20],
           "performance_oriented": [0.75, 0.20, 0.05], "website_latency_oriented": [0.50, 0.45, 0.05]}
RECALL_FLOORS = [0.75, 0.875, 1.0]
CONTRASTS = [
    ("A", ("iid", "FedAvg", "ResMLP"), ("iid", "FedProx", "ResMLP"),
     "Membandingkan agregasi pada partisi IID untuk ResMLP."),
    ("B", ("noniid_alpha_0p1", "FedAvg", "MLP_LN"), ("noniid_alpha_0p1", "FedNova", "MLP_LN"),
     "Membandingkan agregasi pada heterogenitas tertinggi untuk MLP-LN."),
    ("C", ("iid", "FedAvg", "MLP"), ("iid", "FedAvg", "ResMLP"),
     "Membandingkan kapasitas arsitektur nonlinear pada protokol FedAvg IID."),
]
BLOCKS, CALLS, WARMUP, ORDER_SEED = 8, 150, 50, 4105
TIMING_SCOPE = (
    "Measured per-run runtime for 100 FL rounds. Timer dimulai setelah inisialisasi model "
    "dan hash state awal. Cakupan meliputi pelatihan klien berurutan, agregasi server, "
    "evaluasi monitoring, pencatatan per round, validasi riwayat, serialisasi checkpoint "
    "dan log, serta hashing keduanya. Setup notebook, penulisan receipt, dan validasi "
    "reload sesudah receipt berada di luar timer."
)
CLINICAL = (
    "Prototipe skrining penelitian. Indikasi skrining memerlukan pemeriksaan profesional."
)
HISTORY = (
    "Fixed internal test pernah dibuka pada V1. Kohort temporal NHANES juga telah "
    "diperiksa pada V1. Evaluasi temporal berikutnya bersifat eksploratif."
)
SCIPY_REF = "https://docs.scipy.org/doc/scipy-1.11.4/reference/generated/scipy.stats.wilcoxon.html"
TORCH_REF = "https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def json_in(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_out(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def report(stage, name, title, body):
    (stage / "reports" / f"{name}.md").write_text(f"# {title}\n\n{body.strip()}\n", encoding="utf-8")


def source_hash(cells):
    content = [{"cell_type": cell["cell_type"], "source": "".join(cell["source"])} for cell in cells]
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def fixed_threads():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def frozen_functions(cells, identity):
    """Extract only the audited definitions used for validation and inference."""
    check(source_hash(cells) == identity["notebook_source_sha256"], "Hash sumber Notebook 03 berbeda")
    wanted = set(MODELS.values()) | {"state_hash", "monitoring_metrics", "require"}
    definitions = {}
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and any(f"{name}(" in source for name in wanted):
            for node in ast.parse(source).body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted:
                    check(node.name not in definitions, f"Definisi ganda di Notebook 03: {node.name}")
                    definitions[node.name] = node
    check(set(definitions) == wanted, f"Definisi Notebook 03 hilang: {wanted - definitions.keys()}")
    import math
    from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score

    scope = dict(torch=torch, nn=nn, np=np, math=math, hashlib=hashlib,
                 CFG=identity["config"], average_precision_score=average_precision_score,
                 brier_score_loss=brier_score_loss, confusion_matrix=confusion_matrix, roc_auc_score=roc_auc_score)
    exec(compile(ast.Module(body=list(definitions.values()), type_ignores=[]), NB03, "exec"), scope)
    return scope


def preprocess_row(row, columns, mean, scale, sex_map):
    data = row.copy()
    data[columns] = (data[columns] - mean) / scale
    data[1] = sex_map[data[1]]
    return torch.from_numpy(data.astype(np.float32).reshape(1, 8))


def monitoring_data(pipeline):
    features = pipeline["feature_order"]
    columns = [features.index(feature) for feature in pipeline["numeric_features"]]
    mean, scale = np.array(pipeline["mean"]), np.array(pipeline["scale"])
    mapping = {int(raw): encoded for raw, encoded in pipeline["sex_mapping"].items()}
    check(mean.shape == scale.shape == (7,) and np.isfinite([mean, scale]).all()
          and (scale > 0).all(), "Parameter scaler beku tidak valid")
    with np.load(ROOT / MONITOR, allow_pickle=False) as file:
        x, y, ids = (file[key] for key in ("X", "y", "SEQN"))
    check(x.shape == (140, 8) and x.dtype == np.float32 and np.isfinite(x).all(), "Tensor monitoring tidak valid")
    check(y.shape == (140,) and y.dtype == np.int64 and set(y) == {0, 1} and y.sum() == 8,
          "Label monitoring tidak valid")
    frame = pd.read_csv(ROOT / MONITOR_RAW, usecols=[*features, "SEQN", "IDA"])
    np.testing.assert_array_equal(frame.SEQN, ids)
    np.testing.assert_array_equal(frame.IDA, y)
    check(len(np.unique(ids)) == 140, "ID monitoring duplikat")
    raw = frame[features].to_numpy(np.float64)
    args = (columns, mean, scale, mapping)
    rebuilt = torch.cat([preprocess_row(row, *args) for row in raw]).numpy()
    np.testing.assert_array_equal(rebuilt, x)
    return {"X": torch.from_numpy(x), "y": torch.from_numpy(y.astype(np.float32))}, raw, args


def run_index(frame, expected, label):
    indexed = frame.set_index(KEY, verify_integrity=True).sort_index()
    check(indexed.index.equals(expected), f"{label}: daftar kunci konfigurasi/seed berbeda")
    return indexed


def read_training(identity):
    expected = pd.MultiIndex.from_tuples(
        [(f"{model}_{algorithm}_{scenario}_seed{seed}", scenario, algorithm, model, seed)
         for scenario, algorithm, model, seed in product(SCENARIOS, ALGORITHMS, MODELS, SEEDS)], names=KEY
    ).sort_values()
    final = run_index(pd.read_csv(ROOT / TRAIN_METRICS / "round100_per_seed_v2.csv"), expected, "Per-seed")
    history = pd.read_csv(ROOT / TRAIN_METRICS / "all_rounds_v2.csv")
    counts = history.groupby(KEY)["round"].agg(["size", "nunique", "min", "max"]).sort_index()
    check(counts.index.equals(expected) and (counts == [ROUND, ROUND, 1, ROUND]).all().all(),
          "Riwayat round tidak lengkap")
    last = run_index(history.loc[history["round"].eq(ROUND)], expected, "Riwayat round 100")
    pd.testing.assert_frame_equal(final, last, check_dtype=False)
    check(final["round"].eq(ROUND).all(), "Sumber monitoring berisi round selain 100")
    archive = pd.read_csv(ROOT / TRAIN_METRICS / "round100_summary_v2.csv").set_index(CONFIG).sort_index()
    grouped = final.groupby(level=CONFIG)[MONITORING]
    check(archive.index.equals(grouped.size().index) and archive.n_seeds.eq(len(SEEDS)).all(),
          "Ringkasan round 100 tidak lengkap")
    for suffix, frame in (("mean", grouped.mean()), ("sd", grouped.std()), ("n_defined", grouped.count())):
        np.testing.assert_allclose(frame, archive[[f"{col}_{suffix}" for col in MONITORING]],
                                   rtol=1e-10, atol=1e-12, equal_nan=True)

    manifest = json_in(ROOT / RUNS)
    checkpoint_manifest = json_in(ROOT / CHECKPOINTS)
    check(manifest["status"] == "COMPLETE" and manifest["completed_runs"] == manifest["planned_runs"] == len(expected)
          and manifest["failed_runs"] == 0 and manifest["experiment_identity"] == identity,
          "Manifest run V2 belum lengkap atau identitas berbeda")
    check(checkpoint_manifest["status"] == "PASS", "Manifest checkpoint V2 gagal")
    recorded = run_index(pd.DataFrame(manifest["runs"]), expected, "Manifest run")
    runtime = run_index(pd.read_csv(ROOT / TRAIN_METRICS / "training_runtime_v2.csv"), expected, "Runtime")
    checkpoints = run_index(pd.DataFrame(checkpoint_manifest["checkpoints"]), expected, "Manifest checkpoint")
    pd.testing.assert_frame_equal(runtime, recorded[runtime.columns], check_dtype=False)
    check(runtime.status.eq("COMPLETE").all() and runtime.rounds.eq(ROUND).all(), "Run runtime tidak lengkap")
    check(np.isfinite(runtime.run_runtime_seconds).all() and runtime.run_runtime_seconds.gt(0).all(),
          "Runtime nonfinite atau tidak positif")
    for col in ["experiment_identity", "final_round", "state_sha256", "checkpoint_sha256", "log_sha256"]:
        pd.testing.assert_series_equal(runtime[col], checkpoints[col], check_dtype=False)
    check(runtime.experiment_identity.eq(identity).all() and runtime.final_round.eq(ROUND).all()
          and np.array_equal(runtime.state_sha256, final.global_model_state_hash)
          and np.array_equal(runtime.initial_state_sha256, final.initial_state_sha256),
          "Identitas eksperimen, round, atau hash state tidak cocok")
    physical = {p.relative_to(ROOT).as_posix() for p in (V2 / "checkpoints/training").glob("*.pt")}
    check(set(checkpoints.path) == physical and checkpoints.path.nunique() == len(expected),
          f"Inventaris checkpoint berbeda. Hilang: {set(checkpoints.path) - physical}. Ekstra: {physical - set(checkpoints.path)}")
    master = final[[*MONITORING, *CONFUSION, "round", "undefined_metric_reason"]].copy()
    master[TRAIN] = runtime.run_runtime_seconds
    master["train_runtime_per_round_seconds"] = master[TRAIN] / ROUND
    master["checkpoint_id"] = checkpoints.index.get_level_values("run_id")
    master["checkpoint_path"] = checkpoints.path
    master["checkpoint_sha256"] = checkpoints.checkpoint_sha256
    master["state_sha256"] = checkpoints.state_sha256
    return master.reset_index()


@dataclass
class Audit:
    identity: dict
    master: pd.DataFrame
    hashes: dict
    historical: dict
    training_environment: dict
    verified: pd.DataFrame


def audit_inputs(stage):
    fixed_threads()
    artifacts = [
        NB03, NB04, TRAIN_CODE, PIPELINE, CONTRACT, MONITOR, MONITOR_RAW, PREP_MANIFEST, TRAIN_LOCK,
        TRAIN_PROTOCOL, CHECKPOINTS, RUNS, HISTORICAL, ARCHITECTURES, EXPERIMENT, ENVIRONMENT, STYLE,
        *[f"{TRAIN_METRICS}/{name}_v2.csv" for name in
          ("round100_per_seed", "round100_summary", "training_runtime", "all_rounds")],
    ]
    missing = [path for path in [*artifacts, EVAL_REPORT] if not (ROOT / path).is_file()]
    check(not missing, f"Artefak kritis hilang: {missing}")
    hashes = {path: sha(ROOT / path) for path in artifacts}
    identity = json_in(ROOT / TRAIN_LOCK)
    config = identity["config"]
    experiment = json_in(ROOT / EXPERIMENT)
    check(hashes[TRAIN_CODE] == identity["implementation_sha256"], "Hash implementasi Notebook 03 berbeda")
    check(config == json_in(ROOT / TRAIN_PROTOCOL)
          and all(experiment[k] == v for k, v in config.items())
          and config["rounds"] == ROUND and config["threshold"] == THRESHOLD
          and config["training_seeds"] == SEEDS
          and config["device"] == "cpu" and config["torch_threads"] == config["torch_interop_threads"] == 1,
          "Protokol training V2 berbeda")
    frozen_hashes = json_in(ROOT / PREP_MANIFEST)["output_sha256"]
    for path in (PIPELINE, CONTRACT, MONITOR):
        check(hashes[path] == identity["inputs"][path] == frozen_hashes[path], f"Hash frozen input berbeda: {path}")
    check(hashes[PREP_MANIFEST] == identity["inputs"][PREP_MANIFEST], "Hash manifest preprocessing berbeda")
    pipeline, contract = json_in(ROOT / PIPELINE), json_in(ROOT / CONTRACT)
    features = pipeline["feature_order"]
    check(len(features) == len(set(features)) == 8 and features[1] == "RIAGENDR"
          and not set(features) & set(contract["forbidden"]) and features == experiment["feature_order"]
          and all(pipeline[k] == contract[k] for k in ("feature_order", "numeric_features", "sex_mapping"))
          and pipeline["sex_mapping"] == {"1": 0, "2": 1} and contract["target"]["1"] == "IDA"
          and pipeline["fit_scope"] == "fixed training only" and pipeline["training_sample_n"] == 1260
          and pipeline["model_dtype"] == "float32" and not any(pipeline[k] for k in ("imputation", "clipping", "resampling")),
          "Kontrak fitur, label, atau scaler berbeda")
    samples, _, _ = monitoring_data(pipeline)
    functions = frozen_functions(json_in(ROOT / NB03)["cells"], identity)
    master = read_training(identity["experiment_identity"])
    specs = pd.read_csv(ROOT / ARCHITECTURES).set_index("model", verify_integrity=True)
    check(set(specs.index) == set(MODELS) and specs.input_dimensionality.eq(8).all()
          and specs.parameter_count.to_dict() == experiment["parameter_counts"], "Metadata arsitektur berbeda")
    verified = []
    for row in master.to_dict("records"):
        path = row["checkpoint_path"]
        receipt = {"run_id": row["run_id"], "checkpoint_path": path, "checkpoint_status": "PASS",
                   "reason": "", "parameter_count": int(specs.loc[row["model"], "parameter_count"])}
        try:
            check(sha(ROOT / path) == row["checkpoint_sha256"], "Hash file checkpoint berbeda")
            cp = torch.load(ROOT / path, map_location="cpu", weights_only=True)
            for key in [*KEY, "state_sha256", "parameter_count", "feature_order", "configuration",
                        "experiment_identity", "final_round", "architecture_identifier",
                        "feature_contract_reference", "frozen_preprocessing_reference", "input_sha256"]:
                expected = {**row, **receipt, "feature_order": features, "configuration": config,
                            "experiment_identity": identity["experiment_identity"], "final_round": ROUND,
                            "architecture_identifier": row["model"], "feature_contract_reference": CONTRACT,
                            "frozen_preprocessing_reference": PIPELINE, "input_sha256": identity["inputs"]}[key]
                check(cp[key] == expected, f"Metadata berbeda: {key}")
            check(cp["checkpoint_hash"] == functions["state_hash"](cp["state_dict"]) == row["state_sha256"],
                  "Hash state tensor berbeda")
            check(all(t.dtype == torch.float32 and t.device.type == "cpu" and torch.isfinite(t).all()
                      for t in cp["state_dict"].values()), "State model nonfinite atau bukan float32 CPU")
            model = functions[MODELS[row["model"]]]().cpu().eval()
            check(sum(p.numel() for p in model.parameters()) == receipt["parameter_count"], "Jumlah parameter berbeda")
            model.load_state_dict(cp["state_dict"], strict=True)
            with torch.inference_mode():
                inputs = samples["X"][:1]
                logits = model(inputs)
                probability = logits.sigmoid()
                check(inputs.shape == (1, 8) and logits.shape == (1,) and torch.isfinite(logits).all()
                      and ((0 <= probability) & (probability <= 1)).all(), "Output batch 1 tidak valid")
            metrics, scores = functions["monitoring_metrics"](model, samples)
            expected_scores = cp["monitoring_scores"].numpy()
            np.testing.assert_allclose(scores, expected_scores, rtol=0, atol=5e-7)
            np.testing.assert_array_equal(scores >= THRESHOLD, expected_scores >= THRESHOLD)
            receipt["max_abs_monitoring_probability_delta"] = float(np.max(np.abs(scores - expected_scores)))
            for key in [*MONITORING, *CONFUSION]:
                if key == "monitoring_log_loss":
                    tolerance = 5e-7
                else:
                    tolerance = 1e-12
                np.testing.assert_allclose(metrics[key], row[key], rtol=0, atol=tolerance, equal_nan=True, err_msg=key)
                value = cp["final_monitoring_metrics"][key]
                np.testing.assert_allclose(np.nan if value is None else value, row[key],
                                           rtol=0, atol=1e-12, equal_nan=True, err_msg=key)
            hashes[path] = row["checkpoint_sha256"]
        except Exception as error:
            receipt.update(checkpoint_status="INVALID", reason=str(error))
        verified.append(receipt)
    verified = pd.DataFrame(verified)
    verified.to_csv(stage / "metrics/checkpoint_audit.csv", index=False)
    invalid = verified.loc[verified.checkpoint_status.ne("PASS"), ["run_id", "reason"]]
    check(invalid.empty, f"Checkpoint invalid:\n{invalid.to_string(index=False)}")
    master = master.merge(verified.drop(columns=["checkpoint_path", "reason"]), on="run_id", validate="one_to_one")
    check(master[MONITORING].notna().all().loc[["monitoring_f1", "monitoring_recall"]].all(),
          "F1 atau recall yang diperlukan untuk seleksi tidak lengkap")
    historical = json_in(ROOT / HISTORICAL)
    check(historical["training_experiment_identity"] == identity["experiment_identity"]
          and historical["selection_rule"]["round"] == ROUND
          and historical["selection_rule"]["threshold"] == THRESHOLD, "Seleksi historis berbeda eksperimen")
    env = json_in(ROOT / ENVIRONMENT)
    check(all(env[k] == experiment["environment"][k] for k in ("device", "software", "platform",
          "torch_threads", "torch_interop_threads")), "Metadata hardware training tidak konsisten")
    report(stage, "INPUT_AND_CHECKPOINT_AUDIT", "Audit input dan checkpoint", f"""
**PASS.** 36 konfigurasi × 3 seed. Sebanyak 108 checkpoint, 108 metrik round 100 dan 10.800 baris
riwayat cocok melalui run ID, skenario, algoritma, model dan seed. Ringkasan arsip direkonsiliasi
dengan data per seed. SHA-256 file dan hash state checkpoint cocok dengan manifest, runtime dan
riwayat round 100. Strict reload dan evaluasi monitoring berhasil untuk 108 checkpoint.

Transformasi ulang 140 baris monitoring memakai scaler beku dan menghasilkan tensor float32 identik.
Delapan IDA dipertahankan. Replay memeriksa probabilitas dengan toleransi absolut 5e-7, label identik
pada threshold 0,50, dan metrik arsip per run. Selisih probabilitas maksimum teramati
{verified.max_abs_monitoring_probability_delta.max():.3g}. Sumber arsitektur dan metrik diambil dari
definisi Notebook 03 yang hash sumbernya cocok dengan experiment lock.

Laporan historis Notebook 04 diverifikasi keberadaannya. Berkas Notebook 04 diproteksi melalui
checksum tanpa mengurai isinya. Hanya artefak seleksi historis berbasis monitoring dibaca untuk
mencatat keputusan sebelumnya. Kode 04.e memakai daftar jalur input tetap dan tidak memuat dataset
atau metrik fixed test maupun external test.
""")
    return Audit(identity, master, hashes, historical, env, verified)


def cpu_name():
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def create_stage(folder):
    stage = Path(folder) / OUT.name
    for subfolder in ["configs", "metrics", "tables", "figures", "selection", "reports", "manifests"]:
        (stage / subfolder).mkdir(parents=True)
    json_out(stage / "configs/deployment_selection_protocol.json", {
        "version": "04.e-v2", "source": "Frozen V2 round-100 monitoring; 108 runs and 36 configurations",
        "threshold": THRESHOLD, "positive_class": 1, "seeds": SEEDS, "round": ROUND,
        "training_runtime_scope": TIMING_SCOPE, "deployment_seed": 42,
        "held_out_datasets_used": [], "checkpoint_failure_policy": "BLOCKED if any candidate cannot be verified",
    })
    json_out(stage / "configs/composite_scoring_policy.json", {
        "columns_in_weight_order": DECISION_COLUMNS, "direction": ["max", "min", "min"],
        "weights": WEIGHTS, "provenance": "Exploratory policies defined after V2 and before scoring 04.e",
        "zero_range_score": 0.5, "tie_break": ["mean monitoring recall descending", "mean monitoring F1 descending",
                                               "mean seed median latency ascending", "mean run time ascending",
                                               "scenario, algorithm, model ascending"],
        "normalization_pool": "All 36 configurations; fixed scores reused when applying recall floors",
        "exploratory_mean_recall_floors": RECALL_FLOORS,
        "local_weight_sensitivity": "Each of six directed transfers of 0.05 between two primary weights",
    })
    json_out(stage / "configs/wilcoxon_contrasts.json", {
        "contrast_provenance": "Exploratory V2-informed contrasts fixed before testing in 04.e",
        "contrasts": [{"contrast": code, "A": dict(zip(CONFIG, a)), "B": dict(zip(CONFIG, b)), "motivation": why}
                      for code, a, b, why in CONTRASTS],
        "alternative": "two-sided", "null": "Pairwise differences symmetric about zero", "alpha": 0.05,
        "family": "Three planned contrasts within each endpoint. Untestable rows reserve a Holm slot.",
        "difference_rounding_decimals": 12, "zeros": "Wilcox: drop zeros; all zero is untestable",
        "ties": "Midranks; exhaustively enumerate sign assignments for tied nonzero magnitudes",
        "units": {"f1": "seed", "training_runtime": "seed", "inference_latency": "process session"},
    })
    json_out(stage / "configs/benchmark_protocol.json", {
        "device": "CPU", "threads": 1, "interop_threads": 1, "cpu_affinity": "One common logical processor",
        "batch_size": 1, "features": 8, "dtype": "float32", "mode": "eval and inference_mode",
        "sessions": BLOCKS, "timed_calls_per_checkpoint_per_session": CALLS, "warmup_per_session": WARMUP,
        "process_strategy": "Fresh sequential processes on one host, no concurrent benchmark workers",
        "order_seed": ORDER_SEED, "input": "Same first row of frozen monitoring for all runs and sessions",
        "timer": "perf_counter_ns; individually timed calls; report timer baseline without subtracting",
        "model_only": "Eager PyTorch CPU forward plus sigmoid with prebuilt tensor and loaded model",
        "preprocessing_only": "Numeric raw row to encoded, scaled float32 CPU tensor",
        "reference": TORCH_REF,
    })
    return stage


def timed_calls(action):
    for _ in range(WARMUP):
        action()
    values = np.empty(CALLS, dtype=np.int64)
    timer = time.perf_counter_ns
    for i in range(CALLS):
        start = timer()
        action()
        elapsed = timer() - start
        values[i] = elapsed
    return values / 1_000_000


def benchmark_worker(block, core, folder):
    process = psutil.Process()
    process.cpu_affinity([core])
    fixed_threads()
    identity = json_in(ROOT / TRAIN_LOCK)
    frozen = frozen_functions(json_in(ROOT / NB03)["cells"], identity)
    samples, raw, prep_args = monitoring_data(json_in(ROOT / PIPELINE))
    inputs = samples["X"][:1]
    checkpoints = sorted(json_in(ROOT / CHECKPOINTS)["checkpoints"], key=lambda row: row["run_id"])
    random.Random(ORDER_SEED + block).shuffle(checkpoints)
    started = datetime.now(timezone.utc).isoformat()
    before = psutil.cpu_percent(interval=0.2, percpu=True)[core]
    rows = []
    with torch.inference_mode():
        for position, row in enumerate(checkpoints, 1):
            path = ROOT / row["path"]
            check(sha(path) == row["checkpoint_sha256"], f"Checkpoint berubah sebelum benchmark: {path}")
            cp = torch.load(path, map_location="cpu", weights_only=True)
            model = frozen[MODELS[row["model"]]]().cpu().eval()
            model.load_state_dict(cp["state_dict"], strict=True)
            latencies = timed_calls(lambda: model(inputs).sigmoid())
            rows.extend((block, position, row["run_id"], call, latency)
                        for call, latency in enumerate(latencies, 1))
        overhead = timed_calls(lambda: None)
        preprocessing = timed_calls(lambda: preprocess_row(raw[0], *prep_args))
    after = psutil.cpu_percent(interval=0.2, percpu=True)[core]
    pd.DataFrame(rows, columns=["block", "order_position", "run_id", "invocation", "latency_ms"]).to_csv(
        folder / f"calls_{block}.csv", index=False, float_format="%.6f")
    pd.DataFrame({"block": block, "invocation": np.arange(1, CALLS + 1),
                  "preprocessing_ms": preprocessing, "timer_noop_ms": overhead}).to_csv(
        folder / f"prep_{block}.csv", index=False, float_format="%.6f")
    json_out(folder / f"session_{block}.json", {
        "block": block, "pid": process.pid, "start_utc": started, "end_utc": datetime.now(timezone.utc).isoformat(),
        "cpu": cpu_name(), "platform": platform.platform(), "processor_affinity": process.cpu_affinity(),
        "cpu_load_before_pct": before, "cpu_load_after_pct": after,
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "timer_resolution_ns": round(time.get_clock_info("perf_counter").resolution * 1e9, 4),
    })


@dataclass
class Benchmark:
    master: pd.DataFrame
    block_configs: pd.DataFrame
    summary: pd.DataFrame
    preprocessing: pd.DataFrame
    sessions: list


def run_benchmark(stage, audit):
    files = ["metrics/inference_benchmark_raw.csv", "metrics/preprocessing_benchmark_raw.csv",
             "manifests/benchmark_sessions.json"]
    if (OUT / "selection/external_validation_lock_v2.json").is_file():
        verify_output_manifest(OUT)
        print("Mengulang analisis dari pengukuran yang telah dikunci.")
        for name in files:
            (stage / name).write_bytes((OUT / name).read_bytes())
    else:
        core = psutil.Process().cpu_affinity()[-1]
        env = {**os.environ, **dict.fromkeys(["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                            "NUMEXPR_NUM_THREADS"], "1")}
        with tempfile.TemporaryDirectory(dir=stage) as scratch:
            folder = Path(scratch)
            for block in range(1, BLOCKS + 1):
                subprocess.run([sys.executable, str(Path(__file__)), "--benchmark-worker", str(block),
                                str(core), str(folder)], env=env, cwd=ROOT, check=True, timeout=180)
                print(f"Sesi {block}/{BLOCKS} selesai.", flush=True)
            for prefix, output in zip(("calls", "prep"), files[:2]):
                pd.concat([pd.read_csv(folder / f"{prefix}_{block}.csv") for block in range(1, BLOCKS + 1)],
                          ignore_index=True).to_csv(stage / output, index=False, float_format="%.6f")
            json_out(stage / files[2], [json_in(folder / f"session_{block}.json") for block in range(1, BLOCKS + 1)])

    raw, prep = (pd.read_csv(stage / name) for name in files[:2])
    sessions = json_in(stage / files[2])
    check([record["block"] for record in sessions] == list(range(1, BLOCKS + 1)), "Sesi benchmark tidak lengkap")
    environment_fields = ["cpu", "platform", "processor_affinity", "python", "torch", "numpy"]
    check(all(all(record[field] == sessions[0][field] for field in environment_fields)
              and record["torch_threads"] == record["torch_interop_threads"] == 1 for record in sessions),
          "Lingkungan benchmark tidak konsisten")
    check(all(a["end_utc"] <= b["start_utc"] for a, b in zip(sessions, sessions[1:])), "Sesi benchmark tumpang tindih")
    runs = sorted(audit.master.run_id)
    expected = pd.MultiIndex.from_product([range(1, BLOCKS + 1), runs, range(1, CALLS + 1)],
                                         names=["block", "run_id", "invocation"])
    check(raw.set_index(expected.names, verify_integrity=True).sort_index().index.equals(expected)
          and np.isfinite(raw.latency_ms).all() and raw.latency_ms.gt(0).all(), "Pengukuran inference tidak lengkap")
    for block, measured in raw.groupby("block"):
        order = runs.copy()
        random.Random(ORDER_SEED + int(block)).shuffle(order)
        order_audit = measured[["run_id", "order_position"]].drop_duplicates().sort_values("order_position")
        check(order_audit.run_id.tolist() == order and order_audit.order_position.tolist() == list(range(1, 109)),
              f"Urutan sesi {block} berbeda dari protokol")
    check(len(prep) == BLOCKS * CALLS and not prep.duplicated(["block", "invocation"]).any()
          and np.isfinite(prep[["preprocessing_ms", "timer_noop_ms"]]).all().all()
          and prep.preprocessing_ms.gt(0).all() and prep.timer_noop_ms.ge(0).all(),
          "Pengukuran preprocessing/timer tidak lengkap")
    by_run = raw.groupby("run_id").latency_ms
    per_checkpoint = by_run.agg(**{LAT: "median", "inference_latency_mean_ms": "mean",
                                  "benchmark_repetitions": "size"})
    per_checkpoint["inference_latency_p95_ms"] = by_run.quantile(0.95)
    per_checkpoint["benchmark_hardware"] = sessions[0]["cpu"]
    per_checkpoint["benchmark_status"] = "PASS"
    by_block = raw.groupby(["run_id", "block"]).latency_ms.agg(
        block_median_ms="median", block_mean_ms="mean", block_p95_ms=lambda x: x.quantile(0.95)).reset_index()
    by_block = by_block.merge(audit.master[KEY], on="run_id", validate="many_to_one")
    block_counts = by_block.groupby([*CONFIG, "block"]).size()
    check(len(block_counts) == 36 * BLOCKS and block_counts.eq(len(SEEDS)).all(),
          "Median per block tidak memiliki ketiga checkpoint")
    by_block.to_csv(stage / "metrics/inference_benchmark_per_checkpoint_block.csv", index=False)
    spread = by_block.groupby("run_id").block_median_ms.agg(
        block_median_sd_ms="std", block_median_min_ms="min", block_median_max_ms="max")
    per_checkpoint = per_checkpoint.join(spread)
    per_checkpoint.to_csv(stage / "metrics/inference_benchmark_per_checkpoint.csv")
    block_configs = by_block.groupby([*CONFIG, "block"], as_index=False).agg(
        block_latency_ms=("block_median_ms", "mean"), n_seeds=("seed", "size"))
    block_configs["latency_rank_within_block"] = block_configs.groupby("block").block_latency_ms.rank(method="min")
    block_configs.to_csv(stage / "metrics/inference_benchmark_per_configuration_block.csv", index=False)
    master = audit.master.merge(per_checkpoint, on="run_id", validate="one_to_one")
    latency_columns = [LAT, "inference_latency_p95_ms", "inference_latency_mean_ms"]
    grouped = master.groupby(CONFIG)[latency_columns]
    summary = grouped.agg(["mean", "std", "count"])
    summary.columns = [f"{col}_{'sd' if stat == 'std' else 'n_valid' if stat == 'count' else stat}"
                       for col, stat in summary.columns]
    blocks = block_configs.groupby(CONFIG).agg(
        config_block_latency_sd_ms=("block_latency_ms", "std"),
        latency_rank_min=("latency_rank_within_block", "min"),
        latency_rank_max=("latency_rank_within_block", "max"))
    summary = summary.join(blocks)
    summary.to_csv(stage / "metrics/inference_benchmark_per_configuration.csv")
    baseline = prep.timer_noop_ms.median()
    fastest = float(per_checkpoint[LAT].min())
    check(baseline < 0.1 * fastest, "Overhead timer median melebihi 10% dari latency checkpoint tercepat")
    report(stage, "INFERENCE_BENCHMARK_AUDIT", "Audit benchmark inferensi", f"""
**PASS.** {len(raw):,} panggilan terukur pada {len(per_checkpoint)} checkpoint. Delapan sesi berupa
proses baru yang berurutan dengan urutan checkpoint diacak memakai seed tetap. Setiap checkpoint
mendapat {WARMUP} warm-up dan {CALLS} pengukuran per sesi pada CPU {sessions[0]['cpu']}, logical core
{sessions[0]['processor_affinity'][0]}, {sessions[0]['platform']}, PyTorch {sessions[0]['torch']}.
Batch (1, 8) float32 identik dan dibuat sebelum timer. Model sudah dimuat, memakai eval dan
inference_mode. Timer mencakup forward eager dan sigmoid.

Resolusi timer yang dilaporkan sistem {sessions[0]['timer_resolution_ns']:g} ns. Median timer
dengan no-op {baseline:.6f} ms atau {baseline / fastest:.2%} dari median checkpoint tercepat.
Overhead pemanggilan Python dan timer dipertahankan dalam latency mentah. P95 mengukur sebaran
panggilan dalam satu checkpoint lintas sesi. SD antar-seed dihitung dari ringkasan tiap checkpoint.
SD antar-sesi dihitung dari rerata tiga median seed per sesi. Load sistem pada core benchmark
dicatat sebelum dan sesudah tiap sesi. Penjadwalan OS dan drift antarproses tetap mungkin.

Preprocessing numerik dan konversi tensor memiliki median {prep.preprocessing_ms.median():.6f} ms
dan P95 {prep.preprocessing_ms.quantile(.95):.6f} ms. Input form, parsing, serialisasi HTTP,
startup, pemuatan checkpoint dan rendering berada di luar pengukuran.
Latensi gabungan preprocessing dan forward dalam satu timer belum diukur.

[Panduan benchmark PyTorch]({TORCH_REF})
""")
    return Benchmark(master, block_configs, summary, prep, sessions)


def summarize(stage, benchmark):
    master = benchmark.master
    master.to_csv(stage / "metrics/complete_108_run_comparison.csv", index=False)
    columns = [*MONITORING, TRAIN, "train_runtime_per_round_seconds"]
    grouped = master.groupby(CONFIG)[columns]
    summary = grouped.agg(["mean", "std", "count"])
    summary.columns = [f"{col}_{'sd' if stat == 'std' else 'count' if stat == 'count' else stat}"
                       for col, stat in summary.columns]
    summary = summary.rename(columns={f"{c}_count": f"{c}_n_valid" for c in columns})
    summary = summary.join(benchmark.summary)
    by_config = master.groupby(CONFIG)
    summary["n_seeds"] = by_config.seed.size()
    summary["parameter_count"] = by_config.parameter_count.first()
    summary[f"{TRAIN}_min"] = by_config[TRAIN].min()
    summary[f"{TRAIN}_max"] = by_config[TRAIN].max()
    check(len(summary) == 36 and len(master) == 108 and summary.n_seeds.eq(3).all()
          and by_config.parameter_count.nunique().eq(1).all(), "Ringkasan bukan 36 konfigurasi lengkap")
    check(np.isfinite(summary[[*DECISION_COLUMNS, RECALL]]).all().all(), "Kriteria keputusan nonfinite")
    summary.to_csv(stage / "metrics/complete_36_configuration_summary.csv")
    slices = []
    for factor in ("model", "algorithm", "scenario"):
        frame = master.groupby(factor)[TRAIN].agg(
            n_runs="size", mean_seconds="mean", sample_sd_seconds="std", min_seconds="min", max_seconds="max")
        frame = frame.rename_axis("level").reset_index().assign(factor=factor)
        frame["mean_seconds_per_round"] = frame.mean_seconds / ROUND
        slices.append(frame)
    pd.concat(slices).to_csv(stage / "metrics/training_runtime_by_factor.csv", index=False)
    return summary.reset_index()


def label(config):
    scenario, algorithm, model = config
    scenario_text = {"iid": "IID", "noniid_alpha_0p5": "α=0.5", "noniid_alpha_0p1": "α=0.1"}
    return f"{model.replace('_', '-')} · {algorithm} · {scenario_text[scenario]}"


def select_config(frame, config):
    return frame.loc[np.logical_and.reduce([frame[col].eq(value) for col, value in zip(CONFIG, config)])]


def signed_rank(differences):
    from scipy.stats import rankdata, wilcoxon
    import warnings

    nonzero = differences[differences != 0]
    tied = len(set(np.abs(nonzero))) < len(nonzero)
    if not len(nonzero):
        return np.nan, np.nan, "untestable: no nonzero paired differences", False
    if not tied:
        result = wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided", method="exact")
        return result.statistic, result.pvalue, "SciPy exact, after removing zeros", False
    # SciPy 1.11 reports the observed W using midranks. Discard its approximation.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sample size too small for normal approximation")
        observed = wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided", method="approx").statistic
    ranks = rankdata(np.abs(nonzero), method="average")
    rank_total = ranks.sum()
    assignments = np.array(list(product([0, 1], repeat=len(nonzero))))
    positive = assignments @ ranks
    null_w = np.minimum(positive, rank_total - positive)
    return observed, float(np.mean(null_w <= observed)), "Exact conditional sign enumeration with midranks", True


def holm_planned(values):
    """Reserve multiplicity slots for planned contrasts even if untestable."""
    values = np.asarray(values, dtype=float)
    p = np.where(np.isnan(values), 1.0, values)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return np.where(np.isnan(values), np.nan, adjusted)


def analyze_statistics(stage, benchmark):
    endpoints = [
        ("F1", benchmark.master, "seed", "monitoring_f1", "unitless",
         "Tiga seed berbagi kohort monitoring; minimum p dua sisi 0,25 jika tiga selisih nonzero."),
        ("Training runtime", benchmark.master, "seed", TRAIN, "seconds",
         "CPU dan protokol asli sama; waktu sistem dan urutan eksekusi dapat memengaruhi pasangan. n=3."),
        ("Inference latency", benchmark.block_configs, "block", "block_latency_ms", "ms",
         "Delapan proses berurutan pada satu host; drift OS atau termal dapat mengurangi independensi antarsesi."),
    ]
    results, observations = [], []
    for metric, frame, unit, column, measure, warning in endpoints:
        for contrast, a, b, _ in CONTRASTS:
            left = select_config(frame, a).set_index(unit, verify_integrity=True)[column].sort_index()
            right = select_config(frame, b).set_index(unit, verify_integrity=True)[column].sort_index()
            check(left.index.equals(right.index) and len(left) == (len(SEEDS) if unit == "seed" else BLOCKS),
                  f"Pasangan {contrast}/{metric} tidak lengkap")
            pair = pd.concat([left.rename("value_a"), right.rename("value_b")], axis=1)
            pair["valid"] = np.isfinite(pair).all(axis=1)
            pair["difference_a_minus_b"] = pair.value_a - pair.value_b
            pair["difference_for_test"] = pair.difference_a_minus_b.round(12)
            differences = pair.loc[pair.valid, "difference_for_test"].to_numpy()
            effect = pair.loc[pair.valid, "difference_a_minus_b"]
            statistic, p, method, tied = signed_rank(differences)
            metadata = {"contrast": contrast, "metric": metric, "unit": measure, "pairing_unit": unit,
                        "comparison_a": label(a), "comparison_b": label(b), "fixed_scenario": a[0],
                        "fixed_algorithm": a[1] if a[1] == b[1] else "", "fixed_model": a[2] if a[2] == b[2] else ""}
            observations.append(pair.rename_axis("pair_id").reset_index().assign(**metadata))
            results.append({**metadata, "n_planned_pairs": len(pair), "n_valid_pairs": len(differences),
                            "n_nonzero_pairs": int(np.count_nonzero(differences)),
                            "n_positive": int(np.count_nonzero(differences > 0)),
                            "n_negative": int(np.count_nonzero(differences < 0)),
                            "n_zero": int(np.count_nonzero(differences == 0)),
                            "median_difference_a_minus_b": effect.median(), "mean_difference_a_minus_b": effect.mean(),
                            "statistic": statistic, "p_raw": p, "method": method, "alternative": "two-sided",
                            "zero_policy": "wilcox (drop zero differences)", "tied_absolute_nonzero_differences": tied,
                            "tie_policy": "midranks and exact sign enumeration when tied", "warning": warning})
    results = pd.DataFrame(results)
    results["p_holm"] = results.groupby("metric").p_raw.transform(holm_planned)
    results["holm_family_size"] = 3
    results["interpretation"] = np.select(
        [results.p_raw.isna(), results.p_holm.lt(.05)],
        ["Semua selisih nol pada pasangan yang diamati. Uji tidak terdefinisi.",
         "Bukti eksploratif pada unit dan lingkungan yang diukur."],
        default="Bukti tidak cukup pada alpha 0,05. Kesetaraan belum diuji.")
    results.to_csv(stage / "metrics/wilcoxon_results.csv", index=False)
    pd.concat(observations, ignore_index=True).to_csv(stage / "metrics/wilcoxon_paired_differences.csv", index=False)
    significant = results.loc[results.p_holm.lt(.05)]
    report(stage, "STATISTICAL_TEST_REPORT", "Uji Wilcoxon signed-rank", f"""
Tiga kontras A–C mengikuti pertanyaan penelitian yang disusun setelah hasil V2 tersedia.
Hipotesis nol mengasumsikan distribusi selisih A−B simetris di sekitar nol. Semua uji dua
sisi dengan Holm pada tiga kontras yang direncanakan per metrik. Baris tanpa p-value tetap
menempati satu slot pada koreksi. Sebanyak {len(significant)} dari {len(results)} kontras-metrik
memiliki p Holm < 0,05 dan {results.p_raw.isna().sum()} baris tanpa p-value.

F1 dan runtime dipasangkan pada seed 42, 123 dan 456. F1 berasal dari kohort monitoring yang sama.
Runtime dipasangkan dalam protokol simulasi V2 dengan konfigurasi hardware yang sama.
Dengan tiga pasangan nonzero, p dua sisi terkecil 0,25. Latensi memakai satu nilai per sesi
dan konfigurasi, yaitu rerata tiga median checkpoint. Delapan sesi memakai proses berbeda
pada satu host. Ketergantungan lingkungan dan urutan temporal membatasi interpretasi p-value.
Ribuan panggilan digunakan untuk menaksir median tiap checkpoint di tiap sesi.

Selisih A−B dibulatkan ke 12 desimal sebelum pemeringkatan. Metode Wilcox membuang nol.
Untuk magnitudo nonzero yang sama digunakan midrank dan enumerasi tanda bersyarat.
Kontras tanpa selisih nonzero dilaporkan tanpa statistik dan p-value. Median, rerata, serta
jumlah selisih positif, negatif dan nol dilaporkan bersama p-value. Selisih latensi perlu
dibaca dalam milidetik dan dapat kecil secara praktis meski konsisten pada sesi terukur.

[Dokumentasi Wilcoxon SciPy]({SCIPY_REF})
""")
    return results


def normalize(summary):
    data = summary.copy()
    for col, name, ascending in zip(DECISION_COLUMNS, ["f1_norm", "inference_efficiency", "training_efficiency"],
                                    [False, True, True]):
        values = data[col]
        width = values.max() - values.min()
        data[name] = 0.5 if width == 0 else (values.max() - values if ascending else values - values.min()) / width
        ordered = data.sort_values(col, ascending=ascending)
        check(ordered[name].is_monotonic_decreasing and data[name].between(0, 1).all(),
              f"Normalisasi {col} di luar rentang atau arahnya salah")
    return data


COMPONENTS = ["f1_norm", "inference_efficiency", "training_efficiency"]


def rank(data, weights):
    check(len(weights) == len(COMPONENTS) and np.isclose(sum(weights), 1) and min(weights) >= 0, "Bobot invalid")
    data = data.assign(composite_score=data[COMPONENTS].to_numpy() @ weights)
    check(data.composite_score.between(-1e-12, 1 + 1e-12).all(), "Skor gabungan di luar rentang")
    order = ["composite_score", RECALL, *DECISION_COLUMNS, *CONFIG]
    ordered = data.sort_values(order, ascending=[False, False, False, True, True, True, True, True]).reset_index(drop=True)
    ordered.insert(0, "rank", np.arange(1, len(ordered) + 1))
    return ordered


def pareto(data):
    objectives = data[DECISION_COLUMNS].to_numpy() * np.array([1, -1, -1])
    difference = objectives[:, None, :] - objectives[None, :, :]
    dominated_by = (difference >= 0).all(axis=2) & (difference > 0).any(axis=2)
    return dominated_by.sum(axis=0)


@dataclass
class Decision:
    primary: pd.DataFrame
    weights: pd.DataFrame
    weights_wide: pd.DataFrame
    recall_sensitivity: pd.DataFrame
    stability: pd.DataFrame


def score(stage, summary, benchmark):
    data = normalize(summary)
    data["dominated_by_count"] = pareto(data)
    data["pareto_status"] = np.where(data.dominated_by_count.eq(0), "nondominated", "dominated")
    primary = rank(data, WEIGHTS["primary"])
    check(primary.iloc[0].pareto_status == "nondominated", "Pemenang skor positif terdominasi")
    primary.to_csv(stage / "metrics/composite_score_ranking.csv", index=False)
    primary[["rank", *CONFIG, *DECISION_COLUMNS, "pareto_status", "dominated_by_count"]].to_csv(
        stage / "metrics/pareto_frontier.csv", index=False)
    weighted = pd.concat([rank(data, weights).assign(weight_scenario=name)
                          for name, weights in WEIGHTS.items()], ignore_index=True)
    weighted.to_csv(stage / "metrics/weight_sensitivity_ranking.csv", index=False)
    weighted.loc[weighted["rank"].le(5)].to_csv(stage / "metrics/weight_sensitivity_top_five.csv", index=False)
    wide = weighted.pivot(index=CONFIG, columns="weight_scenario", values="rank")[list(WEIGHTS)]
    wide["rank_variation"] = wide.max(axis=1) - wide.min(axis=1)
    wide = wide.sort_values("primary").reset_index()

    recall = []
    for floor in RECALL_FLOORS:
        eligible = data.loc[data[RECALL].ge(floor)]
        recall.append(rank(eligible, WEIGHTS["primary"]).assign(exploratory_mean_recall_floor=floor))
    recall = pd.concat(recall, ignore_index=True)
    recall.to_csv(stage / "metrics/exploratory_recall_constrained_ranking.csv", index=False)
    counts = recall.groupby("exploratory_mean_recall_floor")["rank"].size()
    pd.DataFrame({"exploratory_mean_recall_floor": RECALL_FLOORS,
                  "eligible_configurations": [int(counts.get(floor, 0)) for floor in RECALL_FLOORS]}).to_csv(
        stage / "metrics/exploratory_recall_eligibility.csv", index=False)

    stability = []
    for a, b in product(range(len(COMPONENTS)), repeat=2):
        if a == b:
            continue
        w = np.array(WEIGHTS["primary"])
        w[a] -= 0.05
        w[b] += 0.05
        stability.append(rank(data, w).assign(sensitivity="weight_transfer_0.05", case=f"{COMPONENTS[a]} to {COMPONENTS[b]}"))
    for block, frame in benchmark.block_configs.groupby("block"):
        base = summary.drop(columns=DECISION_COLUMNS[1]).merge(
            frame[[*CONFIG, "block_latency_ms"]].rename(columns={"block_latency_ms": DECISION_COLUMNS[1]}),
            on=CONFIG, validate="one_to_one")
        stability.append(rank(normalize(base), WEIGHTS["primary"]).assign(sensitivity="single_benchmark_session", case=str(block)))
    for seed in SEEDS:
        held = benchmark.master.loc[benchmark.master.seed.ne(seed)].groupby(CONFIG)
        updated = held[["monitoring_f1", LAT, TRAIN, "monitoring_recall"]].mean().add_suffix("_mean").reset_index()
        stability.append(rank(normalize(updated), WEIGHTS["primary"]).assign(sensitivity="leave_one_seed_out", case=str(seed)))
    stability = pd.concat(stability, ignore_index=True)
    stability[["sensitivity", "case", "rank", *CONFIG, *DECISION_COLUMNS, "composite_score"]].to_csv(
        stage / "metrics/ranking_stability.csv", index=False)

    winner = tuple(primary.iloc[0][CONFIG])
    weight_winners = weighted.loc[weighted["rank"].eq(1)].copy()
    stability_winners = stability.loc[stability["rank"].eq(1)]
    explanations = [f"- {row.weight_scenario} · {label(tuple(getattr(row, k) for k in CONFIG))}"
                    for row in weight_winners.itertuples()]
    for floor in RECALL_FLOORS:
        eligible = recall.loc[recall.exploratory_mean_recall_floor.eq(floor)]
        candidate = label(tuple(eligible.iloc[0][CONFIG])) if not eligible.empty else "tidak ada"
        explanations.append(f"- Recall ≥ {floor:g} · {len(eligible)} kandidat. Peringkat pertama {candidate}.")
    for name, group in stability_winners.groupby("sensitivity", sort=False):
        count = sum(tuple(row) == winner for row in group[CONFIG].to_numpy())
        explanations.append(f"- {name} · kandidat utama tetap pertama pada {count}/{len(group)} kasus.")
    weight_winner_count = weight_winners[CONFIG].drop_duplicates().shape[0]
    robustness = ("Pemenang berubah antar kebijakan bobot. Pemilihan konfigurasi belum robust terhadap "
                  "bobot, sehingga rekomendasi bergantung pada kebijakan utama yang dinyatakan."
                  if weight_winner_count > 1 else
                  "Pemenang konsisten pada keempat kebijakan bobot yang diperiksa.")
    report(stage, "COMPOSITE_SCORE_REPORT", "Skor komposit dan sensitivitas", f"""
Kriteria memakai mean F1 IDA round 100, mean runtime run dalam detik, dan mean dari tiga
median latensi checkpoint dalam ms. Min–max menggunakan 36 konfigurasi, dengan arah maksimisasi
F1 dan minimisasi kedua waktu. Jika rentang nol semua kandidat menerima 0,5 pada komponen itu.
Bobot utama F1 0,60, inferensi 0,30, dan runtime 0,10 adalah kebijakan eksploratif yang
ditetapkan setelah V2 tersedia. Model memakai satu prediksi per permintaan sehingga
inferensi mendapat bobot lebih besar dari runtime training. Tie-break mengikuti berkas kebijakan.

Skala 0–1 bersifat relatif terhadap kandidat yang masuk. Selisih skor bersifat deskriptif.
Ada {primary.pareto_status.eq('nondominated').sum()} konfigurasi Pareto-efficient pada tiga
kriteria. Skor tertinggi utama {label(winner)} dengan {primary.iloc[0].composite_score:.6f}.
Posisi kedua {label(tuple(primary.iloc[1][CONFIG]))} dengan {primary.iloc[1].composite_score:.6f}.

{chr(10).join(explanations)}

{robustness} Perubahan ranking per sesi benchmark juga perlu diperhitungkan saat
menafsirkan selisih latensi kecil.

Ambang recall di atas adalah analisis sensitivitas atas recall rerata seed dan memakai
normalisasi tetap dari seluruh 36 kandidat. Ambang tersebut bersifat eksploratif.
""")
    return Decision(primary, weighted, wide, recall, stability)


def export_selection(stage, audit, benchmark, decision):
    row = decision.primary.iloc[0]
    config = tuple(row[CONFIG])
    chosen = select_config(benchmark.master, config).set_index("seed", verify_integrity=True).loc[42]
    old = audit.historical
    historical = {key: old[f"selected_{key}"] for key in CONFIG}
    frozen = {
        "path": PIPELINE, "sha256": audit.hashes[PIPELINE], "feature_order": json_in(ROOT / PIPELINE)["feature_order"],
        "feature_contract_path": CONTRACT, "feature_contract_sha256": audit.hashes[CONTRACT],
        "contract_identifier": f"sha256:{audit.hashes[CONTRACT]}",
        "preprocessing_manifest_path": PREP_MANIFEST, "preprocessing_manifest_sha256": audit.hashes[PREP_MANIFEST],
    }
    candidate = {
        "schema_version": 1, "model_version": "federated-anemia-v2-04e",
        "training_experiment_identity": audit.identity["experiment_identity"],
        "configuration": dict(zip(CONFIG, config)), "seed": 42, "checkpoint_policy": "Fixed seed 42",
        "checkpoint_id": chosen.run_id, "checkpoint_path": chosen.checkpoint_path,
        "checkpoint_sha256": chosen.checkpoint_sha256, "state_sha256": chosen.state_sha256,
        "architecture_class": MODELS[row.model], "architecture_notebook": NB03,
        "architecture_source_sha256": audit.identity["notebook_source_sha256"],
        "parameter_count": int(chosen.parameter_count), "round": ROUND, "positive_class": 1,
        "frozen_preprocessing": frozen, "tensor_contract": {"device": "CPU", "shape": [1, 8], "dtype": "float32"},
        "threshold": THRESHOLD,
        "outputs": {"ida_probability": "sigmoid(logit), research screening score",
                    "screening_label": "int(ida_probability >= 0.50)", "metadata": [
                        "model_version", "algorithm", "architecture_class", "preprocessing_contract_identifier"]},
        "performance": {"monitoring_ida_f1_seed42": float(chosen.monitoring_f1),
                        "monitoring_recall_seed42": float(chosen.monitoring_recall)},
        "latency": {"model_only_median_ms": float(chosen[LAT]),
                    "model_only_p95_ms": float(chosen.inference_latency_p95_ms),
                    "preprocessing_only_median_ms": float(benchmark.preprocessing.preprocessing_ms.median()),
                    "preprocessing_only_p95_ms": float(benchmark.preprocessing.preprocessing_ms.quantile(.95)),
                    "combined_ms": None, "timed_model_calls": int(chosen.benchmark_repetitions),
                    "hardware": benchmark.sessions[0]["cpu"], "torch": benchmark.sessions[0]["torch"]},
        "intended_use": CLINICAL,
    }
    selection = {
        "schema_version": 1, "status": "SELECTED_FOR_RESEARCH_INTEGRATION",
        "policy": "Primary unconstrained composite ranking of all 36 feasible configurations",
        "selection_policy_path": "results_v2/deployment_selection/configs/composite_scoring_policy.json",
        "selected_configuration": candidate["configuration"], "selected_seed": candidate["seed"],
        "selected_checkpoint_id": candidate["checkpoint_id"], "composite_score": float(row.composite_score),
        "runner_up_score": float(decision.primary.iloc[1].composite_score),
        "mean_monitoring_f1": float(row[F1]), "sample_sd_monitoring_f1": float(row.monitoring_f1_sd),
        "mean_monitoring_recall": float(row[RECALL]), "sample_sd_monitoring_recall": float(row.monitoring_recall_sd),
        "mean_training_runtime_seconds": float(row[TRAIN + "_mean"]),
        "mean_seed_median_inference_latency_ms": float(row[LAT + "_mean"]),
        "n_seeds": len(SEEDS), "pareto_status": row.pareto_status,
        "historical_monitoring_selection": historical, "historical_monitoring_selection_path": HISTORICAL,
        "changed_from_historical_selection": candidate["configuration"] != historical,
        "held_out_datasets_used": [], "clinical_use": CLINICAL,
    }
    json_out(stage / "selection/deployment_model_selection_v2.json", selection)
    json_out(stage / "selection/deployment_checkpoint_manifest.json", candidate)
    locked_files = ["configs/deployment_selection_protocol.json", "configs/composite_scoring_policy.json",
                    "configs/benchmark_protocol.json", "metrics/inference_benchmark_raw.csv",
                    "metrics/complete_36_configuration_summary.csv", "metrics/composite_score_ranking.csv",
                    "selection/deployment_model_selection_v2.json", "selection/deployment_checkpoint_manifest.json"]
    lock = {
        "schema_version": 1, "status": "LOCKED_FOR_EXPLORATORY_TEMPORAL_VALIDATION",
        "handoff_notebook": "04.f_External_Temporal_Validation_V2.ipynb",
        "benchmark_last_session_end_utc": benchmark.sessions[-1]["end_utc"],
        "configuration": candidate["configuration"], "seed": 42, "checkpoint_path": candidate["checkpoint_path"],
        "checkpoint_sha256": candidate["checkpoint_sha256"], "state_sha256": candidate["state_sha256"],
        "training_experiment_identity": candidate["training_experiment_identity"],
        "model_version": candidate["model_version"], "architecture_class": candidate["architecture_class"],
        "architecture_notebook": NB03, "architecture_source_sha256": candidate["architecture_source_sha256"],
        "round": ROUND, "threshold": THRESHOLD, "positive_class": 1, "frozen_preprocessing": frozen,
        "lock_policy": "Carry the selected checkpoint, features, scaler, and threshold forward unchanged.",
        "held_out_datasets_used_for_selection": [], "temporal_validation_status": "NOT_STARTED",
        "historical_test_exposure": HISTORY,
        "locked_artifacts_sha256": {(OUT.relative_to(ROOT) / name).as_posix(): sha(stage / name) for name in locked_files},
    }
    json_out(stage / "selection/external_validation_lock_v2.json", lock)
    return selection, candidate, lock


def export_tables(stage, summary, stats, decision, selection, candidate):
    a = summary[[*CONFIG, "parameter_count"]].copy()
    for name, column, decimals in [("F1 mean ± SD", F1, 3), ("Recall mean ± SD", RECALL, 3),
                                   ("Runtime mean ± SD (s)", TRAIN + "_mean", 3),
                                   ("Seed median mean ± SD (ms)", LAT + "_mean", 6),
                                   ("Seed P95 mean ± SD (ms)", "inference_latency_p95_ms_mean", 6)]:
        a[name] = [f"{avg:.{decimals}f} ± {sd:.{decimals}f}"
                   for avg, sd in zip(summary[column], summary[column.removesuffix("_mean") + "_sd"])]
    b = stats[["contrast", "comparison_a", "comparison_b", "metric", "unit", "n_valid_pairs", "n_nonzero_pairs",
               "median_difference_a_minus_b", "mean_difference_a_minus_b", "statistic", "p_raw", "p_holm", "interpretation"]]
    c = decision.primary[["rank", *CONFIG, *COMPONENTS, "composite_score", "pareto_status"]]
    d = decision.weights_wide.copy()
    d.insert(0, "configuration", [label(config) for config in d[CONFIG].itertuples(index=False, name=None)])
    e = pd.DataFrame([{
        "configuration": label(tuple(selection["selected_configuration"][k] for k in CONFIG)),
        "selection_method": selection["policy"], "composite_score": selection["composite_score"],
        "monitoring_f1_mean": selection["mean_monitoring_f1"], "monitoring_recall_mean": selection["mean_monitoring_recall"],
        "train_runtime_seconds_mean": selection["mean_training_runtime_seconds"],
        "mean_seed_median_inference_latency_ms": selection["mean_seed_median_inference_latency_ms"],
        "checkpoint_seed": candidate["seed"], "checkpoint_median_ms": candidate["latency"]["model_only_median_ms"],
        "checkpoint_p95_ms": candidate["latency"]["model_only_p95_ms"], "parameter_count": candidate["parameter_count"],
        "deployment_limitations": CLINICAL + " Latensi model-only pada satu host. " + HISTORY,
    }])
    names = ["a_complete_monitoring_efficiency", "b_wilcoxon", "c_composite_ranking",
             "d_weight_sensitivity", "e_selected_deployment_model"]
    for name, table in zip(names, (a, b, c, d, e)):
        table.to_csv(stage / f"tables/table_{name}.csv", index=False)
    return a, b, c, d, e


def export_figures(stage, decision):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    colors = json_in(ROOT / STYLE)["algorithm_colors"]
    data = decision.primary
    markers = dict(zip(MODELS, ["o", "s", "^", "D"]))
    scenarios = {"iid": "IID", "noniid_alpha_0p5": "Non-IID (α = 0.5)", "noniid_alpha_0p1": "Non-IID (α = 0.1)"}
    names = []

    def clean(ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", zorder=0)
        ax.set_axisbelow(True)

    def save(fig, name):
        for fmt in ["png", "svg", "pdf"]:
            metadata = {"Date": None} if fmt == "svg" else {"CreationDate": None, "ModDate": None} if fmt == "pdf" else {}
            fig.savefig(stage / "figures" / f"{name}.{fmt}", dpi=450, metadata=metadata)
        plt.close(fig)
        names.append(name)

    with plt.rc_context({"font.family": "Arial", "font.size": 8, "axes.titlesize": 9,
                         "axes.labelsize": 8.5, "grid.color": "#e0e5e9", "grid.linewidth": .5,
                         "axes.edgecolor": "#8b959e", "pdf.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "anemia-v2-04e", "figure.facecolor": "white"}):
        for field, title, name in [
            (F1, "Monitoring IDA F1 (mean across seeds)", "f1_latency_tradeoff"),
            (TRAIN + "_mean", "100-round runtime (s, mean across seeds)", "runtime_latency"),
        ]:
            fig, axes = plt.subplots(1, 3, figsize=(7.16, 3.0), sharex=True, sharey=True)
            for ax, scenario in zip(axes, SCENARIOS):
                clean(ax)
                frame = data.loc[data.scenario.eq(scenario)]
                for (_, algorithm, model), point in frame.groupby(CONFIG):
                    ax.scatter(point[LAT + "_mean"], point[field], color=colors[algorithm],
                               marker=markers[model], s=28, edgecolor="white", linewidth=.4, zorder=3)
                front = frame.loc[frame.pareto_status.eq("nondominated")]
                ax.scatter(front[LAT + "_mean"], front[field], facecolor="none", edgecolor="#243341", s=71,
                           linewidth=.8, zorder=4)
                ax.set_title(scenarios[scenario])
                ax.xaxis.set_major_locator(MaxNLocator(4))
            axes[0].set_ylabel(title)
            handles = [Line2D([], [], marker="o", linestyle="none", color=color, label=algorithm)
                       for algorithm, color in colors.items()]
            handles += [Line2D([], [], marker=mark, linestyle="none", color="#65717c",
                               label=model.replace("_", "-")) for model, mark in markers.items()]
            handles.append(Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
                                  markeredgecolor="#243341", label="Pareto efficient"))
            fig.supxlabel("Model-only inference latency (ms, mean of seed medians)", y=.17, fontsize=8.5)
            fig.legend(handles=handles, ncol=8, loc="lower center", frameon=False, fontsize=7.3,
                       columnspacing=1, handletextpad=.25)
            fig.subplots_adjust(left=.10, right=.98, top=.87, bottom=.31, wspace=.13)
            save(fig, name)

        top = data.head(12).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7.16, 3.7), layout="constrained")
        clean(ax)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.barh([label(config) for config in top[CONFIG].itertuples(index=False, name=None)],
                top.composite_score, color=top.algorithm.map(colors), height=.7)
        ax.set(xlim=(0, 1), xlabel="Composite score (primary weights)", title="Top 12 configurations")
        for i, value in enumerate(top.composite_score):
            ax.text(value + .012, i, f"{value:.3f}", va="center")
        save(fig, "composite_ranking")

        sensitivity = decision.weights_wide.set_index(CONFIG)
        relevant = sensitivity.loc[sensitivity[list(WEIGHTS)].min(axis=1).le(5), list(WEIGHTS)]
        relevant.index = [label(config) for config in relevant.index]
        fig, ax = plt.subplots(figsize=(7.16, max(3.0, .33 * len(relevant) + 1.0)), layout="constrained")
        heat = ax.imshow(relevant, aspect="auto", cmap="Blues_r", vmin=1,
                         vmax=max(5, int(relevant.to_numpy().max())))
        ax.set_xticks(range(4), ["Primary", "Balanced", "Performance", "Website latency"])
        ax.set_yticks(range(len(relevant)), relevant.index)
        for (i, j), value in np.ndenumerate(relevant.to_numpy()):
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if heat.norm(value) < .45 else "#243341")
        ax.set_title("Rank of configurations reaching the top five under any policy", pad=10)
        ax.tick_params(length=0)
        save(fig, "weight_sensitivity")
    return names


def verify_output_manifest(folder):
    lines = (folder / "manifests/deployment_selection_sha256_manifest.txt").read_text(encoding="utf-8").splitlines()
    entries = [line.split("  ", 1) for line in lines]
    expected = {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()
                and path.name != "deployment_selection_sha256_manifest.txt"}
    check({name for _, name in entries} == expected and len(entries) == len(expected), "Inventaris hasil 04.e berbeda")
    for checksum, name in entries:
        check(sha(folder / name) == checksum, f"Hash hasil 04.e berbeda: {name}")


def finalize(stage, audit, benchmark, stats, decision, selection, candidate, lock, tables, figures):
    env = audit.training_environment
    top = decision.primary.iloc[0]
    second = decision.primary.iloc[1]
    config = tuple(selection["selected_configuration"][k] for k in CONFIG)
    historical = tuple(selection["historical_monitoring_selection"][k] for k in CONFIG)
    weight_winners = decision.weights.loc[decision.weights["rank"].eq(1)]
    same_weight = sum(row == config for row in weight_winners[CONFIG].itertuples(index=False, name=None))
    weight_interpretation = (
        "Pemenang berubah antar kebijakan bobot. Pemilihan belum robust terhadap bobot."
        if same_weight != len(WEIGHTS) else "Pemenang konsisten pada keempat kebijakan bobot."
    )
    stability = decision.stability.loc[decision.stability["rank"].eq(1)]
    stability_counts = {}
    for key, group in stability.groupby("sensitivity"):
        stability_counts[key] = f"{sum(row == config for row in group[CONFIG].itertuples(index=False, name=None))}/{len(group)}"
    winner = label(config)
    comparison = (f"Notebook 04 menetapkan {label(historical)} dengan mean F1 {audit.historical['mean_f1']:.4f} "
                  f"melalui aturan monitoring historis. 04.e memilih {winner} melalui skor gabungan.")
    limitations = f"""
Monitoring berisi 140 peserta dengan delapan IDA. Satu perubahan status di antara peserta IDA
dapat menggeser recall satu seed sebesar 0,125. F1 pada monitoring dipakai untuk seleksi sehingga
estimasi validasi temporal masih diperlukan. Ketiga seed berbagi kohort.

Latency berlaku untuk model PyTorch CPU batch 1 pada satu perangkat. Pengukuran preprocessing
dilakukan terpisah. Respons website, kalibrasi klinis, dan pengaruh perubahan populasi belum diukur
pada tahap ini. Seed 42 ditetapkan deterministik dan dapat memiliki metrik monitoring berbeda dari rerata konfigurasi.

{CLINICAL} {HISTORY}
"""
    report(stage, "DEPLOYMENT_LIMITATIONS", "Keterbatasan kandidat deployment", limitations)
    report(stage, "DEPLOYMENT_MODEL_SELECTION_REPORT", "Rekomendasi konfigurasi deployment", f"""
{comparison}

Peringkat utama memakai F1 {top[F1]:.4f} ± {top.monitoring_f1_sd:.4f} dan recall
{top[RECALL]:.4f} ± {top.monitoring_recall_sd:.4f}. Runtime V2 {top[TRAIN + '_mean']:.3f} ±
{top[TRAIN + '_sd']:.3f} s. Mean median latensi ketiga checkpoint {top[LAT + '_mean']:.6f} ms.
Kandidat bersifat Pareto-efficient dan memimpin pada {same_weight}/4 skenario bobot.

Checkpoint deterministik seed 42 adalah `{candidate['checkpoint_path']}`.
Median latensi checkpoint tersebut {candidate['latency']['model_only_median_ms']:.6f} ms
dengan P95 {candidate['latency']['model_only_p95_ms']:.6f} ms.
Threshold tetap 0,50. Manifest memuat urutan fitur, preprocessing dan kedua hash checkpoint.
Lock menetapkan input untuk Notebook 04.f.
""")
    check([len(table) for table in tables] == [36, 9, 36, 36, 1], "Jumlah baris tabel publikasi berbeda")
    check(len(figures) == 4 and all((stage / "figures" / f"{figure}.{fmt}").stat().st_size > 0
          for figure, fmt in product(figures, ["png", "svg", "pdf"])), "Ekspor gambar kurang")
    check(len(decision.weights) == 144 and len(decision.stability) == 36 * (6 + BLOCKS + len(SEEDS)),
          "Sensitivitas bobot, sesi, atau seed kurang")
    check(len(stats) == 9 and stats.p_holm.ge(stats.p_raw).sum() == stats.p_raw.notna().sum()
          and not stats.loc[stats.pairing_unit.eq("seed"), "p_raw"].lt(.25).any(),
          "QA statistik gagal")
    for name, expected in audit.hashes.items():
        check(sha(ROOT / name) == expected, f"Input berubah saat eksekusi: {name}")
    for path, digest in lock["locked_artifacts_sha256"].items():
        relative = (ROOT / path).relative_to(OUT)
        check(sha(stage / relative) == digest, f"Artefak lock berbeda: {path}")
    check(lock["checkpoint_sha256"] == audit.hashes[lock["checkpoint_path"]] and lock["seed"] == 42
          and lock["threshold"] == THRESHOLD and not lock["held_out_datasets_used_for_selection"],
          "Lock checkpoint, threshold, atau provenance tidak valid")
    json_out(stage / "manifests/input_sha256.json", audit.hashes)
    json_out(stage / "manifests/reproducibility.json", {
        "notebook_path": NOTEBOOK, "notebook_source_sha256": source_hash(json_in(ROOT / NOTEBOOK)["cells"]),
        "code_path": Path(__file__).relative_to(ROOT).as_posix(), "code_sha256": sha(Path(__file__)),
        "benchmark_sessions": "manifests/benchmark_sessions.json",
        "training_environment": env, "fresh_replay_policy": "Replay locked raw latency on rerun",
        "packages": {name: __import__("importlib.metadata", fromlist=["version"]).version(name) for name in
                     ("torch", "numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "nbformat", "nbclient", "psutil")},
    })
    report(stage, "FINAL_04E_REPORT", "04.e · Pemilihan model deployment V2", f"""
**Status COMPLETE.** Seluruh 36 konfigurasi dan 108 checkpoint final lolos audit.

## Rekomendasi

{comparison} Skor utama {top.composite_score:.6f}. Kandidat kedua
{label(tuple(second[CONFIG]))} mencapai {second.composite_score:.6f}.
Checkpoint deployment ditetapkan pada **seed 42** dengan {candidate['parameter_count']} parameter.
Periksa hash dan kontrak preprocessing di `selection/deployment_checkpoint_manifest.json`.

| Kriteria | Rerata konfigurasi ± SD antar-seed |
| --- | --- |
| Monitoring IDA F1 round 100 | {top[F1]:.4f} ± {top.monitoring_f1_sd:.4f} |
| Monitoring recall | {top[RECALL]:.4f} ± {top.monitoring_recall_sd:.4f} |
| Runtime V2 untuk 100 round | {top[TRAIN + '_mean']:.3f} ± {top[TRAIN + '_sd']:.3f} s |
| Median inferensi CPU batch 1 | {top[LAT + '_mean']:.6f} ± {top[LAT + '_sd']:.6f} ms |
| P95 inferensi CPU batch 1 | {top.inference_latency_p95_ms_mean:.6f} ± {top.inference_latency_p95_ms_sd:.6f} ms |

## Efisiensi dan bukti statistik

{TIMING_SCOPE}

Training asli memakai {env.get('verified_cpu_name', env['cpu'])}, {env['platform']},
PyTorch {env['software']['torch']}, satu intra-op thread dan satu inter-op thread. Run dan klien
dieksekusi berurutan. Benchmark inferensi mengukur {BLOCKS * CALLS:,} panggilan per checkpoint
pada CPU {benchmark.sessions[0]['cpu']}, delapan proses berurutan dan batch 1. Pada seed 42,
median model-only {candidate['latency']['model_only_median_ms']:.6f} ms dan
P95 {candidate['latency']['model_only_p95_ms']:.6f} ms.

Tiga kontras eksploratif dipakai untuk tiap metrik. Dari sembilan kontras-metrik,
{int(stats.p_holm.lt(.05).sum())} memiliki p Holm < 0,05 dan {int(stats.p_raw.isna().sum())}
tanpa p-value karena seluruh selisih nol. F1 dan runtime memiliki tiga pasangan.
P-value latensi bersyarat pada delapan sesi satu host. Efek dan semua hasil disimpan dalam
`metrics/wilcoxon_results.csv` dan `metrics/wilcoxon_paired_differences.csv`.

## Sensitivitas dan Pareto

Kandidat utama memimpin pada {same_weight}/4 skenario bobot, pada
{stability_counts['weight_transfer_0.05']} transfer bobot ±0,05, pada
{stability_counts['single_benchmark_session']} ranking per sesi, dan pada
{stability_counts['leave_one_seed_out']} kasus leave-one-seed-out. Frontier Pareto memuat
{int(decision.primary.pareto_status.eq('nondominated').sum())} konfigurasi.
{weight_interpretation}
Kebijakan utama tanpa ambang recall klinis. Analisis recall eksploratif, lengkap dengan
jumlah kandidat per ambang dan pemenang, ada di `reports/COMPOSITE_SCORE_REPORT.md`.

## QA dan handoff

Integritas input V2 diverifikasi ulang sebelum hasil diterbitkan. Tabel A–E, empat gambar
PNG/SVG/PDF, hasil pengukuran mentah, dan manifest SHA-256 disimpan bersama.
`selection/external_validation_lock_v2.json` mengunci checkpoint, scaler, fitur dan threshold 0,50.

{limitations.strip()}
""")
    manifest = stage / "manifests/deployment_selection_sha256_manifest.txt"
    manifest.write_text("".join(f"{sha(path)}  {path.relative_to(stage).as_posix()}\n"
                                for path in sorted(stage.rglob("*")) if path.is_file()), encoding="utf-8")
    verify_output_manifest(stage)
    if (OUT / "selection/external_validation_lock_v2.json").is_file():
        check(lock == json_in(OUT / "selection/external_validation_lock_v2.json"),
              "Hasil analisis berbeda dari lock yang sudah diterbitkan")
        verify_output_manifest(OUT)
        # Refresh explanatory outputs only after reproducing the existing decision lock.
        # Publish the checksum manifest last so it describes the complete updated output set.
        refreshed = [path for path in sorted(stage.rglob("*")) if path.is_file() and path != manifest]
        for path in [*refreshed, manifest]:
            destination = OUT / path.relative_to(stage)
            destination.parent.mkdir(parents=True, exist_ok=True)
            path.replace(destination)
    else:
        check(not OUT.exists(), f"Direktori hasil sudah ada tanpa lock; periksa {OUT}")
        stage.replace(OUT)
    return OUT / "reports/FINAL_04E_REPORT.md"


def phase(stage, function, *args):
    """Leave a separate failure receipt while preserving any previously published lock."""
    try:
        value = function(stage, *args)
    except Exception as error:
        failure = V2 / "deployment_selection_BLOCKED.md"
        failure.write_text(f"# 04.e · BLOCKED\n\nTahap {function.__name__} gagal.\n\n"
                           f"```text\n{type(error).__name__}: {error}\n```\n", encoding="utf-8")
        raise
    if function is finalize:
        (V2 / "deployment_selection_BLOCKED.md").unlink(missing_ok=True)
    return value


if __name__ == "__main__" and len(sys.argv) == 5 and sys.argv[1] == "--benchmark-worker":
    benchmark_worker(int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
