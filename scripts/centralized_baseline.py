"""Frozen-protocol pooled baselines for the conference reviewer comparison.

Run from the project root with --stage preflight, train, evaluate, report,
verify, or all. Existing experiment definitions are loaded without executing
their notebook setup, access hooks, exports, or experiment runners.
"""

import argparse
import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import socket
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results_v2/centralized_baseline"
TRAIN_SOURCE = "results_v2/code/training_v2.py"
EVAL_SOURCE = "results_v2/evaluation/code/evaluation_v2.py"
PREP = "data/processed/preprocessing"
FL_FINAL = "results_v2/metrics/training/round100_per_seed_v2.csv"
FL_TEST = "results_v2/evaluation/metrics/test_metrics_per_seed_v2.csv"
FEATURES = ["RIDAGEYR", "RIAGENDR", "LBXRBCSI", "LBXMCVSI", "LBXRDW",
            "LBXWBCSI", "LBXPLTSI", "LBXMPSI"]
MODEL_COUNTS = {"LR": 9, "MLP": 833, "MLP_LN": 929, "ResMLP": 2945}
SEEDS = (42, 123, 456)
METRICS = ("precision", "recall", "f1", "specificity", "roc_auc",
           "average_precision", "mcc", "brier", "log_loss")
TRAIN_CONFIG = {
    "learning_rate": 0.01, "momentum": 0.0, "weight_decay": 0.0,
    "pos_weight": 17.0, "batch_size": 32, "local_epochs": 2,
    "fedprox_mu": 0.01, "threshold": 0.5,
}
PROTOCOL = {
    "schema_version": 1, "method": "Centralized", "models": list(MODEL_COUNTS),
    "seeds": list(SEEDS), "blocks": 100, "epochs_per_block": 2,
    "epochs": 200, "optimizer": "SGD", "training_config": TRAIN_CONFIG,
    "drop_last": False, "device": "cpu", "dtype": "float32",
    "torch_threads": 1, "torch_interop_threads": 1,
    "deterministic_algorithms": True, "feature_order": FEATURES,
    "training_n": 1260, "training_ida": 70, "monitoring_n": 140,
    "monitoring_ida": 8, "internal_n": 351, "internal_ida": 20,
    "steps_per_epoch": 40, "steps_per_block": 80, "steps_per_run": 8000,
    "sample_presentations_per_run": 252000,
    "initialization": "Original final-experiment model and initial_model_v1 seed derivation",
    "minibatch": "Original minibatch_v1 derivation with scenario=centralized and client=pooled",
    "optimizer_reset": "Fresh SGD for each two-epoch block",
    "checkpoint_policy": "Final epoch 200, all twelve fixed runs",
    "budget_match": "Equal epochs and sample presentations; optimizer step counts differ from FL",
    "monitoring_policy": "Record every block; no early stopping, threshold search, or checkpoint selection",
    "internal_policy": "Three Centralized ResMLP checkpoints compared with existing ResMLP/FedProx/IID",
    "evaluation_status": "Descriptive post-review addition; internal test historically examined",
    "aggregation_policy": "Mean and sample SD (ddof=1); report n_defined and missing-value reasons",
    "comparison_direction": "FL minus Centralized, paired by architecture and training seed",
    "inference_timing": "No new latency benchmark; runtime fields describe this execution environment",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def identity_hash(value):
    payload = json.dumps(clean(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path, frame):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False, float_format="%.17g")
    os.replace(temporary, path)


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip", keep_default_na=True)


def configure_cpu():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def load_definitions(root=ROOT):
    """Load only audited definitions, following the existing deployment loader."""
    wanted_training = {
        "require", "derive_seed", "LogisticRegression", "MLP", "MLPLayerNorm",
        "ResidualMLP", "make_model", "clone_state", "state_hash", "minibatch_order",
        "proximal_penalty", "train_client", "monitoring_metrics",
    }
    wanted_evaluation = {"metric_values", "infer", "frozen_transform"}
    scope = dict(torch=torch, nn=nn, np=np, math=math, hashlib=hashlib, json=json,
                 CFG=TRAIN_CONFIG.copy(), FEATURES=FEATURES,
                 average_precision_score=average_precision_score,
                 brier_score_loss=brier_score_loss, confusion_matrix=confusion_matrix,
                 roc_auc_score=roc_auc_score)
    for filename, wanted in [(TRAIN_SOURCE, wanted_training), (EVAL_SOURCE, wanted_evaluation)]:
        nodes = [node for node in ast.parse((root / filename).read_text(encoding="utf-8")).body
                 if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted]
        require(len(nodes) == len(wanted) and {node.name for node in nodes} == wanted,
                "Missing or duplicated frozen definitions in " + filename)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, "exec"), scope)
    return scope


class AccessGuard:
    """Limit research writes and close the test gate during fitting."""

    def __init__(self, root, output, allow_test=False):
        self.root = Path(root).resolve()
        self.output = Path(output).resolve()
        self.allow_test = allow_test
        self.active = False
        self.reads = set()
        self.test_reads = set()

    def hook(self, event, args):
        if not self.active or event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.path.abspath(os.fsdecode(args[0])))
        if not path.is_relative_to(self.root):
            return
        relative = path.relative_to(self.root).as_posix()
        mode, flags = args[1:3]
        writing = ((isinstance(mode, str) and any(char in mode for char in "wax+"))
                   or (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)))
        if writing:
            if not path.is_relative_to(self.output):
                raise PermissionError("Baseline write outside its output directory: " + relative)
            return
        lower = relative.lower()
        test_payload = ("test_raw" in lower or lower.endswith("test.npz")
                        or "/final_test/" in lower or "test_predictions" in lower
                        or "/evaluation/metrics/test_" in lower)
        if lower.endswith(".xpt") or lower.startswith("data/raw/"):
            raise PermissionError("Raw NHANES payload outside the baseline protocol: " + relative)
        if test_payload:
            if not self.allow_test:
                raise PermissionError("Internal-test gate is closed: " + relative)
            self.test_reads.add(relative)
        self.reads.add(relative)

    def __enter__(self):
        sys.addaudithook(self.hook)
        self.active = True
        return self

    def __exit__(self, *args):
        self.active = False


def load_training_inputs(root=ROOT):
    """Only frozen training and monitoring tensors are parsed here."""
    directory = root / PREP
    contract = read_json(directory / "feature_contract.json")
    pipeline = read_json(directory / "frozen_pipeline.json")
    splits = read_json(root / "data/splits/splits.json")["splits"]
    require(contract["feature_order"] == pipeline["feature_order"] == FEATURES, "Feature order changed")
    require(contract["sex_mapping"] == pipeline["sex_mapping"] == {"1": 0, "2": 1}, "Sex encoding changed")
    require(pipeline["training_sample_n"] == 1260 and pipeline["fit_scope"] == "fixed training only",
            "Frozen training-only scaler contract changed")
    require(not any(pipeline[key] for key in ["imputation", "resampling", "clipping"]),
            "Unexpected preprocessing policy")
    sets = [set(splits[name]["SEQN"]) for name in ["training", "monitoring", "test"]]
    require([len(values) for values in sets] == [1260, 140, 351], "Split counts changed")
    require(all(not left.intersection(right) for left, right in itertools.combinations(sets, 2)),
            "Participants overlap across splits")
    data = {}
    for name, size, positive in [("training", 1260, 70), ("monitoring", 140, 8)]:
        with np.load(directory / (name + ".npz"), allow_pickle=False) as payload:
            x, y, identifiers = [payload[key].copy() for key in ["X", "y", "SEQN"]]
        require(x.shape == (size, 8) and x.dtype == np.float32 and np.isfinite(x).all(),
                name + " predictors violate the frozen contract")
        require(y.shape == (size,) and y.dtype == np.int64 and np.isin(y, [0, 1]).all()
                and int(y.sum()) == positive, name + " labels violate the frozen contract")
        require(identifiers.tolist() == splits[name]["SEQN"], name + " participant ordering changed")
        data[name] = {"X": torch.from_numpy(x), "y": torch.from_numpy(y.astype(np.float32)),
                      "SEQN": identifiers}
    require((len(data["training"]["y"]) - 70) / 70 == TRAIN_CONFIG["pos_weight"], "Class weight changed")
    return data, pipeline


def prediction_frame(run_id, seed, samples, scores, logits):
    return pd.DataFrame({"run_id": run_id, "seed": seed, "SEQN": samples["SEQN"],
                         "y_true": samples["y"].numpy().astype(np.int64),
                         "score": scores, "logit": logits.astype(np.float64),
                         "y_pred": (scores >= 0.5).astype(np.int64), "threshold": 0.5})


def assert_frame_values(left, right):
    pd.testing.assert_frame_equal(left.fillna(""), right.fillna(""), check_dtype=False,
                                  check_exact=False, rtol=1e-12, atol=1e-12)


class Baseline:
    def __init__(self, root=ROOT, output=None):
        self.root = Path(root).resolve()
        self.output = Path(output or self.root / "results_v2/centralized_baseline").resolve()
        self.functions = load_definitions(self.root)

    def directories(self):
        for folder in ["configs", "manifests", "checkpoints", "receipts", "metrics/runs",
                       "predictions/monitoring", "predictions/internal", "tables", "reports"]:
            (self.output / folder).mkdir(parents=True, exist_ok=True)

    def protected_paths(self):
        paths = []
        for directory in ["results_v2", PREP, "data/splits", "src/anemia", "configs"]:
            for path in (self.root / directory).rglob("*"):
                if (path.is_file() and not path.is_relative_to(self.output)
                        and "__pycache__" not in path.parts and path.suffix != ".pyc"):
                    paths.append(path)
        for directory in ["english", "english_a4", "indonesia", "assets", "tables"]:
            paths.extend(path for path in (self.root / "conference_paper_v2" / directory).glob("*")
                         if path.is_file() and path.suffix in {".tex", ".bib", ".cls", ".bst", ".pdf", ".svg", ".png"})
        return sorted(set(paths))

    def experiment_identity(self):
        original = read_json(self.root / "results_v2/manifests/experiment_lock_v2.json")
        require(sha(self.root / TRAIN_SOURCE) == original["implementation_sha256"], "Frozen training source changed")
        inputs = {}
        for name, expected in original["inputs"].items():
            require(sha(self.root / name) == expected, "Frozen input changed: " + name)
            inputs[name] = expected
        for name in [FL_FINAL, FL_TEST, "results_v2/evaluation/selection/model_selection_v2.json",
                     "results_v2/evaluation/configs/evaluation_protocol_v2.json"]:
            inputs[name] = sha(self.root / name)
        sources = {name: sha(self.root / name) for name in [
            TRAIN_SOURCE, EVAL_SOURCE, "scripts/centralized_baseline.py", "tests/test_centralized_baseline.py"]}
        software = {name: importlib.metadata.version(name) for name in ["torch", "numpy", "pandas", "scikit-learn"]}
        require(all(software[name] == original["software"][name] for name in software),
                "Numerical package versions differ from the recorded FL experiment")
        return {"protocol": PROTOCOL, "inputs": inputs, "sources": sources,
                "reference_fl_identity": original["experiment_identity"],
                "software": software, "python": platform.python_version(),
                "platform": platform.platform(), "python_executable": sys.executable}

    def lock(self):
        lock = read_json(self.output / "configs/protocol_lock.json")
        require(lock["identity"] == self.experiment_identity(), "Protocol, environment, inputs, or source changed")
        require(lock["experiment_identity"] == identity_hash(lock["identity"]), "Protocol lock hash mismatch")
        return lock

    def preflight(self):
        self.directories()
        lock_path = self.output / "configs/protocol_lock.json"
        if lock_path.exists():
            lock = self.lock()
            self.preservation()
            print("Preflight verified existing protocol lock", flush=True)
            return lock
        candidate = self.experiment_identity()
        with AccessGuard(self.root, self.output):
            data, _ = load_training_inputs(self.root)
        final = read_csv(self.root / FL_FINAL)
        require(len(final) == 108 and not final.run_id.duplicated().any(), "FL run grid is incomplete")
        expected_grid = set(itertools.product(MODEL_COUNTS, ["FedAvg", "FedProx", "FedNova"],
                                             ["iid", "noniid_alpha_0p5", "noniid_alpha_0p1"], SEEDS))
        require(set(zip(final.model, final.algorithm, final.scenario, final.seed)) == expected_grid,
                "Unexpected FL configurations")
        manifest = read_json(self.root / "results_v2/manifests/checkpoint_manifest_v2.json")
        require(len(manifest["checkpoints"]) == 108, "FL checkpoint manifest is incomplete")
        for item in manifest["checkpoints"]:
            require(sha(self.root / item["path"]) == item["checkpoint_sha256"], "FL checkpoint changed")
        for model, count in MODEL_COUNTS.items():
            for seed in SEEDS:
                instance = self.functions["make_model"](model, seed)
                require(sum(parameter.numel() for parameter in instance.parameters()) == count,
                        "Parameter count mismatch for " + model)
                require(instance(data["training"]["X"][:3]).shape == (3,), "Logit shape mismatch")
                expected = set(final.loc[(final.model == model) & (final.seed == seed), "initial_state_sha256"])
                require(expected == {self.functions["state_hash"](instance.state_dict())}, "Initialization mismatch")
        inventory = {path.relative_to(self.root).as_posix(): sha(path) for path in self.protected_paths()}
        atomic_json(self.output / "manifests/protected_before.json", inventory)
        lock = {"experiment_identity": identity_hash(candidate), "created_utc": datetime.now(timezone.utc).isoformat(),
                "status": "LOCKED_BEFORE_BASELINE_TRAINING", "identity": candidate}
        atomic_json(lock_path, lock)
        print(f"Preflight PASS: 12 initializations matched, {len(inventory)} protected files", flush=True)
        return lock

    def preservation(self):
        inventory = read_json(self.output / "manifests/protected_before.json")
        for path, expected in inventory.items():
            require(sha(self.root / path) == expected, "Existing research artifact changed: " + path)
        return len(inventory)

    def paths(self, model, seed):
        run_id = f"{model}_Centralized_seed{seed}"
        return run_id, {"checkpoint": self.output / "checkpoints" / (run_id + ".pt"),
                        "log": self.output / "metrics/runs" / (run_id + ".csv"),
                        "predictions": self.output / "predictions/monitoring" / (run_id + ".csv"),
                        "receipt": self.output / "receipts" / (run_id + ".json")}

    def validate_run(self, model, seed, samples, lock):
        run_id, paths = self.paths(model, seed)
        receipt = read_json(paths["receipt"])
        require(receipt["status"] == "COMPLETE" and receipt["run_id"] == run_id
                and receipt["experiment_identity"] == lock["experiment_identity"], "Invalid completed-run identity")
        for key in ["checkpoint", "log", "predictions"]:
            require(sha(paths[key]) == receipt["sha256"][key], "Completed run hash mismatch: " + str(paths[key]))
        checkpoint = torch.load(paths["checkpoint"], map_location="cpu", weights_only=True)
        require(checkpoint["experiment_identity"] == lock["experiment_identity"]
                and checkpoint["model"] == model and checkpoint["seed"] == seed
                and checkpoint["epochs"] == 200 and checkpoint["optimizer_steps"] == 8000
                and checkpoint["sample_presentations"] == 252000, "Checkpoint budget/identity mismatch")
        instance = self.functions["make_model"](model, seed)
        require(self.functions["state_hash"](instance.state_dict()) == checkpoint["initial_state_sha256"],
                "Checkpoint initialization mismatch")
        instance.load_state_dict(checkpoint["state_dict"], strict=True)
        require(self.functions["state_hash"](instance.state_dict()) == checkpoint["state_sha256"],
                "Checkpoint state hash mismatch")
        metrics, scores, logits = self.functions["infer"](instance, samples["X"], samples["y"])
        np.testing.assert_array_equal(scores, checkpoint["monitoring_scores"].numpy())
        assert_frame_values(read_csv(paths["predictions"]), prediction_frame(run_id, seed, samples, scores, logits))
        history = read_csv(paths["log"])
        require(len(history) == 100 and history.block.tolist() == list(range(1, 101)), "Incomplete block history")
        require(history.optimizer_steps.tolist() == list(range(80, 8001, 80)), "Optimizer budget mismatch")
        require(history.sample_presentations.tolist() == list(range(2520, 252001, 2520)), "Exposure budget mismatch")
        require(history.epoch.tolist() == list(range(2, 201, 2)), "Epoch history mismatch")
        require(history.run_id.eq(run_id).all() and history.seed.eq(seed).all()
                and history.model.eq(model).all(), "History identity mismatch")
        require(history.state_sha256.iloc[-1] == checkpoint["state_sha256"], "Final log state differs")
        for name in METRICS:
            stored = checkpoint["monitoring_metrics"][name]
            actual = metrics[name]
            if stored is None:
                require(math.isnan(actual), "Undefined checkpoint metric changed")
            else:
                require(math.isclose(stored, actual, rel_tol=1e-12, abs_tol=1e-12), "Checkpoint metric mismatch")
            logged = history["monitoring_" + name].iloc[-1]
            require(np.isclose(logged, actual, rtol=1e-12, atol=1e-12, equal_nan=True), "Final history metric mismatch")
        return {"run_id": run_id, "model": model, "seed": seed, **metrics,
                "training_compute_seconds": receipt["training_compute_seconds"],
                "run_runtime_seconds": receipt["run_runtime_seconds"]}

    def train_one(self, model, seed, data, lock):
        run_id, paths = self.paths(model, seed)
        if paths["receipt"].exists():
            row = self.validate_run(model, seed, data["monitoring"], lock)
            print("Verified cached run " + run_id, flush=True)
            return row
        instance = self.functions["make_model"](model, seed)
        initial_hash = self.functions["state_hash"](instance.state_dict())
        started = time.perf_counter()
        training_seconds = 0.0
        rows = []
        partial = paths["log"].with_suffix(".csv.partial")
        with partial.open("w", encoding="utf-8", newline="") as stream:
            for block in range(1, 101):
                block_started = time.perf_counter()
                training_started = time.perf_counter()
                trained = self.functions["train_client"](
                    model, instance.state_dict(), data["training"], seed,
                    "centralized", "pooled", block, "Centralized", TRAIN_CONFIG)
                instance.load_state_dict(trained["state"], strict=True)
                training_seconds += time.perf_counter() - training_started
                require(trained["tau"] == 80 and trained["n"] == 1260, "Actual block budget mismatch")
                metrics, scores, logits = self.functions["infer"](
                    instance, data["monitoring"]["X"], data["monitoring"]["y"])
                state_hash = self.functions["state_hash"](instance.state_dict())
                row = {"run_id": run_id, "model": model, "seed": seed, "block": block, "epoch": block * 2,
                       "optimizer_steps": block * 80, "sample_presentations": block * 2520,
                       "training_weighted_bce": trained["weighted_bce"], "state_sha256": state_hash,
                       **{"monitoring_" + key: value for key, value in metrics.items()},
                       "block_seconds": time.perf_counter() - block_started}
                frame = pd.DataFrame([row])
                frame.to_csv(stream, index=False, header=not rows, float_format="%.17g")
                stream.flush()
                rows.append(row)
                if block % 25 == 0:
                    print(f"  {run_id} block {block}/100", flush=True)
        checkpoint = {"schema_version": 1, "run_id": run_id, "method": "Centralized", "model": model,
                      "seed": seed, "epochs": 200, "blocks": 100, "optimizer_steps": 8000,
                      "sample_presentations": 252000, "state_dict": self.functions["clone_state"](instance.state_dict()),
                      "initial_state_sha256": initial_hash, "state_sha256": state_hash,
                      "feature_order": FEATURES, "configuration": PROTOCOL,
                      "experiment_identity": lock["experiment_identity"],
                      "input_sha256": lock["identity"]["inputs"], "monitoring_metrics": clean(metrics),
                      "monitoring_scores": torch.from_numpy(scores.copy()),
                      "provenance": {"test_accessed_during_training": False, "checkpoint_epoch": 200}}
        temporary = paths["checkpoint"].with_suffix(".pt.tmp")
        torch.save(checkpoint, temporary)
        os.replace(temporary, paths["checkpoint"])
        os.replace(partial, paths["log"])
        atomic_csv(paths["predictions"], prediction_frame(run_id, seed, data["monitoring"], scores, logits))
        hashes = {key: sha(paths[key]) for key in ["checkpoint", "log", "predictions"]}
        receipt = {"status": "COMPLETE", "run_id": run_id, "experiment_identity": lock["experiment_identity"],
                   "training_compute_seconds": training_seconds, "run_runtime_seconds": time.perf_counter() - started,
                   "sha256": hashes, "completed_utc": datetime.now(timezone.utc).isoformat()}
        atomic_json(paths["receipt"], receipt)
        return self.validate_run(model, seed, data["monitoring"], lock)

    def train(self):
        lock = self.lock()
        self.preservation()
        rows = []
        with AccessGuard(self.root, self.output) as guard:
            data, _ = load_training_inputs(self.root)
            for number, (model, seed) in enumerate(itertools.product(MODEL_COUNTS, SEEDS), 1):
                print(f"[{number:02d}/12] {model} seed {seed}", flush=True)
                rows.append(self.train_one(model, seed, data, lock))
            atomic_csv(self.output / "metrics/monitoring_per_seed.csv", pd.DataFrame(rows))
            atomic_json(self.output / "reports/training_access_audit.json",
                        {"read_paths": sorted(guard.reads), "test_reads": sorted(guard.test_reads),
                         "test_gate_closed": True})
        self.preservation()
        print("Training complete: 12 verified final checkpoints", flush=True)

    def completed_runs(self):
        lock = self.lock()
        data, pipeline = load_training_inputs(self.root)
        rows = [self.validate_run(model, seed, data["monitoring"], lock)
                for model, seed in itertools.product(MODEL_COUNTS, SEEDS)]
        return lock, data, pipeline, pd.DataFrame(rows)

    def evaluate(self):
        lock, data, pipeline, final = self.completed_runs()
        self.preservation()
        selected = read_json(self.root / "results_v2/evaluation/selection/model_selection_v2.json")
        require((selected["selected_model"], selected["selected_algorithm"], selected["selected_scenario"])
                == ("ResMLP", "FedProx", "iid"), "The existing FL comparison target changed")
        frozen = []
        for model, seed in itertools.product(MODEL_COUNTS, SEEDS):
            run_id, paths = self.paths(model, seed)
            frozen.append({"run_id": run_id, "model": model, "seed": seed,
                           "checkpoint_sha256": sha(paths["checkpoint"])})
        # This manifest is persisted before the test gate opens.
        atomic_json(self.output / "manifests/evaluation_lock.json", {
            "experiment_identity": lock["experiment_identity"], "checkpoints": frozen,
            "internal_architecture": "ResMLP", "internal_seeds": list(SEEDS),
            "fl_target": "ResMLP/FedProx/IID", "epochs": 200, "threshold": 0.5,
            "status": "DESCRIPTIVE_POST_REVIEW_FIXED_COMPARISON",
        })
        rows, predictions = [], []
        with AccessGuard(self.root, self.output, allow_test=True) as guard:
            protocol = read_json(self.root / "results_v2/evaluation/configs/evaluation_protocol_v2.json")
            path = self.root / "data/processed/test_raw.csv"
            require(sha(path) == protocol["test_expected_sha256"], "Fixed internal-test hash mismatch")
            raw = pd.read_csv(path, usecols=["SEQN", "IDA", *FEATURES])
            splits = read_json(self.root / "data/splits/splits.json")["splits"]
            require(len(raw) == 351 and raw.SEQN.is_unique and raw.SEQN.tolist() == splits["test"]["SEQN"],
                    "Internal-test participant membership/order mismatch")
            require(raw.IDA.isin([0, 1]).all() and int(raw.IDA.sum()) == 20, "Internal-test labels changed")
            for name in ["training", "monitoring"]:
                require(not set(raw.SEQN).intersection(data[name]["SEQN"]), "Internal-test split overlap")
            monitor_raw = pd.read_csv(self.root / "data/processed/monitoring_raw.csv", usecols=FEATURES)
            np.testing.assert_array_equal(self.functions["frozen_transform"](monitor_raw, pipeline),
                                          data["monitoring"]["X"].numpy())
            samples = {"X": torch.from_numpy(self.functions["frozen_transform"](raw, pipeline)),
                       "y": torch.from_numpy(raw.IDA.to_numpy(np.float32)), "SEQN": raw.SEQN.to_numpy()}
            for seed in SEEDS:
                run_id, paths = self.paths("ResMLP", seed)
                checkpoint = torch.load(paths["checkpoint"], map_location="cpu", weights_only=True)
                model = self.functions["make_model"]("ResMLP", seed)
                model.load_state_dict(checkpoint["state_dict"], strict=True)
                metrics, scores, logits = self.functions["infer"](model, samples["X"], samples["y"])
                rows.append({"run_id": run_id, "model": "ResMLP", "seed": seed, "method": "Centralized",
                             "evaluation_status": PROTOCOL["evaluation_status"], **metrics})
                prediction = prediction_frame(run_id, seed, samples, scores, logits)
                atomic_csv(self.output / "predictions/internal" / (run_id + ".csv"), prediction)
                predictions.append(prediction)
            atomic_json(self.output / "reports/internal_access_audit.json", {
                "all_twelve_checkpoints_frozen_before_test_read": True,
                "read_paths": sorted(guard.reads), "test_reads": sorted(guard.test_reads),
                "evaluation_status": PROTOCOL["evaluation_status"],
            })
        atomic_csv(self.output / "metrics/monitoring_per_seed.csv", final)
        atomic_csv(self.output / "metrics/internal_per_seed.csv", pd.DataFrame(rows))
        atomic_csv(self.output / "predictions/internal_predictions.csv", pd.concat(predictions, ignore_index=True))
        self.preservation()
        print("Evaluation complete: twelve monitoring baselines and three internal ResMLP baselines", flush=True)

    def report_frames(self):
        final = read_csv(self.output / "metrics/monitoring_per_seed.csv")
        require(len(final) == 12 and set(zip(final.model, final.seed)) == set(itertools.product(MODEL_COUNTS, SEEDS)),
                "Monitoring summaries require all twelve fixed baselines")
        central = final[["model", "seed", *METRICS]].rename(columns={key: "centralized_" + key for key in METRICS})
        fl = read_csv(self.root / FL_FINAL)
        comparison = fl[["run_id", "model", "algorithm", "scenario", "seed", "total_local_steps",
                         *["monitoring_" + key for key in METRICS]]].rename(
                             columns={"monitoring_" + key: "fl_" + key for key in METRICS})
        comparison = comparison.merge(central, on=["model", "seed"], validate="many_to_one")
        require(len(comparison) == 108, "Missing FL-baseline comparison pairs")
        comparison["fl_optimizer_steps"] = comparison.pop("total_local_steps") * 100
        comparison["centralized_optimizer_steps"] = 8000
        for metric in METRICS:
            comparison["delta_" + metric] = comparison["fl_" + metric] - comparison["centralized_" + metric]
        internal = read_csv(self.output / "metrics/internal_per_seed.csv")
        require(len(internal) == 3 and set(internal.seed) == set(SEEDS)
                and internal.model.eq("ResMLP").all(), "Incomplete ResMLP internal evaluation")
        old = read_csv(self.root / FL_TEST)
        require(len(old) == 3 and set(old.seed) == set(SEEDS) and old.model.eq("ResMLP").all()
                and old.algorithm.eq("FedProx").all() and old.scenario.eq("iid").all(),
                "Unexpected saved FL internal comparison")
        old["method"] = "ResMLP/FedProx/IID"
        combined = pd.concat([internal, old], ignore_index=True)
        internal_pairs = old[["seed", *METRICS]].rename(columns={key: "fl_" + key for key in METRICS}).merge(
            internal[["seed", *METRICS]].rename(columns={key: "centralized_" + key for key in METRICS}),
            on="seed", validate="one_to_one")
        for metric in METRICS:
            internal_pairs["delta_" + metric] = internal_pairs["fl_" + metric] - internal_pairs["centralized_" + metric]
        return {
            "metrics/centralized_monitoring_summary.csv": summarize(final, ["model"]),
            "metrics/fl_vs_centralized_per_seed.csv": comparison,
            "metrics/fl_vs_centralized_summary.csv": summarize(comparison, ["model", "algorithm", "scenario"],
                                                              ["delta_" + name for name in METRICS]),
            "metrics/internal_comparison_per_seed.csv": internal_pairs,
            "metrics/internal_comparison_summary.csv": summarize(combined, ["method"]),
        }

    def report(self):
        self.lock()
        frames = self.report_frames()
        for name, frame in frames.items():
            atomic_csv(self.output / name, frame)
        central = frames["metrics/centralized_monitoring_summary.csv"]
        internal = frames["metrics/internal_comparison_summary.csv"]
        atomic_csv(self.output / "tables/table_centralized_monitoring.csv", compact_table(central, "model"))
        atomic_csv(self.output / "tables/table_resmlp_internal.csv", compact_table(internal, "method"))
        tables = [
            ("table_centralized_monitoring.tex", central, "model",
             "Centralized monitoring performance after 200 epochs. Three-seed means and sample SDs.", "tab:centralized"),
            ("table_resmlp_internal.tex", internal, "method",
             "Descriptive internal comparison of the fixed ResMLP models. Three training seeds.", "tab:centralized-internal"),
        ]
        for filename, frame, label, caption, reference in tables:
            text = latex_table(frame, label, caption, reference)
            (self.output / "tables" / filename).write_text(text, encoding="utf-8")
        baseline_rows = []
        for row in central.itertuples():
            baseline_rows.append(f"{row.model.replace('_', '-')}: P={row.precision_mean:.4f}, "
                                 f"R={row.recall_mean:.4f}, F1={row.f1_mean:.4f} +/- {row.f1_sd:.4f}, "
                                 f"loss={row.log_loss_mean:.6f}")
        selected_fl = internal.loc[internal.method == "ResMLP/FedProx/IID"].iloc[0]
        selected_central = internal.loc[internal.method == "Centralized"].iloc[0]
        runtime = read_csv(self.output / "metrics/monitoring_per_seed.csv")
        training_total = runtime.training_compute_seconds.sum()
        execution_total = runtime.run_runtime_seconds.sum()
        summary = (
            "CENTRALIZED BASELINE RESULTS\n\n" + "\n".join(baseline_rows) + "\n\n"
            f"Training-compute total: {training_total:.3f} seconds. "
            f"Recorded run-runtime total: {execution_total:.3f} seconds.\n"
            "These timings concern the present execution and include the documented implementation overhead. "
            "Historical FL timing differences also reflect execution-date and environment differences.\n\n"
            "ENGLISH METHODS\n"
            "Centralized baselines used the same frozen training participants, predictors, scaler, "
            "architecture-specific initializations, class weight, and SGD settings. Each of four "
            "architectures was trained with three seeds for 200 epochs in 100 two-epoch blocks. "
            "This yielded 8,000 optimizer steps and 252,000 sample presentations per run. "
            "Monitoring used the final epoch-200 checkpoint and a fixed threshold of 0.50. "
            "The three ResMLP checkpoints were then evaluated on the fixed internal sample.\n\n"
            "ENGLISH INTERNAL RESULTS\n"
            f"Centralized ResMLP achieved internal F1 {selected_central.f1_mean:.4f} "
            f"(SD {selected_central.f1_sd:.4f}), precision {selected_central.precision_mean:.4f}, "
            f"and recall {selected_central.recall_mean:.4f}. The previously selected "
            f"ResMLP/FedProx/IID achieved F1 {selected_fl.f1_mean:.4f}, "
            f"precision {selected_fl.precision_mean:.4f}, and recall {selected_fl.recall_mean:.4f}. "
            "These fixed comparisons describe the observed sample and training-seed variation.\n\n"
            "BAHASA INDONESIA METODE\n"
            "Baseline terpusat menggunakan peserta latih, prediktor, scaler beku, inisialisasi "
            "setiap arsitektur, bobot kelas, dan pengaturan SGD yang sama. Empat arsitektur "
            "masing-masing dilatih dengan tiga seed selama 200 epoch dalam 100 blok dua epoch. "
            "Setiap run mencakup 8.000 langkah optimizer dan 252.000 presentasi sampel. "
            "Evaluasi monitoring menggunakan checkpoint epoch 200 dan ambang tetap 0,50. "
            "Tiga checkpoint ResMLP kemudian dievaluasi pada sampel uji internal tetap.\n\n"
            "BAHASA INDONESIA HASIL INTERNAL\n"
            f"ResMLP terpusat mencapai F1 internal {selected_central.f1_mean:.4f} "
            f"(SD {selected_central.f1_sd:.4f}), presisi {selected_central.precision_mean:.4f}, "
            f"dan recall {selected_central.recall_mean:.4f}. ResMLP/FedProx/IID yang telah "
            f"dipilih sebelumnya mencapai F1 {selected_fl.f1_mean:.4f}, presisi "
            f"{selected_fl.precision_mean:.4f}, dan recall {selected_fl.recall_mean:.4f}. "
            "Perbandingan tetap ini menggambarkan sampel yang diamati dan variasi seed pelatihan.\n\n"
            "INTERPRETATION AND PROVENANCE\n"
            "Baseline additions were specified after conference review. They provide a pooled-data "
            "reference for the fixed FL configurations. Internal-test records had been examined "
            "previously, and these evaluations are descriptive. Monitoring contains eight IDA cases. "
            "Training seeds share the same participants. Matched epochs give different optimizer-step "
            "counts across pooled and federated batches. The pooled reference is reused across "
            "scenarios and is not an additional independent run for each comparison.\n"
        )
        (self.output / "reports/baseline_summary.txt").write_text(summary, encoding="utf-8")
        print("CSV, LaTeX tables, and bilingual interpretation written", flush=True)

    def verify(self):
        lock, data, pipeline, rows = self.completed_runs()
        assert_frame_values(read_csv(self.output / "metrics/monitoring_per_seed.csv"), rows)
        for filename, expected in self.report_frames().items():
            assert_frame_values(read_csv(self.output / filename), expected)
        require(len(read_csv(self.output / "metrics/fl_vs_centralized_summary.csv")) == 36,
                "Configuration comparison summary must contain 36 rows")
        require(not read_json(self.output / "reports/training_access_audit.json")["test_reads"],
                "Training read internal-test payload")
        evaluation_lock = read_json(self.output / "manifests/evaluation_lock.json")
        require(evaluation_lock["experiment_identity"] == lock["experiment_identity"]
                and len(evaluation_lock["checkpoints"]) == 12, "Incomplete evaluation freeze")
        for item in evaluation_lock["checkpoints"]:
            _, paths = self.paths(item["model"], item["seed"])
            require(sha(paths["checkpoint"]) == item["checkpoint_sha256"], "Checkpoint changed after test gate opened")
        monitoring_records = sum(len(read_csv(self.paths(model, seed)[1]["predictions"]))
                                 for model, seed in itertools.product(MODEL_COUNTS, SEEDS))
        require(monitoring_records == 1680, "Expected 1,680 final monitoring predictions")
        internal = read_csv(self.output / "predictions/internal_predictions.csv")
        require(len(internal) == 1053 and internal.groupby("seed").SEQN.nunique().to_dict()
                == {seed: 351 for seed in SEEDS}, "Expected 1,053 paired internal predictions")
        metrics = read_csv(self.output / "metrics/internal_per_seed.csv")
        raw_path = self.root / "data/processed/test_raw.csv"
        expected_test = read_json(self.root / "results_v2/evaluation/configs/evaluation_protocol_v2.json")["test_expected_sha256"]
        with AccessGuard(self.root, self.output, allow_test=True):
            require(sha(raw_path) == expected_test, "Internal-test payload changed")
            raw = pd.read_csv(raw_path, usecols=["SEQN", "IDA", *FEATURES])
        x = torch.from_numpy(self.functions["frozen_transform"](raw, pipeline))
        y = torch.from_numpy(raw.IDA.to_numpy(np.float32))
        samples = {"X": x, "y": y, "SEQN": raw.SEQN.to_numpy()}
        for seed in SEEDS:
            run_id, paths = self.paths("ResMLP", seed)
            checkpoint = torch.load(paths["checkpoint"], map_location="cpu", weights_only=True)
            model = self.functions["make_model"]("ResMLP", seed)
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            actual, scores, logits = self.functions["infer"](model, x, y)
            expected_predictions = prediction_frame(run_id, seed, samples, scores, logits)
            assert_frame_values(internal.loc[internal.seed == seed].reset_index(drop=True), expected_predictions)
            assert_frame_values(read_csv(self.output / "predictions/internal" / (run_id + ".csv")), expected_predictions)
            saved = metrics.loc[metrics.seed == seed].iloc[0]
            for name in [*METRICS, "tp", "fp", "fn", "tn"]:
                require(np.isclose(saved[name], actual[name], rtol=1e-12, atol=1e-12, equal_nan=True),
                        "Internal metric does not reproduce from checkpoint: " + name)
        protected_count = self.preservation()
        outputs = {path.relative_to(self.output).as_posix(): sha(path)
                   for path in sorted(self.output.rglob("*"))
                   if path.is_file() and path.name not in {"process.lock", "verification.json", "output_manifest.json", "last_failure.json"}}
        atomic_json(self.output / "manifests/output_manifest.json", outputs)
        verification = {
            "status": "PASS", "experiment_identity": lock["experiment_identity"],
            "completed_runs": 12, "checkpoints_reloaded": 12, "monitoring_block_records": 1200,
            "monitoring_predictions": monitoring_records, "internal_resmlp_checkpoints": 3,
            "internal_prediction_records": len(internal), "unique_internal_participants": 351,
            "fl_comparison_rows": 108, "fl_configuration_summaries": 36,
            "protected_files_verified": protected_count, "all_runs_epochs": 200,
            "all_runs_optimizer_steps": 8000, "all_runs_sample_presentations": 252000,
            "training_test_payload_reads": 0, "evaluation_status": PROTOCOL["evaluation_status"],
            "training_compute_seconds": float(rows.training_compute_seconds.sum()),
            "recorded_run_runtime_seconds": float(rows.run_runtime_seconds.sum()),
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_json(self.output / "reports/verification.json", verification)
        print(json.dumps(verification, indent=2), flush=True)


def summarize(frame, keys, metrics=METRICS):
    result = []
    grouper = keys[0] if len(keys) == 1 else keys
    for group, records in frame.groupby(grouper, sort=False):
        values = (group,) if len(keys) == 1 else group
        row = dict(zip(keys, values))
        require(len(records) == 3 and set(records.seed) == set(SEEDS), "Summary requires three matched seeds")
        row["n_seeds"] = 3
        for metric in metrics:
            defined = records[metric].dropna()
            row[metric + "_mean"] = float(defined.mean()) if len(defined) else None
            row[metric + "_sd"] = float(defined.std(ddof=1)) if len(defined) > 1 else None
            row[metric + "_n_defined"] = len(defined)
        result.append(row)
    return pd.DataFrame(result)


def compact_table(frame, label):
    fields = [label, "n_seeds"]
    for name in ["precision", "recall", "f1", "log_loss"]:
        fields.extend([name + "_mean", name + "_sd", name + "_n_defined"])
    return frame[fields].copy()


def latex_table(frame, label, caption, reference):
    def formatted(row, metric):
        mean, deviation = row[metric + "_mean"], row[metric + "_sd"]
        if pd.isna(mean) or pd.isna(deviation):
            return "--"
        return f"${mean:.3f}\\pm{deviation:.3f}$"

    lines = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             "\\caption{" + caption + "}\\label{" + reference + "}",
             r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r"Model & P & R & F1 & Loss\\", r"\midrule"]
    for _, row in frame.iterrows():
        name = str(row[label]).replace("_", "-")
        if name == "Centralized":
            name = "Centralized ResMLP"
        lines.append(name + " & " + " & ".join(formatted(row, metric)
                                               for metric in ["precision", "recall", "f1", "log_loss"]) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


@contextmanager
def process_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "process.lock"
    owner = {"pid": os.getpid(), "process_started": psutil.Process().create_time(), "host": socket.gethostname()}
    if path.exists():
        previous = read_json(path)
        require(previous["host"] == owner["host"], "Baseline lock belongs to another host")
        running = False
        if psutil.pid_exists(previous["pid"]):
            try:
                running = psutil.Process(previous["pid"]).create_time() == previous["process_started"]
            except psutil.NoSuchProcess:
                running = False
        require(not running, "Another baseline process holds the output lock")
        path.unlink()
    with path.open("x", encoding="utf-8") as stream:
        json.dump(owner, stream)
    try:
        yield
    finally:
        if path.exists() and read_json(path) == owner:
            path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["preflight", "train", "evaluate", "report", "verify", "all"], default="all")
    args = parser.parse_args()
    configure_cpu()
    lock_acquired = False
    try:
        with process_lock(OUTPUT):
            lock_acquired = True
            baseline = Baseline()
            stages = ["preflight", "train", "evaluate", "report", "verify"] if args.stage == "all" else [args.stage]
            for stage in stages:
                getattr(baseline, stage)()
            failure = OUTPUT / "reports/last_failure.json"
            if failure.exists():
                failure.unlink()
    except (Exception, KeyboardInterrupt) as error:
        failure = OUTPUT / "reports/last_failure.json"
        if lock_acquired and failure.parent.exists():
            atomic_json(failure, {"stage": args.stage, "error": type(error).__name__, "message": str(error),
                                  "utc": datetime.now(timezone.utc).isoformat()})
        print(f"Baseline stopped: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
