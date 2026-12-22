"""Frozen, author-specified temporal validation for Notebook 04.f."""

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import torch

import deployment_selection_v2 as v2


ROOT = v2.ROOT
OUT = ROOT / "results_v2/external_temporal_validation"
NOTEBOOK = "notebooks/04.f_External_Temporal_Validation_V2.ipynb"
VERSION = "04.f-v2"
CHECKPOINT = "results_v2/checkpoints/training/ResMLP_FedProx_iid_seed42.pt"
RUN_ID = "ResMLP_FedProx_iid_seed42"
FEATURES = ["RIDAGEYR", "RIAGENDR", "LBXRBCSI", "LBXMCVSI", "LBXRDW", "LBXWBCSI", "LBXPLTSI", "LBXMPSI"]
NUMERIC = [name for name in FEATURES if name != "RIAGENDR"]
EXTERNAL = ROOT / "data/external/nhanes_cross_cycle"
CYCLES = {"2015_2016": {"suffix": "I", "period": "2015–2016", "year": 2015, "historical_n": 1060, "historical_ida": 130},
          "2021_2023": {"suffix": "L", "period": "2021–2023", "year": 2021, "historical_n": 974, "historical_ida": 92}}
COMPONENTS = ["DEMO", "CBC", "FERTIN", "HSCRP"]
BOOTSTRAPS = 2000
BOOTSTRAP_SEED = 420411
EXPOSURE = "Exploratory external temporal validation on previously examined NHANES cohorts."
AUTHORITY = "Author-specified provisional configuration, frozen before this evaluation run."
INTERVAL_CAUTION = "Exploratory participant-level uncertainty intervals, not nationally representative survey-design intervals."
TITLE = "Federated Learning for Iron-Deficiency Anemia Screening: Effects of Client Heterogeneity and Model Architecture"
BOUNDARY = ("The conference study concludes with exploratory external temporal validation. Website integration "
            "is reserved for subsequent undergraduate thesis work and is not claimed as a completed contribution in this paper.")
check = v2.check
sha = v2.sha
read_json = v2.json_in


def write_json(path, value):
    v2.json_out(path, value)


def save(frame, relative):
    frame.to_csv(OUT / relative, index=False)


def report(name, title, body):
    v2.report(OUT, name, title, body)


def freeze_evaluation():
    """Persist the model/protocol lock before any external outcome file is parsed."""
    for name in ["configs", "data_audit", "metrics", "predictions", "tables", "figures", "reports", "manifests"]:
        (OUT / name).mkdir(parents=True, exist_ok=True)
    required = [CHECKPOINT, v2.CHECKPOINTS, v2.TRAIN_LOCK, v2.TRAIN_PROTOCOL, v2.PIPELINE, v2.CONTRACT,
                v2.PREP_MANIFEST, v2.NB03, v2.ARCHITECTURES, v2.HISTORICAL,
                "results_v2/deployment_selection/policy_revision/selection/provisional_deployment_recommendation_v2.json"]
    check(all((ROOT / name).is_file() for name in required), "Critical frozen V2 artifact is missing")
    identity = read_json(ROOT / v2.TRAIN_LOCK)
    entry = next(row for row in read_json(ROOT / v2.CHECKPOINTS)["checkpoints"] if row["run_id"] == RUN_ID)
    check(entry["path"] == CHECKPOINT and sha(ROOT / CHECKPOINT) == entry["checkpoint_sha256"],
          "Selected checkpoint SHA-256 mismatch")
    pipeline, contract = read_json(ROOT / v2.PIPELINE), read_json(ROOT / v2.CONTRACT)
    check(pipeline["feature_order"] == contract["feature_order"] == FEATURES
          and not set(FEATURES) & set(contract["forbidden"])
          and pipeline["numeric_features"] == NUMERIC and pipeline["sex_mapping"] == {"1": 0, "2": 1}
          and pipeline["fit_scope"] == "fixed training only" and pipeline["training_sample_n"] == 1260
          and not any(pipeline[name] for name in ["imputation", "clipping", "resampling"])
          and all(sha(ROOT / name) == identity["inputs"][name] for name in [v2.PIPELINE, v2.CONTRACT]),
          "Frozen preprocessing or feature contract mismatch")
    v2.fixed_threads()
    definitions = v2.frozen_functions(read_json(ROOT / v2.NB03)["cells"], identity)
    checkpoint = torch.load(ROOT / CHECKPOINT, map_location="cpu", weights_only=True)
    expected = {"model": "ResMLP", "algorithm": "FedProx", "scenario": "iid", "seed": 42, "final_round": 100,
                "run_id": RUN_ID, "feature_order": FEATURES, "architecture_identifier": "ResMLP"}
    check(all(checkpoint[key] == value for key, value in expected.items())
          and checkpoint["configuration"] == identity["config"] == read_json(ROOT / v2.TRAIN_PROTOCOL)
          and checkpoint["configuration"]["fedprox_mu"] == .01 and checkpoint["configuration"]["threshold"] == .5
          and definitions["state_hash"](checkpoint["state_dict"]) == checkpoint["state_sha256"] == entry["state_sha256"],
          "Selected model metadata or state hash mismatch")
    model = definitions["ResidualMLP"]().cpu().eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    n_parameters = sum(p.numel() for p in model.parameters())
    check(n_parameters == checkpoint["parameter_count"] == 2945
          and all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in model.state_dict().values()),
          "Architecture, precision or finite-parameter gate failed")
    historical = read_json(ROOT / v2.HISTORICAL)
    check((historical["selected_model"], historical["selected_algorithm"], historical["selected_scenario"])
          == ("ResMLP", "FedProx", "iid"), "Historical monitoring provenance differs")
    proposed = read_json(ROOT / required[-1])
    check(proposed["approved"] is False and proposed["performance_first_conditional_candidate"] == "ResMLP_iid_FedProx",
          "Policy revision approval/provenance differs")
    protocol = {
        "protocol_version": VERSION, "analysis": EXPOSURE, "selection_authority": AUTHORITY,
        "configuration": {"model": "ResMLP", "algorithm": "FedProx", "scenario": "iid", "seed": 42, "round": 100, "fedprox_mu": .01},
        "threshold": .5, "positive_class": 1, "inference": "One deterministic batch per eligible external cohort; eval; inference_mode; CPU float32",
        "eligibility": {"age_inclusive": [20, 44], "sex_code": 2, "pregnancy_code": 2, "MEC_RIDSTATR": 2,
                        "label_validity": "Hb and ferritin finite > 0; CRP finite >= 0",
                        "predictor_validity": "All eight raw predictors finite; no outlier deletion or fitting"},
        "label": {"anemia_female_hb_g_dl_below": 12, "anemia_male_hb_g_dl_below": 13,
                  "inflammation_crp_mg_l_above": 5, "ferritin_ug_l_below_no_inflammation": 15,
                  "ferritin_ug_l_below_inflammation": 70, "label": "anemia AND iron deficiency",
                  "equality": "Hb=12 is nonanemic; CRP=5 uses 15; ferritin at applicable cutoff is nondeficient"},
        "uncertainty": {"confidence": .95, "proportions": "Wilson score", "bootstrap_replicates": BOOTSTRAPS,
                        "bootstrap_seed": BOOTSTRAP_SEED, "resampling": "Stratified participants within each outcome class",
                        "bootstrap_metrics": ["f1", "roc_auc", "average_precision", "mcc", "brier", "log_loss", "balanced_accuracy"],
                        "interpretation": INTERVAL_CAUTION},
        "calibration": "Five fixed equal-width probability bins; observed/expected event ratio; no refitting",
        "error_near_threshold": "Absolute probability distance <= 0.05, fixed before outcome parsing",
        "reference_population": "Frozen training participants only, with female subgroup; fixed test payload excluded",
        "shift": "(external mean - frozen training mean) / frozen training population SD",
        "new_training": False, "model_updating": False, "threshold_tuning": False,
        "new_wilcoxon": False, "website_development": False, "supervisor_approval_claimed": False,
        "survey_weighting": False, "cycles": CYCLES, "conference_scope_boundary": BOUNDARY,
    }
    frozen = {
        "protocol_version": VERSION, "selection_status": AUTHORITY, "supervisor_approved": False,
        "model_class": "ResidualMLP", **expected, "proximal_coefficient": .01,
        "checkpoint_path": CHECKPOINT, "checkpoint_sha256": entry["checkpoint_sha256"],
        "state_sha256": entry["state_sha256"], "parameter_count": n_parameters,
        "preprocessing_path": v2.PIPELINE, "preprocessing_sha256": sha(ROOT / v2.PIPELINE),
        "feature_contract_path": v2.CONTRACT, "feature_contract_sha256": sha(ROOT / v2.CONTRACT),
        "numeric_feature_order": NUMERIC, "sex_encoding": contract["sex_mapping"], "dtype": "float32", "threshold": .5,
        "architecture_source_sha256": identity["notebook_source_sha256"],
        "training_experiment_identity": identity["experiment_identity"],
        "selection_provenance": [v2.HISTORICAL, required[-1], "Explicit 04.f author instruction"],
        "historical_exposure": v2.HISTORY,
        "software": {name: importlib.metadata.version(name) for name in ["torch", "numpy", "pandas", "scipy", "scikit-learn", "matplotlib"]},
    }
    manifest = OUT / "configs/frozen_model_evaluation_manifest.json"
    protocol_path = OUT / "configs/external_validation_protocol_v2.json"
    if manifest.exists():
        existing = read_json(manifest)
        check({key: value for key, value in existing.items() if key != "frozen_before_external_outcome_read_utc"} == frozen,
              "Existing evaluation manifest differs; create a new protocol version")
        check(read_json(protocol_path) == protocol, "Existing external evaluation protocol differs")
        frozen = existing
    else:
        frozen["frozen_before_external_outcome_read_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(protocol_path, protocol)
        write_json(manifest, frozen)
    protected = {name: sha(ROOT / name) for name in required}
    for folder in [ROOT / "notebooks", ROOT / "results_v2/deployment_selection"]:
        for path in folder.rglob("*"):
            if path.is_file() and path.name != Path(NOTEBOOK).name:
                protected[path.relative_to(ROOT).as_posix()] = sha(path)
    for name in [v2.MONITOR, "data/processed/preprocessing/training.npz", "data/processed/training_raw.csv",
                 "data/processed/monitoring_raw.csv", "configs/eda_protocol.json", "configs/main_cohort.json"]:
        protected[name] = sha(ROOT / name)
    snapshot = OUT / "manifests/protected_v2_inputs_sha256.json"
    if snapshot.exists():
        check(read_json(snapshot) == protected, "Protected V2 inputs changed since evaluation freeze")
    else:
        write_json(snapshot, protected)
    report("FROZEN_MODEL_INTEGRITY_REPORT", "Integritas model dan preprocessing beku", f"""
**PASS.** Checkpoint {RUN_ID} memiliki {n_parameters} parameter float32 finite, strict load berhasil,
dan hash file serta state sesuai manifest training. Urutan delapan fitur, encoding sex,
scaler training, μ=0,01 dan threshold 0,50 cocok dengan protokol V2.

{AUTHORITY} Persetujuan formal dosen tetap provisional. Instruksi penulis pada tahap 04.f
menetapkan satu model evaluasi. Manifest disimpan sebelum pembacaan outcome temporal,
pada {frozen['frozen_before_external_outcome_read_utc']}. {EXPOSURE}
""")
    return model, protocol, frozen, protected


def audit_documentation():
    from bs4 import BeautifulSoup

    source_file = EXTERNAL / "documentation/source_inventory.json"
    entries = read_json(source_file)
    documents, hashes, sources = {}, {}, []
    for entry in entries:
        path = ROOT / entry["local_file"]
        check(path.is_relative_to(EXTERNAL / "documentation") and urlparse(entry["url"]).hostname == "wwwn.cdc.gov"
              and sha(path) == entry["sha256"], f"Official documentation integrity failed: {path}")
        documents[entry["component"]] = BeautifulSoup(path.read_bytes(), "html.parser")
        hashes[path.relative_to(ROOT).as_posix()] = entry["sha256"]
        sources.append({**entry, "verification": "SHA-256 matches cached official CDC source inventory"})
    hashes[source_file.relative_to(ROOT).as_posix()] = sha(source_file)
    tokens = {"RIDAGEYR": "age in years", "RIAGENDR": "gender", "LBXRBCSI": "million",
              "LBXMCVSI": "fl", "LBXRDW": "%", "LBXWBCSI": "1000", "LBXPLTSI": "1000",
              "LBXMPSI": "fl", "LBXHGB": "g/dl", "LBXFER": "ng/ml", "LBDFERSI": "ug/l", "LBXHSCRP": "mg/l"}
    compatibility = []
    mapping = {}
    for suffix in ["I", "J", "L"]:
        for variable, token in tokens.items():
            component = ("DEMO" if variable in FEATURES[:2] else "FERTIN" if variable in ["LBXFER", "LBDFERSI"]
                         else "HSCRP" if variable == "LBXHSCRP" else "CBC")
            heading = documents[f"{component}_{suffix}"].find(id=variable)
            check(heading is not None, f"Required official codebook field missing: {variable}_{suffix}")
            label = heading.get_text(" ", strip=True)
            normalized = label.lower().replace("µ", "u").replace("μ", "u").replace("percent", "%")
            check(token in normalized, f"Unexpected numerical unit: {label}")
            compatibility.append({"suffix": suffix, "variable": variable, "official_label": label,
                                  "unit_compatible_with_V2": True,
                                  "role": "predictor" if variable in FEATURES else "reference target only"})
            mapping[variable] = {"component": component, "role": "predictor" if variable in FEATURES else "target"}
        check(documents[f"DEMO_{suffix}"].find(id="RIDEXPRG") is not None, "Pregnancy codebook missing")
    ferritin_i = " ".join(documents["FERTIN_I"].get_text(" ", strip=True).lower().split())
    crp_j = " ".join(documents["HSCRP_J"].get_text(" ", strip=True).lower().split())
    crp_l = " ".join(documents["HSCRP_L"].get_text(" ", strip=True).lower().split())
    check("were adjusted" in ferritin_i and "forward regression" in ferritin_i,
          "CDC released ferritin adjustment could not be confirmed")
    check("0.8695" in crp_j and "0.2954" in crp_j and "23 mg/l" in crp_j,
          "CDC I-to-J assay comparison evidence changed")
    check("mg/dl" in crp_l and "mg/l" in crp_l and "0.08946" in crp_l,
          "CRP L unit/bridge documentation requires renewed review")
    harmonization = {
        "version": VERSION, "primary_target": "Same V2 operational formula on official released numerical units",
        "primary_hb": "Released LBXHGB g/dL", "primary_ferritin": "Released LBXFER ng/mL, numerically µg/L",
        "primary_crp": "Released LBXHSCRP mg/L; no new cross-assay regression in primary labels",
        "ferritin_I": "CDC already adjusted released E170 measurements forward; no double correction",
        "crp_I": "Assay differs from J; official 0.8695*x+0.2954 is limited to x<=23 mg/L",
        "crp_L": "Variable/codebook/LOD use mg/L; regression paragraph says mg/dL. No guessed intercept conversion",
        "label_audit_only": "Compare released labels against documented I bridge within domain; retain >23 unchanged with flag",
        "assay_equivalence_claim": False, "decision_basis": "Documentation audit, before 04.f cohort label reconstruction",
        "limits": "Residual measurement non-equivalence retained as a scientific limitation",
    }
    path = OUT / "configs/laboratory_harmonization_policy.json"
    if path.exists():
        check(read_json(path) == harmonization, "Harmonization policy changed after freeze")
    else:
        write_json(path, harmonization)
    write_json(OUT / "configs/cohort_eligibility_specification.json",
               read_json(OUT / "configs/external_validation_protocol_v2.json")["eligibility"])
    write_json(OUT / "configs/external_variable_mapping.json", mapping)
    save(pd.DataFrame(compatibility), "data_audit/cross_cycle_variable_compatibility.csv")
    save(pd.DataFrame(sources), "data_audit/official_document_sources.csv")
    return documents, hashes


def operational_label(hb, ferritin, crp, sex):
    """Strict operational cutoffs, with CRP equality assigned to the lower ferritin cutoff."""
    cutoff = np.where(np.asarray(sex) == 1, 13., 12.)
    ferritin_cutoff = np.where(np.asarray(crp) > 5., 70., 15.)
    return ((np.asarray(hb) < cutoff) & (np.asarray(ferritin) < ferritin_cutoff)).astype(np.int64)


def build_cohorts(document_hashes):
    inventory_path = EXTERNAL / "data_source_inventory.json"
    inventory = {entry["local_file"]: entry for entry in read_json(inventory_path)}
    hashes = {**document_hashes, inventory_path.relative_to(ROOT).as_posix(): sha(inventory_path)}
    cohorts, all_missing, schemas, audits, source_records = {}, [], [], [], []
    cohort_ids = {}
    development_ids = set(pd.read_csv(ROOT / "data/processed/training_raw.csv", usecols=["SEQN"]).SEQN)
    development_ids.update(pd.read_csv(ROOT / "data/processed/monitoring_raw.csv", usecols=["SEQN"]).SEQN)
    for cycle, spec in CYCLES.items():
        suffix = spec["suffix"]
        wanted = {"DEMO": ["SEQN", "SDDSRVYR", "RIDAGEYR", "RIAGENDR", "RIDEXPRG", "RIDSTATR",
                           "WTMEC2YR", "SDMVSTRA", "SDMVPSU"],
                  "CBC": ["SEQN", *FEATURES[2:], "LBXHGB"],
                  "FERTIN": ["SEQN", "LBXFER", "LBDFERSI"],
                  "HSCRP": ["SEQN", "LBXHSCRP", "LBDHRPLC"]}
        tables = {}
        for component in COMPONENTS:
            path = EXTERNAL / f"raw/NHANES_{cycle}/{component}_{suffix}.xpt"
            relative = path.relative_to(ROOT).as_posix()
            check(path.is_file() and relative in inventory, f"Missing source file: {relative}")
            item = inventory[relative]
            check(sha(path) == item["sha256"] and urlparse(item["url"]).hostname == "wwwn.cdc.gov",
                  f"Source hash/provenance failed: {relative}")
            # Outcome-bearing external files are first parsed after the persisted model and lab policy.
            frame = pd.read_sas(path, format="xport")
            check(set(wanted[component]) <= set(frame.columns), f"Mandatory variables missing: {component}_{suffix}")
            check(frame.SEQN.notna().all() and frame.SEQN.is_unique
                  and (frame.SEQN == frame.SEQN.astype(np.int64)).all(), f"Invalid linkage: {component}_{suffix}")
            frame["SEQN"] = frame.SEQN.astype(np.int64)
            columns = wanted[component].copy()
            if suffix == "L" and component == "CBC":
                check("WTPH2YR" in frame, "2021–2023 phlebotomy weight metadata missing")
                columns.append("WTPH2YR")
            tables[component] = frame[columns]
            hashes[relative] = item["sha256"]
            schemas.append({"cycle": cycle, "component": component, "n_rows": len(frame),
                            "n_variables": len(frame.columns), "duplicates": 0,
                            "all_required_variables_present": True})
            source_records.append(item)
        merged = tables["DEMO"]
        expected_cycle = 9 if suffix == "I" else 12
        check(merged.SDDSRVYR.eq(expected_cycle).all(), "Survey cycle coding does not match requested period")
        for component in COMPONENTS[1:]:
            merged = merged.merge(tables[component], on="SEQN", how="left", validate="one_to_one", sort=False)
        check(len(merged) == len(tables["DEMO"]) and not set(merged.SEQN) & development_ids,
              "Linkage row count changed or external IDs overlap development IDs")
        cohort_ids[cycle] = set(merged.SEQN)
        stages = [
            ("Age 20–44 inclusive", merged.RIDAGEYR.between(20, 44)),
            ("Female RIAGENDR=2", merged.RIAGENDR.eq(2)),
            ("Verified nonpregnant RIDEXPRG=2", merged.RIDEXPRG.eq(2)),
            ("MEC examined RIDSTATR=2", merged.RIDSTATR.eq(2)),
            ("Finite positive hemoglobin", np.isfinite(merged.LBXHGB) & merged.LBXHGB.gt(0)),
            ("Finite positive ferritin", np.isfinite(merged.LBXFER) & merged.LBXFER.gt(0)),
            ("Finite nonnegative CRP", np.isfinite(merged.LBXHSCRP) & merged.LBXHSCRP.ge(0)),
            ("Eight finite predictors", np.isfinite(merged[FEATURES]).all(axis=1)),
        ]
        retained = pd.Series(True, index=merged.index)
        flow = [{"cycle": cycle, "stage": "All demographic participants", "before": len(merged),
                 "excluded": 0, "retained": len(merged)}]
        for stage, mask in stages:
            if stage == "Finite positive hemoglobin":
                demographic = merged.loc[retained]
                for variable in [*FEATURES, "LBXHGB", "LBXFER", "LBXHSCRP"]:
                    values = demographic[variable]
                    all_missing.append({"cycle": cycle, "variable": variable, "n_demographic_eligible": len(values),
                                        "missing_nonfinite": int((~np.isfinite(values)).sum()),
                                        "missing_proportion": float((~np.isfinite(values)).mean()),
                                        "nonpositive_observed": int((np.isfinite(values) & values.le(0)).sum())})
            before = int(retained.sum())
            retained &= mask.fillna(False)
            flow.append({"cycle": cycle, "stage": stage, "before": before,
                         "excluded": before - int(retained.sum()), "retained": int(retained.sum())})
        frame = merged.loc[retained].copy().reset_index(drop=True)
        check(len(frame) > 0 and frame.SEQN.is_unique, f"No valid complete-case cohort for {cycle}")
        np.testing.assert_allclose(frame.LBXFER, frame.LBDFERSI, rtol=.005, atol=.005)
        frame["IDA"] = operational_label(frame.LBXHGB, frame.LBXFER, frame.LBXHSCRP, frame.RIAGENDR)
        check(set(frame.IDA) <= {0, 1} and frame.RIDEXPRG.eq(2).all() and frame.RIAGENDR.eq(2).all(),
              "Population or target coding failed")
        bridge = np.where(frame.LBXHSCRP.le(23), .8695 * frame.LBXHSCRP + .2954, frame.LBXHSCRP) if suffix == "I" else frame.LBXHSCRP
        bridged_y = operational_label(frame.LBXHGB, frame.LBXFER, bridge, frame.RIAGENDR)
        historical = ROOT / f"results/reports/external_threshold_validation/cohort_NHANES_{cycle}.csv"
        historical_columns = ["SEQN", "y_as_released", "y_primary"]
        previous = pd.read_csv(historical, usecols=historical_columns).set_index("SEQN", verify_integrity=True)
        comparison = frame.set_index("SEQN")["IDA"].to_frame().join(previous, how="outer")
        common = comparison.dropna()
        audits.append({
            "cycle": cycle, "eligible_n": len(frame), "ida_n": int(frame.IDA.sum()),
            "non_ida_n": int(len(frame) - frame.IDA.sum()), "historical_expected_n": spec["historical_n"],
            "historical_expected_ida": spec["historical_ida"], "n_difference": len(frame) - spec["historical_n"],
            "ida_difference": int(frame.IDA.sum()) - spec["historical_ida"],
            "participants_shared_with_V1": len(common),
            "participants_only_in_04f": int(comparison.IDA.notna().sum() - len(common)),
            "participants_only_in_V1": int(comparison.y_primary.notna().sum() - len(common)),
            "labels_different_from_V1_released": int(common.IDA.ne(common.y_as_released).sum()),
            "labels_different_from_V1_primary": int(common.IDA.ne(common.y_primary).sum()),
            "CRP_I_bridge_changed_labels_audit_only": int(np.sum(frame.IDA.to_numpy() != bridged_y)),
            "CRP_I_above_bridge_domain": int(frame.LBXHSCRP.gt(23).sum()) if suffix == "I" else 0,
            "CRP_below_detection_flag": int(frame.LBDHRPLC.eq(1).sum()),
            "Hb_at_12": int(frame.LBXHGB.eq(12).sum()), "CRP_at_5": int(frame.LBXHSCRP.eq(5).sum()),
            "ferritin_at_15": int(frame.LBXFER.eq(15).sum()), "ferritin_at_70": int(frame.LBXFER.eq(70).sum()),
            "primary_crp": "Released mg/L", "target_scope": "Operational laboratory target with assay limitations",
        })
        hashes[historical.relative_to(ROOT).as_posix()] = sha(historical)
        save(pd.DataFrame(flow), f"data_audit/nhanes_{cycle}_cohort_flow.csv")
        cohorts[cycle] = frame
    check(not cohort_ids["2015_2016"] & cohort_ids["2021_2023"], "External cycles contain duplicate SEQN")
    save(pd.DataFrame(all_missing), "data_audit/external_missingness_summary.csv")
    save(pd.DataFrame(schemas), "data_audit/source_schema_audit.csv")
    save(pd.DataFrame(source_records), "data_audit/raw_file_inventory.csv")
    save(pd.DataFrame(audits), "data_audit/label_definition_audit.csv")
    write_json(OUT / "manifests/external_source_sha256.json", hashes)
    return cohorts, pd.DataFrame(audits), hashes


def transform_features(frame):
    pipeline = read_json(ROOT / v2.PIPELINE)
    check(frame[FEATURES].shape[1] == 8 and frame.RIAGENDR.isin([1, 2]).all(),
          "External feature order or sex coding invalid")
    matrix = frame[FEATURES].to_numpy(np.float64)
    indices = [FEATURES.index(name) for name in NUMERIC]
    matrix[:, indices] = (matrix[:, indices] - np.array(pipeline["mean"])) / np.array(pipeline["scale"])
    matrix[:, 1] = frame.RIAGENDR.map({1: 0, 2: 1}).to_numpy()
    matrix = matrix.astype(np.float32)
    check(matrix.shape == (len(frame), 8) and np.isfinite(matrix).all(), "Frozen input tensor failed")
    return torch.from_numpy(matrix)


def predict_cohort(cycle, frame, model, frozen, external_hashes):
    tensor = transform_features(frame)
    keys = [hashlib.sha256(f"{VERSION}|{cycle}|{seqn}".encode()).hexdigest()[:20] for seqn in frame.SEQN]
    contract = {
        "cycle": cycle, "checkpoint_sha256": frozen["checkpoint_sha256"], "threshold": frozen["threshold"],
        "preprocessing_sha256": frozen["preprocessing_sha256"],
        "input_tensor_sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
        "label_sha256": hashlib.sha256(frame.IDA.to_numpy(np.int64).tobytes()).hexdigest(),
        "record_order_sha256": hashlib.sha256("|".join(keys).encode()).hexdigest(),
        "n": len(frame), "external_source_sha256": external_hashes,
    }
    path = OUT / f"predictions/frozen_predictions_{cycle}.csv"
    receipt = OUT / f"manifests/inference_receipt_{cycle}.json"
    if receipt.exists():
        saved = read_json(receipt)
        check(saved["contract"] == contract and sha(path) == saved["prediction_sha256"],
              "Saved frozen predictions or input contract changed")
        predictions = pd.read_csv(path, float_precision="round_trip")
    else:
        check(not model.training, "Model is not in evaluation mode")
        with torch.inference_mode():
            logits = model(tensor)
            probabilities = torch.sigmoid(logits)
        check(logits.shape == probabilities.shape == (len(frame),)
              and torch.isfinite(logits).all() and ((probabilities >= 0) & (probabilities <= 1)).all(),
              f"Frozen model output invalid: {cycle}")
        predictions = pd.DataFrame({
            "cycle": cycle, "record_key": keys, "logit": logits.numpy(),
            "probability": probabilities.numpy(), "prediction": probabilities.ge(.5).numpy().astype(np.int64),
            "reference_label": frame.IDA.to_numpy(np.int64),
        })
        # Promote float32 values before serialization so the file preserves their exact values.
        predictions[["logit", "probability"]] = predictions[["logit", "probability"]].astype(np.float64)
        temporary = path.with_suffix(".csv.tmp")
        predictions.to_csv(temporary, index=False)
        temporary.replace(path)
        write_json(receipt, {"contract": contract, "prediction_sha256": sha(path),
                            "inference_utc": datetime.now(timezone.utc).isoformat(),
                            "forward_calls": 1, "eval": True, "inference_mode": True,
                            "participants_predicted_once": True})
    check(predictions.record_key.tolist() == keys and predictions.record_key.is_unique
          and np.array_equal(predictions.reference_label, frame.IDA)
          and np.array_equal(predictions.prediction, predictions.probability.ge(.5).astype(np.int64)),
          "Prediction linkage, labels, or fixed threshold failed")
    return predictions


def evaluate_arrays(y, logits, probability):
    from sklearn.metrics import average_precision_score, roc_auc_score

    y, logits, probability = np.asarray(y), np.asarray(logits), np.asarray(probability)
    prediction = probability >= .5
    tp = int(np.sum((y == 1) & prediction))
    fn = int(np.sum((y == 1) & ~prediction))
    fp = int(np.sum((y == 0) & prediction))
    tn = int(np.sum((y == 0) & ~prediction))
    undefined = {}

    def ratio(numerator, denominator, metric):
        if denominator:
            return numerator / denominator
        undefined[metric] = "Zero denominator"
        return np.nan

    precision = ratio(tp, tp + fp, "precision")
    recall = ratio(tp, tp + fn, "recall")
    specificity = ratio(tn, tn + fp, "specificity")
    mcc_denominator = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    result = {
        "n": len(y), "ida_cases": int(y.sum()), "non_ida_cases": int(len(y) - y.sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall,
        "f1": ratio(2 * tp, 2 * tp + fp + fn, "f1"), "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2,
        "mcc": ratio(tp * tn - fp * fn, mcc_denominator, "mcc"),
        "brier": float(np.mean((probability - y) ** 2)),
        "log_loss": float(np.mean(np.logaddexp(0, logits) - y * logits)),
        "predicted_positive_n": int(prediction.sum()), "predicted_positive_rate": float(prediction.mean()),
        "observed_ida_proportion": float(y.mean()),
        "false_positive_proportion_among_predicted_positive": ratio(fp, tp + fp, "false_positive_proportion_among_predicted_positive"),
        "mean_probability": float(probability.mean()),
    }
    for label in (0, 1):
        present = y == label
        result[f"mean_probability_class_{label}"] = float(probability[present].mean()) if present.any() else np.nan
        if not present.any():
            undefined[f"mean_probability_class_{label}"] = "Outcome class absent"
    if len(np.unique(y)) == 2:
        result["roc_auc"] = float(roc_auc_score(y, probability))
        result["average_precision"] = float(average_precision_score(y, probability))
    else:
        result["roc_auc"] = result["average_precision"] = np.nan
        undefined.update(roc_auc="Single-class cohort", average_precision="Single-class cohort",
                         balanced_accuracy="An outcome class is absent")
    result["undefined_metric_reasons"] = json.dumps(undefined, sort_keys=True)
    return result


def wilson(successes, denominator):
    from scipy.special import ndtri

    if not denominator:
        return np.nan, np.nan
    z = float(ndtri(.975))
    p = successes / denominator
    divisor = 1 + z * z / denominator
    center = (p + z * z / (2 * denominator)) / divisor
    half = z * np.sqrt(p * (1 - p) / denominator + z * z / (4 * denominator ** 2)) / divisor
    return max(0., center - half), min(1., center + half)


def confidence_intervals(cycle, predictions, result, rng):
    rows = []
    counts = {
        "precision": (result["tp"], result["tp"] + result["fp"]),
        "recall": (result["tp"], result["tp"] + result["fn"]),
        "specificity": (result["tn"], result["tn"] + result["fp"]),
        "observed_ida_proportion": (result["ida_cases"], result["n"]),
        "predicted_positive_rate": (result["predicted_positive_n"], result["n"]),
    }
    for metric, (successes, denominator) in counts.items():
        lower, upper = wilson(successes, denominator)
        rows.append({"cycle": cycle, "metric": metric, "point_estimate": result[metric],
                     "lower_95": lower, "upper_95": upper, "method": "Wilson score 95%",
                     "successes": successes, "denominator": denominator, "bootstrap_requested": 0,
                     "bootstrap_valid": 0, "undefined_reason": "" if denominator else "Zero denominator",
                     "interpretation": INTERVAL_CAUTION})
    y = predictions.reference_label.to_numpy()
    logits = predictions.logit.to_numpy()
    scores = predictions.probability.to_numpy()
    negative, positive = (np.flatnonzero(y == label) for label in [0, 1])
    metrics = ["f1", "roc_auc", "average_precision", "mcc", "brier", "log_loss", "balanced_accuracy"]
    samples = np.empty((BOOTSTRAPS, len(metrics)))
    for iteration in range(BOOTSTRAPS):
        indices = np.concatenate([rng.choice(negative, len(negative), replace=True),
                                  rng.choice(positive, len(positive), replace=True)])
        evaluated = evaluate_arrays(y[indices], logits[indices], scores[indices])
        samples[iteration] = [evaluated[metric] for metric in metrics]
    raw = pd.DataFrame(samples, columns=metrics).assign(cycle=cycle, replicate=np.arange(1, BOOTSTRAPS + 1))
    save(raw, f"metrics/bootstrap_replicates_{cycle}.csv")
    for metric in metrics:
        valid = raw.loc[np.isfinite(raw[metric]), metric]
        lower, upper = valid.quantile([.025, .975]).to_numpy() if len(valid) else (np.nan, np.nan)
        rows.append({"cycle": cycle, "metric": metric, "point_estimate": result[metric],
                     "lower_95": lower, "upper_95": upper, "method": "Stratified participant percentile bootstrap",
                     "successes": np.nan, "denominator": len(y), "bootstrap_requested": BOOTSTRAPS,
                     "bootstrap_valid": len(valid), "undefined_reason": "" if len(valid) else "All replicates undefined",
                     "interpretation": INTERVAL_CAUTION})
    return pd.DataFrame(rows)


def evaluate_cohorts(model, frozen, cohorts, hashes):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    predictions, results, intervals = {}, [], []
    for cycle, frame in cohorts.items():
        predictions[cycle] = predict_cohort(cycle, frame, model, frozen, hashes)
        p = predictions[cycle]
        result = evaluate_arrays(p.reference_label, p.logit, p.probability)
        result.update(cycle=cycle, threshold=.5, checkpoint_id=RUN_ID)
        torch_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            torch.tensor(p.logit.to_numpy(), dtype=torch.float32),
            torch.tensor(p.reference_label.to_numpy(), dtype=torch.float32)).item()
        check(np.isclose(torch_loss, result["log_loss"], rtol=1e-6, atol=1e-7), "V2 BCE log-loss definition disagrees")
        result["torch_float32_log_loss_reference"] = torch_loss
        results.append(result)
        save(pd.DataFrame([result]), f"metrics/external_validation_{cycle}.csv")
        intervals.append(confidence_intervals(cycle, p, result, rng))
        print(f"{cycle}: evaluated {result['n']} participants and {BOOTSTRAPS} bootstrap replicates", flush=True)
    summary = pd.DataFrame(results)
    intervals = pd.concat(intervals, ignore_index=True)
    save(summary, "metrics/external_metrics_summary.csv")
    save(summary[["cycle", "n", "ida_cases", "tp", "fp", "fn", "tn"]], "metrics/external_confusion_matrices.csv")
    save(intervals, "metrics/external_metric_confidence_intervals.csv")
    return predictions, summary, intervals


def monitoring_reference():
    cp = torch.load(ROOT / CHECKPOINT, map_location="cpu", weights_only=True)
    stored = cp["final_monitoring_metrics"]
    with np.load(ROOT / v2.MONITOR, allow_pickle=False) as payload:
        y = payload["y"]
    scores = cp["monitoring_scores"].numpy()
    check(len(scores) == len(y) == 140 and int(y.sum()) == 8, "Frozen monitoring reference differs")
    row = {name.removeprefix("monitoring_"): value for name, value in stored.items()
           if name.startswith("monitoring_")}
    row.update({name: int(stored[name]) for name in ["tp", "fp", "fn", "tn"]})
    row.update(cycle="V2_monitoring_seed42", n=140, ida_cases=8, non_ida_cases=132,
               balanced_accuracy=(row["recall"] + row["specificity"]) / 2,
               observed_ida_proportion=float(y.mean()), mean_probability=float(scores.mean()),
               predicted_positive_n=row["tp"] + row["fp"],
               predicted_positive_rate=(row["tp"] + row["fp"]) / 140,
               false_positive_proportion_among_predicted_positive=row["fp"] / (row["tp"] + row["fp"]),
               mean_probability_class_0=float(scores[y == 0].mean()),
               mean_probability_class_1=float(scores[y == 1].mean()),
               checkpoint_id=RUN_ID, threshold=.5, provenance="Stored checkpoint seed-42 monitoring metrics and scores")
    return row


def population_and_errors(cohorts, predictions, metrics):
    train = pd.read_csv(ROOT / "data/processed/training_raw.csv", usecols=[*FEATURES, "IDA"])
    monitor = pd.read_csv(ROOT / "data/processed/monitoring_raw.csv", usecols=[*FEATURES, "IDA"])
    development = pd.concat([train, monitor], ignore_index=True)
    populations = {"V2_development_training_plus_monitoring": development,
                   "V2_development_female": development.loc[development.RIAGENDR.eq(2)],
                   **cohorts}
    descriptions = []
    for name, frame in populations.items():
        for variable in [*NUMERIC, "IDA"]:
            values = frame[variable]
            descriptions.append({"population": name, "variable": variable, "n": len(frame),
                                 "n_valid": int(values.notna().sum()), "mean": values.mean(),
                                 "sample_sd": values.std(), "median": values.median(),
                                 "q25": values.quantile(.25), "q75": values.quantile(.75),
                                 "female_n": int(frame.RIAGENDR.eq(2).sum())})
    descriptions = pd.DataFrame(descriptions)
    save(descriptions, "data_audit/external_population_comparison.csv")
    pipeline = read_json(ROOT / v2.PIPELINE)
    np.testing.assert_allclose(train[NUMERIC].mean(), pipeline["mean"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(train[NUMERIC].std(ddof=0), pipeline["scale"], rtol=0, atol=1e-12)
    female_train = train.loc[train.RIAGENDR.eq(2)]
    shifts = []
    missing = pd.read_csv(OUT / "data_audit/external_missingness_summary.csv")
    for cycle, frame in cohorts.items():
        for i, feature in enumerate(NUMERIC):
            female_sd = float(female_train[feature].std(ddof=0))
            shifts.append({
                "cycle": cycle, "feature": feature, "training_n": len(train), "external_n": len(frame),
                "training_mean": pipeline["mean"][i], "training_population_sd": pipeline["scale"][i],
                "external_mean": frame[feature].mean(), "external_sample_sd": frame[feature].std(),
                "external_median": frame[feature].median(), "external_q25": frame[feature].quantile(.25),
                "external_q75": frame[feature].quantile(.75),
                "training_sd_mean_shift": (frame[feature].mean() - pipeline["mean"][i]) / pipeline["scale"][i],
                "female_training_mean": female_train[feature].mean(),
                "female_training_sd_mean_shift": (frame[feature].mean() - female_train[feature].mean()) / female_sd if female_sd else np.nan,
                "missing_proportion_before_lab_exclusions": missing.loc[
                    missing.cycle.eq(cycle) & missing.variable.eq(feature), "missing_proportion"].item(),
                "scope": "Descriptive composition and measurement shift; unweighted",
            })
    shifts = pd.DataFrame(shifts)
    save(shifts, "metrics/feature_distribution_shift.csv")
    reference = monitoring_reference()
    temporal = pd.concat([pd.DataFrame([reference]), metrics], ignore_index=True)
    temporal["population_scope"] = ["Mixed-sex monitoring participants", *["Eligible nonpregnant women aged 20–44"] * len(metrics)]
    for name in ["precision", "recall", "f1", "specificity", "roc_auc", "average_precision", "brier", "log_loss"]:
        temporal[f"{name}_minus_monitoring_seed42"] = temporal[name] - reference[name]
    save(temporal, "metrics/temporal_performance_comparison.csv")

    calibration, error_rows, calibration_overall = [], [], []
    for cycle, frame in cohorts.items():
        p = predictions[cycle]
        y, scores = p.reference_label.to_numpy(), p.probability.to_numpy()
        bins = np.minimum((scores * 5).astype(int), 4)
        for bin_index in range(5):
            members = bins == bin_index
            n, events = int(members.sum()), int(y[members].sum())
            lower, upper = wilson(events, n)
            calibration.append({
                "cycle": cycle, "bin": bin_index + 1, "lower_probability": bin_index / 5,
                "upper_probability": (bin_index + 1) / 5, "n": n, "events": events,
                "mean_probability": float(scores[members].mean()) if n else np.nan,
                "observed_fraction": events / n if n else np.nan,
                "observed_wilson_lower": lower, "observed_wilson_upper": upper,
                "empty_bin_reason": "" if n else "No participants in fixed bin",
            })
        expected = float(scores.sum())
        calibration_overall.append({
            "cycle": cycle, "observed_ida_fraction": float(y.mean()), "mean_predicted_probability": float(scores.mean()),
            "observed_events": int(y.sum()), "expected_events": expected,
            "observed_to_expected_ratio": float(y.sum() / expected) if expected else np.nan,
            "observed_minus_mean_probability": float(y.mean() - scores.mean()),
            "brier": float(np.mean((scores - y) ** 2)), "recalibration_performed": False,
        })
        masks = {
            "TP": (y == 1) & p.prediction.eq(1), "FP": (y == 0) & p.prediction.eq(1),
            "FN": (y == 1) & p.prediction.eq(0), "TN": (y == 0) & p.prediction.eq(0),
            "Near fixed threshold ±0.05": np.abs(scores - .5) <= .05,
        }
        for group, mask in masks.items():
            mask = np.asarray(mask)
            for variable in ["RIDAGEYR", "LBXMCVSI", "LBXRDW", "LBXRBCSI"]:
                values = frame.loc[mask, variable]
                error_rows.append({"cycle": cycle, "error_group": group, "variable": variable,
                                   "n": len(values), "mean": values.mean(), "sample_sd": values.std(),
                                   "median": values.median(), "q25": values.quantile(.25), "q75": values.quantile(.75),
                                   "mean_probability": float(scores[mask].mean()) if mask.any() else np.nan,
                                   "reference_ida_n": int(y[mask].sum())})
    calibration, calibration_overall = pd.DataFrame(calibration), pd.DataFrame(calibration_overall)
    save(calibration, "metrics/calibration_summary.csv")
    save(calibration_overall, "metrics/calibration_overall.csv")
    save(pd.DataFrame(error_rows), "metrics/error_analysis_aggregate.csv")
    return descriptions, shifts, temporal, calibration, calibration_overall


def publication_tables(cohorts, metrics, intervals, temporal, shifts):
    lookup = metrics.set_index("cycle")
    rows_a = []
    characteristics = ["Eligible participants", "IDA cases", "Non-IDA cases", "Observed IDA proportion"]
    for text, column in zip(characteristics, ["n", "ida_cases", "non_ida_cases", "observed_ida_proportion"]):
        rows_a.append({"Characteristic": text, **{CYCLES[cycle]["period"]: lookup.loc[cycle, column] for cycle in cohorts}})
    for feature in NUMERIC:
        rows_a.append({"Characteristic": f"{feature}, mean ± SD",
                       **{CYCLES[cycle]["period"]: f"{frame[feature].mean():.2f} ± {frame[feature].std():.2f}"
                          for cycle, frame in cohorts.items()}})
    for cycle in cohorts:
        flow = pd.read_csv(OUT / f"data_audit/nhanes_{cycle}_cohort_flow.csv")
        check(flow.iloc[-1].retained == len(cohorts[cycle]), "Cohort flow and publication N disagree")
    rows_a.append({"Characteristic": "Exclusions after demographic/MEC eligibility",
                   **{CYCLES[cycle]["period"]: int(pd.read_csv(OUT / f"data_audit/nhanes_{cycle}_cohort_flow.csv")
                        .loc[lambda x: x.stage.eq("Finite positive hemoglobin"), "before"].item() - len(cohorts[cycle]))
                      for cycle in cohorts}})
    a = pd.DataFrame(rows_a)
    names = ["n", "ida_cases", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "specificity",
             "balanced_accuracy", "roc_auc", "average_precision", "mcc", "brier", "log_loss"]
    b = lookup[names].T.rename_axis("Metric").rename(columns={cycle: spec["period"] for cycle, spec in CYCLES.items()}).reset_index()
    d = temporal[["cycle", "population_scope", "n", "ida_cases", *names[2:]]].copy()
    for name, table in [
        ("a_external_cohort_characteristics", a), ("b_external_validation_performance", b),
        ("c_uncertainty_estimates", intervals), ("d_monitoring_vs_external", d), ("e_distribution_shift", shifts),
    ]:
        save(table, f"tables/table_{name}.csv")
    return a, b, intervals, d, shifts


FIGURES = ["temporal_performance_comparison", "roc_curves", "precision_recall_curves", "calibration_plot",
           "feature_distribution_shift"]


def scientific_figures(predictions, metrics, intervals, calibration, shifts):
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    palette = {"2015_2016": "#3274a1", "2021_2023": "#c57e36"}
    lookup = metrics.set_index("cycle")
    with plt.rc_context({"font.family": "Arial", "font.size": 7.5, "axes.labelsize": 8,
                         "axes.titlesize": 8.5, "legend.fontsize": 6.8, "axes.linewidth": .6,
                         "grid.color": "#e0e5e9", "grid.linewidth": .45, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "svg.hashsalt": VERSION}):
        def export(fig, name):
            for extension in ["pdf", "svg", "png"]:
                metadata = {"CreationDate": None, "ModDate": None} if extension == "pdf" else (
                    {"Date": None} if extension == "svg" else {})
                fig.savefig(OUT / "figures" / f"{name}.{extension}", dpi=450, metadata=metadata)
            plt.close(fig)

        def clean(ax):
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y")

        fig, ax = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
        for offset, (cycle, color) in zip([-.08, .08], palette.items()):
            rows = intervals.loc[intervals.cycle.eq(cycle)].set_index("metric").loc[["recall", "precision", "f1"]]
            point = rows.point_estimate.to_numpy()
            error = np.array([point - rows.lower_95.to_numpy(), rows.upper_95.to_numpy() - point])
            ax.errorbar(np.arange(3) + offset, point, yerr=error, marker="o", markersize=3.5, capsize=2,
                        linestyle="none", color=color, linewidth=1, label=CYCLES[cycle]["period"])
        ax.set(xticks=np.arange(3), xticklabels=["Recall", "Precision", "F1"], ylim=(0, 1.04),
               ylabel="Point estimate and 95% interval")
        ax.legend(frameon=False, loc="lower left")
        clean(ax)
        export(fig, FIGURES[0])

        fig, ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
        for cycle, p in predictions.items():
            fpr, tpr, _ = roc_curve(p.reference_label, p.probability)
            ax.plot(fpr, tpr, color=palette[cycle], linewidth=1.15,
                    label=f"{CYCLES[cycle]['period']} · AUC {lookup.loc[cycle, 'roc_auc']:.3f}")
        ax.plot([0, 1], [0, 1], color="#9aa2aa", linestyle="--", linewidth=.7)
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False-positive rate", ylabel="True-positive rate")
        ax.legend(frameon=False, loc="lower right")
        clean(ax)
        export(fig, FIGURES[1])

        fig, ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
        for cycle, p in predictions.items():
            precision, recall, _ = precision_recall_curve(p.reference_label, p.probability)
            prevalence = lookup.loc[cycle, "observed_ida_proportion"]
            ax.step(recall, precision, where="post", color=palette[cycle], linewidth=1.1,
                    label=f"{CYCLES[cycle]['period']} · AP {lookup.loc[cycle, 'average_precision']:.3f}")
            ax.axhline(prevalence, color=palette[cycle], linestyle=":", linewidth=.8)
        ax.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="Recall", ylabel="Precision")
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(.01, .17))
        ax.text(.04, .04, "Dotted lines show cohort IDA proportions", transform=ax.transAxes, fontsize=6.5)
        clean(ax)
        export(fig, FIGURES[2])

        fig, ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
        for cycle, frame in calibration.groupby("cycle", sort=False):
            frame = frame.loc[frame.n.gt(0)]
            y = frame.observed_fraction.to_numpy()
            error = [y - frame.observed_wilson_lower.to_numpy(), frame.observed_wilson_upper.to_numpy() - y]
            ax.errorbar(frame.mean_probability, y, yerr=error, color=palette[cycle], marker="o", markersize=3.5,
                        linewidth=1, capsize=2, label=CYCLES[cycle]["period"])
        ax.plot([0, 1], [0, 1], color="#9aa2aa", linewidth=.7, linestyle="--")
        ax.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="Mean predicted probability", ylabel="Observed IDA fraction")
        ax.legend(frameon=False, loc="upper left")
        clean(ax)
        export(fig, FIGURES[3])

        fig, ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
        for offset, (cycle, color) in zip([-.09, .09], palette.items()):
            frame = shifts.loc[shifts.cycle.eq(cycle)].set_index("feature").loc[NUMERIC]
            ax.scatter(frame.training_sd_mean_shift, np.arange(len(NUMERIC)) + offset,
                       color=color, s=16, label=CYCLES[cycle]["period"])
        ax.axvline(0, color="#9aa2aa", linewidth=.7)
        ax.set(yticks=np.arange(len(NUMERIC)), yticklabels=NUMERIC,
               xlabel="Mean shift / frozen training population SD")
        ax.tick_params(axis="y", labelsize=7)
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=2)
        clean(ax)
        export(fig, FIGURES[4])
    (OUT / "figures/FIGURE_CAPTIONS.md").write_text(
        "# Figure captions\n\n"
        "A. Frozen-model temporal performance at threshold 0.50. Precision and recall use Wilson 95% intervals. "
        "F1 uses 2,000 stratified participant bootstrap replicates.\n\n"
        "B. ROC curves for the frozen ResMLP/FedProx/IID seed-42 checkpoint in the two temporal cohorts.\n\n"
        "C. Precision–recall curves with average precision. Dotted lines mark unweighted cohort IDA proportions.\n\n"
        "D. Descriptive calibration using five fixed equal-width probability bins. Vertical bars are bin-specific "
        "Wilson 95% intervals. The diagonal indicates equality of mean score and observed fraction.\n\n"
        "Supporting figure. External feature mean shifts relative to frozen training population standard deviations. "
        "Sex composition and laboratory differences limit causal interpretation.\n\n"
        "All estimates describe the eligible analytic samples. Intervals do not implement the NHANES complex survey design.\n",
        encoding="utf-8")


def scientific_reports(audit, metrics, intervals, shifts, calibration_overall):
    crp_j = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/HSCRP_J.htm"
    crp_l = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/HSCRP_L.htm"
    ferritin_i = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/FERTIN_I.htm"
    ferritin_l = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/FERTIN_L.htm"
    demo_l = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.htm"
    unit_summary = "\n".join(
        f"- NHANES {CYCLES[row.cycle]['period']} merekonstruksi {row.eligible_n} peserta dan {row.ida_n} IDA. "
        f"Selisih terhadap angka historis adalah {row.n_difference} peserta dan {row.ida_difference} IDA."
        for row in audit.itertuples())
    report("EXTERNAL_DATA_AUDIT", "Audit data temporal eksternal", f"""
{unit_summary}

Keempat komponen tiap siklus cocok dengan SHA-256 inventaris sumber resmi CDC.
Linkage SEQN one-to-one mempertahankan jumlah baris demografi. ID unik dalam siklus dan
terpisah dari training/monitoring serta siklus temporal lain. Usia 20–44, perempuan,
RIDEXPRG=2 dan RIDSTATR=2 diterapkan sebelum kelengkapan Hb, ferritin, CRP dan delapan fitur.
Tabel alur menyimpan eksklusi berurutan. Missingness dilaporkan sebelum eksklusi laboratorium.

Ferritin kedua periode tersedia untuk perempuan usia reproduksi dan anak tertentu. Cakupan
ini mendasari pembatasan populasi perempuan. Data 2021–2023 mempunyai desain pascapandemi
yang diperbarui dan metadata bobot phlebotomy WTPH2YR. Analisis ini memakai cohort complete-case
unweighted, dengan interval participant-level. [Ferritin 2021–2023]({ferritin_l}), [Demografi 2021–2023]({demo_l})

Hasil terutama menggambarkan perempuan nonhamil usia 20–44 pada sampel yang dianalisis.
Perbandingan development memakai training + monitoring (1.400 peserta), dengan subgroup
perempuan secara deskriptif. Fixed test tidak dimuat.
""")
    report("LABEL_HARMONIZATION_REPORT", "Definisi target dan harmonisasi laboratorium", f"""
Target operasional adalah Hb <12 g/dL pada perempuan nonhamil, bersama ferritin <15 µg/L
jika CRP ≤5 mg/L atau ferritin <70 µg/L jika CRP >5 mg/L. Hb tepat 12 tidak memenuhi
anemia, CRP tepat 5 memakai cutoff ferritin 15, dan ferritin tepat cutoff tidak memenuhi
defisiensi besi. Hb/ferritin finite positif dan CRP finite nonnegatif diwajibkan.
Nilai hilang dipisahkan dari label negatif.

Rilis ferritin 2015–2016 sudah dikoreksi CDC untuk transisi E170 ke e601. LBXFER ng/mL
ekuivalen secara numerik dengan µg/L dan diverifikasi terhadap LBDFERSI dengan toleransi
pembulatan. [Dokumentasi ferritin 2015–2016]({ferritin_i})

CRP 2015–2016 memakai platform Beckman, sedangkan 2017–2018 memakai Roche. CDC menyediakan
regresi jembatan dalam domain sampai 23 mg/L pada skala 2015–2016. Audit tambahan jembatan
yang didokumentasikan mengubah {int(audit.CRP_I_bridge_changed_labels_audit_only.sum())} label IDA
dalam cohort yang direkonstruksi. Sebanyak {int(audit.CRP_I_above_bridge_domain.sum())} peserta
berada di atas domain tersebut. Analisis utama memakai nilai rilis mg/L. [Dokumentasi CRP 2017–2018]({crp_j})

CRP 2021–2023 mengalami transisi Cobas 6000 ke 8000. Codebook dan tabel LOD menyatakan
mg/L, sedangkan paragraf regresi menyebut mg/dL. Skala rilis dipertahankan sesuai codebook.
Koefisien jembatan tambahan tidak diterapkan karena konversi intersepnya memerlukan
klarifikasi. Kesetaraan assay penuh tidak diasumsikan. [Dokumentasi CRP 2021–2023]({crp_l})

Definisi target menggunakan biomarker dan unit yang sama secara operasional, dengan
non-equivalence pengukuran residual sebagai batas interpretasi temporal. Semua label cocok
dengan label V1 as-released pada peserta yang sama. CRP merupakan satu-satunya proxy
inflamasi. AGP, koreksi Hb smoking/altitude dan diagnosis etiologi klinis berada di luar
target laboratorium penelitian. Nilai LLOD yang diisi CDC dipertahankan.
""")
    result_lines, english_lines = [], []
    for row in metrics.itertuples():
        cycle_intervals = intervals.loc[intervals.cycle.eq(row.cycle)].set_index("metric")
        f1_ci = cycle_intervals.loc["f1"]
        recall_ci = cycle_intervals.loc["recall"]
        result_lines.append(
            f"- NHANES {CYCLES[row.cycle]['period']} memiliki N={row.n}, IDA={row.ida_cases}, "
            f"TP={row.tp}, FP={row.fp}, FN={row.fn}, TN={row.tn}. Precision={row.precision:.4f}, "
            f"recall={row.recall:.4f}, F1={row.f1:.4f}, specificity={row.specificity:.4f}, "
            f"ROC-AUC={row.roc_auc:.4f}, AP={row.average_precision:.4f}, MCC={row.mcc:.4f}, "
            f"Brier={row.brier:.4f}, log-loss={row.log_loss:.4f}. F1 95% interval "
            f"[{f1_ci.lower_95:.4f}, {f1_ci.upper_95:.4f}] dan recall Wilson "
            f"[{recall_ci.lower_95:.4f}, {recall_ci.upper_95:.4f}].")
        english_lines.append(
            f"In {CYCLES[row.cycle]['period']}, {row.n} eligible women included {row.ida_cases} IDA cases. "
            f"The frozen classifier yielded {row.tp} true positives, {row.fp} false positives, "
            f"{row.fn} false negatives, and {row.tn} true negatives, with precision {row.precision:.3f}, "
            f"recall {row.recall:.3f}, F1 {row.f1:.3f}, ROC-AUC {row.roc_auc:.3f}, and average precision {row.average_precision:.3f}.")
    result_text = "\n".join(result_lines)
    reference = monitoring_reference()
    report("EXTERNAL_VALIDATION_RESULTS", "Hasil validasi temporal", f"""
{result_text}

Monitoring seed 42 memiliki F1 {reference['f1']:.4f}, precision {reference['precision']:.4f},
recall {reference['recall']:.4f}, dan ROC-AUC {reference['roc_auc']:.4f}. Nilai itu berasal
dari checkpoint tunggal yang sama. Semua probabilitas temporal dihasilkan dari model dan
scaler beku pada threshold 0,50.

Sensitivity, specificity dan precision memakai denominator TP+FN, TN+FP, dan TP+FP pada
interval Wilson. F1, ROC-AUC, AP, MCC, Brier, log-loss dan balanced accuracy memakai
{BOOTSTRAPS} stratified bootstrap replicates dengan seed {BOOTSTRAP_SEED}. Resampling menjaga
jumlah kelas per cohort. AP dihitung melalui average_precision_score, bukan luas trapezoid
kurva PR. Log-loss adalah mean BCE tanpa bobot, dihitung stabil dari logit float64 dan
dicocokkan dengan evaluator float32 PyTorch dalam toleransi 1e-6.

{INTERVAL_CAUTION} Stratified bootstrap bersyarat pada jumlah kelas yang teramati.
Interval tidak memasukkan ketidakpastian model training, pergantian assay, atau desain survei.
""")
    top_shifts = shifts.assign(abs_shift=shifts.training_sd_mean_shift.abs()).sort_values("abs_shift", ascending=False).head(4)
    shift_text = "\n".join(f"- {row.cycle}, {row.feature} memiliki mean shift {row.training_sd_mean_shift:+.3f} SD training."
                            for row in top_shifts.itertuples())
    calibration_text = "\n".join(
        f"- {row.cycle} mempunyai observed proportion {row.observed_ida_fraction:.4f}, mean score "
        f"{row.mean_predicted_probability:.4f}, dan observed/expected event ratio {row.observed_to_expected_ratio:.3f}."
        for row in calibration_overall.itertuples())
    calibration_interpretation = "\n".join(
        f"- {row.cycle} mempunyai mean score "
        f"{'lebih tinggi' if row.mean_predicted_probability > row.observed_ida_fraction else 'lebih rendah'} "
        f"daripada proporsi IDA yang diamati, dengan selisih absolut "
        f"{abs(row.mean_predicted_probability - row.observed_ida_fraction):.4f}."
        for row in calibration_overall.itertuples())
    missed_cases = "\n".join(
        f"- {row.cycle} melewatkan {row.fn}/{row.ida_cases} kasus IDA yang teramati "
        f"({row.fn / row.ida_cases:.2%}) pada threshold tetap. Recall tersebut membatasi cakupan deteksi "
        "prototipe skrining meskipun diskriminasi ranking score tinggi."
        for row in metrics.itertuples())
    report("TEMPORAL_SHIFT_ANALYSIS", "Pergeseran populasi, fitur dan skor", f"""
{shift_text}

Mean shift memakai mean dan population SD training beku. Kolom pembanding perempuan training
menjelaskan komposisi sex tanpa mengganti preprocessing inferensi. Development deskriptif
berisi training dan monitoring. Missingness eksternal dihitung sebelum complete-case selection.
Pergeseran dapat mencerminkan case mix, proporsi IDA, komposisi populasi, atau pengukuran.
Ringkasan ini tidak mengidentifikasi efek calendar time secara kausal.

{calibration_text}

{calibration_interpretation}

Kurva calibration menggunakan lima bin equal-width tetap. Nilai observed-minus-mean-score
dan observed/expected events menggambarkan bias tingkat rata-rata. Keduanya bukan hasil
fitting ulang kalibrasi. Error analysis menampilkan kelompok TP/FP/FN/TN dan score dalam
jarak 0,05 dari threshold secara agregat, dengan distribusi age, MCV, RDW dan RBC.

{missed_cases}
""")
    limitations = f"""
{EXPOSURE} Kedua cohort telah digunakan pada V1, termasuk eksplorasi threshold.
Pengetahuan historis dapat memengaruhi pengembangan V2. Model evaluasi 04.f dibekukan
sebelum outcome temporal diproses pada tahap ini, dengan status provisional yang ditentukan
penulis.

Populasi eksternal dibatasi perempuan nonhamil usia 20–44, sedangkan development V2 mencakup
laki-laki dan perempuan. Kedua periode berasal dari satu sumber survei NHANES.
Perubahan assay CRP dan laboratorium membatasi kesetaraan target. Definisi target
laboratorium memakai CRP saja, tanpa AGP atau koreksi Hb smoking/altitude.

{INTERVAL_CAUTION} Bobot, strata dan PSU tersedia sebagai metadata, termasuk WTPH2YR pada
2021–2023, tetapi analisis ini tidak melakukan estimasi design-based. Proporsi yang dilaporkan
merupakan proporsi sampel complete-case. Bootstrap mempertahankan jumlah outcome per kelas.
Satu checkpoint tidak menggambarkan seluruh variasi model antar-seed.

False negatives dan false positives harus ditafsirkan sebagai keterbatasan prototipe
skrining penelitian. Generalisasi prospektif, populasi laki-laki eksternal dan penggunaan
klinis memerlukan evaluasi lebih lanjut. {BOUNDARY}
"""
    report("EXTERNAL_VALIDATION_LIMITATIONS", "Keterbatasan validasi temporal", limitations)
    methodology = (
        "External temporal validation used the author-specified ResMLP/FedProx model trained under IID allocation "
        "with seed 42, proximal coefficient 0.01, and a final-round-100 checkpoint. The model, eight-feature order, "
        "sex encoding, training-fitted scaler, and decision threshold of 0.50 were frozen before evaluation. "
        "The 2015–2016 and August 2021–August 2023 NHANES cohorts comprised examined women aged 20–44 with verified "
        "nonpregnancy and complete required measurements. Laboratory-defined IDA required hemoglobin below 12 g/dL "
        "and ferritin below 15 µg/L for CRP at or below 5 mg/L, or below 70 µg/L for CRP above 5 mg/L, using released values. "
        "We assessed confusion counts, positive-class precision, recall and F1, specificity, ROC-AUC, average precision, "
        "MCC, Brier score, and unweighted log-loss without updating the model. Wilson intervals and 2,000 stratified "
        "participant bootstrap replicates summarized exploratory uncertainty. These cohorts had been examined during V1."
    )
    change_sentences = []
    for row in metrics.itertuples():
        difference = row.f1 - reference["f1"]
        direction = "decreased" if difference < 0 else "increased"
        change_sentences.append(f"F1 {direction} by {abs(difference):.3f} in {CYCLES[row.cycle]['period']} relative to seed-42 monitoring.")
    performance_changes = " ".join(change_sentences)
    report("CONFERENCE_PAPER_HANDOFF", "Conference paper handoff", f"""
## Research contribution

Penelitian membandingkan 108 run FL pada tiga agregator, empat arsitektur, dan tiga distribusi.
Analisis monitoring, Wilcoxon, efisiensi serta sensitivitas kebijakan mendasari pemilihan
konfigurasi. Tahap 04.f mengevaluasi satu checkpoint beku pada dua periode NHANES.

## External Temporal Validation

{methodology}

## Results paragraph

{' '.join(english_lines)} {performance_changes} Differences in case mix, outcome proportion, and laboratory measurement limit attribution to calendar time.

## Limitations paragraph

The temporal cohorts had previously been examined during V1, including threshold exploration, and therefore
provide exploratory evidence. External eligibility was restricted to nonpregnant women aged 20–44.
All cohorts came from NHANES, with potential cross-period laboratory differences, particularly CRP assays.
Uncertainty intervals used unweighted participant-level calculations and do not account for the complex
survey design. A single fixed checkpoint was assessed, and estimate uncertainty and selection history
limit interpretation. Prospective clinical validation remains necessary.

## Suggested paper placement

Pertahankan judul **{TITLE}**. Tambahkan satu paragraf metode singkat di Evaluation Protocol,
satu tabel ringkas dari tabel B dengan precision/recall/F1 beserta interval dari tabel C,
dan satu paragraf hasil pada External Temporal Validation. Batas prior exposure, populasi
perempuan dan assay masuk Discussion/Limitations. Pilih maksimal satu gambar validasi bila
memberi informasi tambahan dalam format IEEE dua kolom enam halaman. Gambar 04.f tersedia
pada lebar kolom 3,5 inci. Introduction, Related Work, serta ukuran Figure 1/2 tetap mengikuti
alur naskah yang telah dirancang.

## Scope boundary

{BOUNDARY}
""")
    report("FINAL_04F_REPORT", "04.f · Validasi temporal eksternal V2", f"""
**Status analisis COMPLETE, dengan keterbatasan ilmiah yang dinyatakan.**

{AUTHORITY} Evaluasi menggunakan ResMLP + FedProx + IID, μ=0,01, seed 42, round 100,
checkpoint SHA-256 {sha(ROOT / CHECKPOINT)}, delapan fitur beku dan threshold 0,50.

{result_text}

{performance_changes}

Rekonstruksi kedua cohort cocok dengan jumlah historis V1. Feature order, scaler,
checkpoint, linkage peserta, denominator metrik dan interval diverifikasi. Tabel A–E,
prediksi pseudonymous, bootstrap replicates, empat gambar utama serta satu gambar fitur
pendukung disimpan bersama laporan.

{calibration_text}

{calibration_interpretation}

{limitations.strip()}

Laporan handoff memuat paragraf metode, hasil, keterbatasan dan penempatan tabel/gambar
untuk judul konferensi **{TITLE}**. Hasil ditutup pada pelaporan ilmiah 04.f.
""")


def final_quality_assurance(model, frozen, protected, external_hashes, cohorts, predictions, metrics, intervals):
    from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score

    check(len(cohorts) == 2 and set(cohorts) == set(CYCLES), "Validation is PARTIAL: one required cycle is unavailable")
    quality = []
    for cycle, frame in cohorts.items():
        p = predictions[cycle]
        row = metrics.set_index("cycle").loc[cycle]
        np.testing.assert_array_equal(confusion_matrix(p.reference_label, p.prediction, labels=[0, 1]).ravel(),
                                      [row.tn, row.fp, row.fn, row.tp])
        for metric, evaluator in [
            ("f1", lambda: f1_score(p.reference_label, p.prediction)),
            ("mcc", lambda: matthews_corrcoef(p.reference_label, p.prediction)),
            ("roc_auc", lambda: roc_auc_score(p.reference_label, p.probability)),
            ("average_precision", lambda: average_precision_score(p.reference_label, p.probability)),
            ("brier", lambda: brier_score_loss(p.reference_label, p.probability)),
        ]:
            np.testing.assert_allclose(row[metric], evaluator(), rtol=0, atol=1e-12)
        check(row.n == len(frame) == len(p) == row.tp + row.fp + row.fn + row.tn
              and row.ida_cases == row.tp + row.fn and row.non_ida_cases == row.tn + row.fp,
              f"Metric denominators failed: {cycle}")
        observed_ci = intervals.loc[intervals.cycle.eq(cycle)]
        check(len(observed_ci) == 12 and observed_ci.loc[observed_ci.bootstrap_requested.gt(0), "bootstrap_valid"].eq(BOOTSTRAPS).all(),
              f"Uncertainty replication counts failed: {cycle}")
        check(np.isfinite(observed_ci[["point_estimate", "lower_95", "upper_95"]]).all().all()
              and observed_ci.lower_95.le(observed_ci.upper_95).all(), f"Invalid intervals: {cycle}")
        quality.append({"cycle": cycle, "integrity_gate": "PASS", "confusion_matrix": "PASS",
                        "metrics_vs_sklearn": "PASS", "bootstrap_valid": BOOTSTRAPS,
                        "participants": len(frame), "checkpoint": RUN_ID})
    save(pd.DataFrame(quality), "manifests/final_quality_assurance.csv")
    definitions = v2.frozen_functions(read_json(ROOT / v2.NB03)["cells"], read_json(ROOT / v2.TRAIN_LOCK))
    check(not model.training and definitions["state_hash"](model.state_dict()) == frozen["state_sha256"],
          "Model state changed during evaluation")
    for relative, digest in {**protected, **external_hashes}.items():
        check(sha(ROOT / relative) == digest, f"Protected input changed during validation: {relative}")
    for relative in ["configs/frozen_model_evaluation_manifest.json", "configs/external_validation_protocol_v2.json",
                     "configs/laboratory_harmonization_policy.json"]:
        check((OUT / relative).is_file(), "Evaluation lock artifact missing")
    check(read_json(OUT / "configs/frozen_model_evaluation_manifest.json") == frozen,
          "Frozen evaluation manifest changed")
    for figure in FIGURES:
        for extension in ["pdf", "svg", "png"]:
            check((OUT / f"figures/{figure}.{extension}").stat().st_size > 0, "Empty scientific figure")
    for path in (OUT / "tables").glob("*.csv"):
        check(len(pd.read_csv(path)) > 0, f"Empty publication table: {path.name}")
    for path in (OUT / "predictions").glob("*.csv"):
        check("SEQN" not in pd.read_csv(path, nrows=1).columns, "Direct linkage identifier in prediction export")
    write_json(OUT / "manifests/reproducibility.json", {
        "status": "COMPLETE_WITH_STATED_SCIENTIFIC_LIMITATIONS", "protocol_version": VERSION,
        "notebook_path": NOTEBOOK, "notebook_source_sha256": v2.source_hash(read_json(ROOT / NOTEBOOK)["cells"]),
        "script_path": Path(__file__).relative_to(ROOT).as_posix(), "script_sha256": sha(Path(__file__)),
        "model_freeze_utc": frozen["frozen_before_external_outcome_read_utc"],
        "bootstrap": {"replicates_per_cycle": BOOTSTRAPS, "seed": BOOTSTRAP_SEED,
                      "rng_policy": "One NumPy Generator; consume draws in protocol cycle order"},
        "input_hashes": {**protected, **external_hashes}, "inference_receipts": [
            f"manifests/inference_receipt_{cycle}.json" for cycle in cohorts],
        "clinical_or_supervisor_approval_claimed": False, "selection_status": AUTHORITY,
        "new_training_runs": 0, "threshold_tuning": False, "model_switching": False,
        "website_development": False, "new_wilcoxon_tests": 0,
        "documentation": "Cached official CDC codebooks verified by inventory SHA-256; key official pages checked live in 04.f audit",
        "limitations": [EXPOSURE, INTERVAL_CAUTION, "Female-only external eligibility", "Residual assay non-equivalence"],
    })
    manifest = OUT / "manifests/external_validation_sha256_manifest.txt"
    (OUT / "reports/VALIDATION_BLOCKERS.md").unlink(missing_ok=True)
    manifest.write_text("".join(f"{sha(path)}  {path.relative_to(OUT).as_posix()}\n"
                                for path in sorted(OUT.rglob("*")) if path.is_file() and path != manifest), encoding="utf-8")
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        check(sha(OUT / relative) == digest, f"Output checksum verification failed: {relative}")
    return pd.DataFrame(quality)


def phase(function, *args):
    try:
        return function(*args)
    except Exception as error:
        report("VALIDATION_BLOCKERS", "VALIDATION BLOCKED — DATA OR MODEL INTEGRITY FAILURE", f"""
Tahap {function.__name__} gagal.

```text
{type(error).__name__}: {error}
```

Output tahap yang belum lolos integrity gate tidak dapat diperlakukan sebagai hasil validasi final.
Masalah yang menyangkut sumber data atau konfigurasi harus diperbaiki berdasarkan protokol,
tanpa penyesuaian berdasarkan hasil performa. Periksa siklus atau jalur yang disebut pada error.
""")
        raise


if __name__ == "__main__" and sys.argv[1:] == ["--freeze"]:
    _, _, frozen, _ = freeze_evaluation()
    print("Evaluation manifest frozen", frozen["checkpoint_sha256"], frozen["frozen_before_external_outcome_read_utc"])
