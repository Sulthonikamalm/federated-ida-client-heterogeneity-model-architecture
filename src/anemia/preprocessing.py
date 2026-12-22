"""Notebook 02: frozen, training-only preprocessing of verified EDA artifacts.

No label construction, resplitting, resampling, model fitting, or test CSV parsing.
JSON is the portable fitted pipeline; transform() is its reusable interpreter.
"""
from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .data import digest, load_experiment_bundle, save_json, stable_hash

FEATURES = ['RIDAGEYR', 'RIAGENDR', 'LBXRBCSI', 'LBXMCVSI', 'LBXRDW',
            'LBXWBCSI', 'LBXPLTSI', 'LBXMPSI']
NUMERIC = [f for f in FEATURES if f != 'RIAGENDR']
NUMERIC_POSITIONS = [FEATURES.index(f) for f in NUMERIC]
FORBIDDEN = {'SEQN', 'IDA', 'LBXHGB', 'LBXFER', 'LBDFERSI', 'LBXHSCRP',
             'LBXMCHSI', 'LBXMC', 'LBXHCT', 'LBXMCHCSI'}
DATA_DIR = 'data/processed/preprocessing'
REPORT_DIR = 'results/reports/preprocessing'


class PreprocessingError(ValueError):
    """A critical contract failure: stop without changing the locked EDA."""


def require(condition, message):
    if not bool(condition):
        raise PreprocessingError(message)


def validate_predictors(frame):
    require(frame.columns.is_unique, 'Duplicate column names.')
    require(set(FEATURES) <= set(frame.columns), 'Missing required predictors.')
    x = frame[FEATURES].to_numpy(dtype=np.float64)
    require(np.isfinite(x).all(), 'Missing/nonfinite predictor: investigate EDA integrity; no imputation.')
    require(frame.RIAGENDR.isin([1, 2]).all(), 'RIAGENDR must be NHANES 1/2.')
    return x


def client_moments(x):
    """Local float64 summaries; no participant rows are returned to the server."""
    x = np.asarray(x, dtype=np.float64)
    require(x.ndim == 2 and x.shape[1] == len(NUMERIC) and len(x) > 0,
            'Client summary requires nonempty seven-column numeric array.')
    require(np.isfinite(x).all(), 'Nonfinite client values.')
    mean = x.mean(axis=0)
    return {'n': len(x), 'sum': x.sum(axis=0), 'sum_sq': (x*x).sum(axis=0),
            'mean': mean, 'm2': ((x-mean)**2).sum(axis=0)}


def merge_moments(items):
    """Chan parallel variance; raw second moments are diagnostics, not the estimator.

    For large offsets E[x²]-E[x]² loses precision. Centered M2 avoids that
    cancellation. This summary exchange is neither secure aggregation nor DP.
    """
    n = 0
    mean, m2, total_sum, total_sq = [np.zeros(len(NUMERIC), np.float64) for _ in range(4)]
    for item in items:
        nj = item['n']
        require(nj > 0, 'Empty client summary.')
        delta = item['mean'] - mean
        combined = n + nj
        mean += delta * (nj/combined)
        m2 += item['m2'] + delta**2 * (n*nj/combined)
        n = combined
        total_sum += item['sum']
        total_sq += item['sum_sq']
    require(n > 0, 'No summaries.')
    var = m2/n
    require(np.isfinite(mean).all() and np.isfinite(var).all() and (var >= 0).all(),
            'Invalid aggregated moments.')
    raw_var = total_sq/n - (total_sum/n)**2
    require(np.allclose(mean, total_sum/n, rtol=1e-12, atol=1e-10), 'Inconsistent aggregated sums.')
    return {'n': n, 'mean': mean, 'var': var,
            'scale': np.where(var == 0, 1., np.sqrt(var)),
            'raw_second_moment_max_abs_error': float(np.max(np.abs(var-raw_var)))}


def transform(frame, spec):
    """Apply a frozen JSON pipeline; accepts raw NHANES units and sex codes only."""
    require(spec.get('schema_version') == 1, 'Unsupported pipeline version.')
    require(spec.get('feature_order') == FEATURES and spec.get('numeric_features') == NUMERIC,
            'Feature names/order differ from audited EDA contract.')
    require(spec.get('sex_mapping') == {'1': 0, '2': 1}, 'Invalid sex encoding specification.')
    mean, scale = np.asarray(spec['mean'], np.float64), np.asarray(spec['scale'], np.float64)
    require(mean.shape == scale.shape == (7,) and np.isfinite(mean).all()
            and np.isfinite(scale).all() and (scale > 0).all(), 'Invalid frozen scaler.')
    x = validate_predictors(frame).copy()
    x[:, NUMERIC_POSITIONS] = (x[:, NUMERIC_POSITIONS]-mean)/scale
    x[:, 1] = frame.RIAGENDR.map({1: 0, 2: 1}).to_numpy(np.float64)
    with np.errstate(over='ignore'):
        x = x.astype(np.float32)
    require(np.isfinite(x).all(), 'Nonfinite float32 model values.')
    return x


def validate_bundle(bundle, root):
    """Validate fixed IDs, labels, lock, feature contract and per-client counts."""
    root = Path(root)
    cfg = bundle['config']
    main = json.loads((root/'configs/main_cohort.json').read_text(encoding='utf-8'))
    lock = json.loads((root/'data/splits/candidate_preparation_lock.json').read_text(encoding='utf-8'))
    splits = bundle['splits']['splits']
    require(main['main_cohort'] == 'A', 'Only Cohort A authorized.')
    require(bundle['features']['raw_order'] == cfg['features'] == FEATURES,
            'Feature contract mismatch: stop rather than reorder/reselect the contract.')
    require(not (set(FEATURES) & FORBIDDEN), 'Forbidden predictor leakage.')
    require(bundle['splits']['seed'] == bundle['scope']['split_seed']
            == bundle['scope']['partition_seed'] == cfg['seed'] == 42, 'Seed drift.')
    require(stable_hash(cfg) == lock['config_sha256'], 'Protocol semantic hash differs from lock.')
    require(stable_hash(splits) == lock['split_ids_sha256']
            == bundle['splits']['split_ids_sha256'], 'Split hash differs from lock.')
    ids = []
    for name, expected in [('training', 1260), ('monitoring', 140), ('test', 351)]:
        group = splits[name]['SEQN']
        require(len(group) == len(set(group)) == expected, f'{name}: count/unique ID mismatch.')
        require(all(isinstance(i, int) and i > 0 for i in group), f'{name}: invalid IDs.')
        ids.extend(group)
    require(len(ids) == len(set(ids)) == main['expected_counts']['participants'] == 1751,
            'Cohort size or split overlap mismatch.')
    train, monitor = bundle['training_raw'], bundle['monitoring_raw']
    for name, frame in [('training', train), ('monitoring', monitor)]:
        require(frame.SEQN.tolist() == splits[name]['SEQN'], f'{name}: changed row order/IDs.')
        require(frame.SEQN.is_unique and frame.IDA.isin([0, 1]).all(), f'{name}: invalid IDs/labels.')
        validate_predictors(frame)
    require(int(train.IDA.sum()) == 70 and len(train) == 1260, 'Training class counts changed.')
    id_to_row = {int(seqn): row for row, seqn in enumerate(train.SEQN)}
    positions, distribution = {}, []
    expected_sizes = {'iid': [420, 420, 420], 'noniid': [249, 856, 155]}
    expected_positive = {'iid': [23, 23, 24], 'noniid': [51, 14, 5]}
    for scenario in ['iid', 'noniid']:
        doc = bundle[scenario]
        clients = doc['clients']
        require(list(clients) == ['0', '1', '2'], 'Client identifiers/order changed.')
        require(doc['metadata']['seed'] == 42, 'Partition seed changed.')
        require(doc['client_ids_sha256'] == stable_hash(clients), 'Client semantic hash changed.')
        require(doc['training_ids_sha256'] == stable_hash(sorted(train.SEQN.astype(int).tolist())),
                'Partition training IDs hash changed.')
        if scenario == 'noniid':
            require(doc['metadata']['alpha'] == 0.5, 'Dirichlet alpha changed.')
        positions[scenario] = {}
        for j, (client, group) in enumerate(clients.items()):
            require(len(group) == expected_sizes[scenario][j], 'Named client size changed.')
            require(set(group) <= set(id_to_row), 'Client has ID outside training.')
            rows = np.asarray([id_to_row[i] for i in group], np.int64)
            positive = int(train.IDA.iloc[rows].sum())
            require(positive == expected_positive[scenario][j], 'Named client positive count changed.')
            positions[scenario][client] = rows
            distribution.append({'scenario': scenario, 'client': client, 'n': len(rows),
                                 'IDA': positive, 'non_IDA': len(rows)-positive})
        flattened = np.concatenate(list(positions[scenario].values()))
        require(np.array_equal(np.sort(flattened), np.arange(1260)), 'Client overlap/missing sample.')
    return positions, distribution


def prepare(root):
    """No output writes. The verified loader parses training and monitoring only."""
    root = Path(root)
    bundle = load_experiment_bundle(root, include_monitoring=True, final_evaluation=False)
    rows, distribution = validate_bundle(bundle, root)
    train, monitor = bundle['training_raw'], bundle['monitoring_raw']
    x = train[NUMERIC].to_numpy(np.float64)
    moments = {s: merge_moments(client_moments(x[idx]) for idx in clients.values())
               for s, clients in rows.items()}
    reference = StandardScaler().fit(x)  # offline simulation audit, never exported as canonical fit
    canonical = moments['iid']
    for stats in moments.values():
        np.testing.assert_allclose(stats['mean'], reference.mean_, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(stats['var'], reference.var_, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(stats['mean'], canonical['mean'], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(stats['var'], canonical['var'], rtol=1e-9, atol=1e-9)
    spec = {'schema_version': 1, 'feature_order': FEATURES, 'numeric_features': NUMERIC,
            'sex_mapping': {'1': 0, '2': 1}, 'mean': canonical['mean'].tolist(),
            'var': canonical['var'].tolist(), 'scale': canonical['scale'].tolist(),
            'training_sample_n': 1260, 'variance_ddof': 0, 'model_dtype': 'float32',
            'statistics_dtype': 'float64', 'aggregation': 'Chan centered parallel variance',
            'canonical_source': 'IID client training summaries; Non-IID checked for equivalence',
            'fit_scope': 'fixed training only', 'zero_variance_features':
            [f for f, v in zip(NUMERIC, canonical['var']) if v == 0],
            'imputation': False, 'clipping': False, 'resampling': False}
    frozen_hash = stable_hash(spec)
    X = transform(train, spec)
    Xm = transform(monitor, spec)
    require(stable_hash(spec) == frozen_hash, 'Monitoring changed frozen scaler.')
    checks = []
    def check(name, condition, evidence):
        require(condition, name)
        checks.append({'check': name, 'status': 'PASS', 'evidence': evidence})
    check('eda_hash_integrity', True, 'All existing EDA manifest entries verified before CSV parsing.')
    check('fixed_cohort_split_ids', True, '1751; 1260/140/351; unique, disjoint; semantic lock hashes checked.')
    check('fixed_partitions_classes', True, 'Named client IDs, coverage, sizes, positive counts and hashes checked.')
    check('feature_contract', X.shape == (1260, 8), 'Exact EDA feature order; forbidden components excluded.')
    check('no_missing_or_infinite', np.isfinite(X).all() and np.isfinite(Xm).all(), 'Raw and transformed validated.')
    check('binary_sex_encoding', np.array_equal(X[:, 1], (train.RIAGENDR == 2).astype(np.float32)), '1->0; 2->1; no scaling.')
    numeric = X[:, NUMERIC_POSITIONS].astype(np.float64)
    check('numeric_zero_mean', np.allclose(numeric.mean(0), 0, atol=3e-6), 'float32 output; atol=3e-6.')
    nonzero = canonical['var'] > 0
    check('numeric_population_std', np.allclose(numeric.std(0)[nonzero], 1, atol=3e-6), 'ddof=0; constants use scale=1.')
    check('standardscaler_equivalence', True, 'Both aggregated partitions mean/variance checked against training-only sklearn.')
    check('deterministic_transform', np.array_equal(X, transform(train, spec)), 'Repeated transform exact float32 equality.')
    check('monitoring_frozen_scaler', stable_hash(spec) == frozen_hash, 'Pipeline hash unchanged across monitoring transform.')
    check('no_test_table_parsed', 'test_raw' not in bundle, 'Test bytes hashed by loader; no pd.read_csv or transformation of test.')
    check('no_resplitting_resampling', len(X) == 1260, 'Only saved partitions loaded; no fitting resplit/sampler API in this module.')
    for scenario, clients in rows.items():
        for client, idx in clients.items():
            check(f'{scenario}_{client}_canonical_values',
                  np.array_equal(X[idx], transform(train.iloc[idx], spec)), 'Same participant has identical values in both scenarios.')
    return {'bundle': bundle, 'spec': spec, 'X': X, 'Xm': Xm,
            'y': train.IDA.to_numpy(np.int64), 'ym': monitor.IDA.to_numpy(np.int64),
            'rows': rows, 'distribution': distribution, 'checks': checks,
            'moments_diagnostics': {s: v['raw_second_moment_max_abs_error'] for s, v in moments.items()}}


def verify_saved(root, expected=None):
    """Round-trip hashes, arrays, labels and canonical participant values."""
    root = Path(root)
    data, reports = root/DATA_DIR, root/REPORT_DIR
    manifest = json.loads((reports/'preprocessing_manifest.json').read_text(encoding='utf-8'))
    for relative, sha in manifest['output_sha256'].items():
        require(digest(root/relative) == sha, f'Preprocessing output hash mismatch: {relative}')
    train = np.load(data/'training.npz', allow_pickle=False)
    monitor = np.load(data/'monitoring.npz', allow_pickle=False)
    spec = json.loads((data/'frozen_pipeline.json').read_text(encoding='utf-8'))
    require(train['X'].shape == (1260, 8) and monitor['X'].shape == (140, 8), 'Saved shapes changed.')
    for payload in [train, monitor]:
        require(payload['X'].dtype == np.float32 and payload['y'].dtype == np.int64
                and np.isfinite(payload['X']).all(), 'Saved dtype/finite check failed.')
    for scenario in ['iid', 'noniid']:
        all_rows = []
        for client in ['0', '1', '2']:
            with np.load(data/scenario/f'client_{client}.npz', allow_pickle=False) as payload:
                idx = payload['training_rows']
                all_rows.extend(idx.tolist())
                for key in ['SEQN', 'X', 'y']:
                    np.testing.assert_array_equal(payload[key], train[key][idx])
        require(sorted(all_rows) == list(range(1260)), 'Saved client coverage failed.')
    if expected is not None:
        require(spec == expected['spec'], 'Saved pipeline changed.')
        for payload, X, y, frame in [(train, expected['X'], expected['y'], expected['bundle']['training_raw']),
                                      (monitor, expected['Xm'], expected['ym'], expected['bundle']['monitoring_raw'])]:
            np.testing.assert_array_equal(payload['X'], X)
            np.testing.assert_array_equal(payload['y'], y)
            np.testing.assert_array_equal(payload['SEQN'], frame.SEQN.to_numpy(np.int64))
            np.testing.assert_array_equal(payload['X'], transform(frame, spec))
    train.close()
    monitor.close()
    return {'status': 'PASS', 'output_hashes_verified': len(manifest['output_sha256']),
            'round_trip_arrays_labels_pipeline': 'PASS', 'client_participant_values': 'PASS'}


def _rss():
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except ImportError:
        return None


def run_preprocessing(root):
    """Deterministic rerun allowed only for identical inputs/source and intact output."""
    root = Path(root).resolve()
    reports, data = root/REPORT_DIR, root/DATA_DIR
    reports.mkdir(parents=True, exist_ok=True)
    old_path = reports/'preprocessing_manifest.json'
    try:
        return _run(root, reports, data, old_path)
    except Exception as exc:
        save_json(reports/'execution_status.json', {'status': 'BLOCKED', 'error_type': type(exc).__name__,
                  'reason': str(exc), 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
                  'eda_manifest_changed': False})
        raise


def _run(root, reports, data, old_path):
    start, cpu = time.perf_counter(), time.process_time()
    rss_start = _rss()
    own_trace = not tracemalloc.is_tracing()
    if own_trace:
        tracemalloc.start()
    try:
        result = prepare(root)
        # Recompute from the original verified source; no transformed input reused.
        repeat = prepare(root)
        require(result['spec'] == repeat['spec'], 'Repeated fitting changed pipeline.')
        for key in ['X', 'Xm', 'y', 'ym']:
            np.testing.assert_array_equal(result[key], repeat[key])
        result['checks'].append({'check': 'full_preprocessing_reproducibility', 'status': 'PASS',
                                 'evidence': 'Two independent verified loads/aggregations/transforms: exact spec and array equality.'})
        eda_manifest = json.loads((root/'results/reports/eda/artifact_manifest.json').read_text())
        source_paths = ['src/anemia/preprocessing.py', 'tests/test_preprocessing.py',
                        'scripts/execute_preprocessing.py', 'docs/PREPROCESSING_LITERATURE_REVIEW.md',
                        'docs/PREPROCESSING_METHOD_DECISIONS.csv', 'docs/PREPROCESSING_TRACEABILITY.csv',
                        'docs/NOTEBOOK03_INPUT_CONTRACT.md', 'docs/NOTEBOOK02_REVIEW.md']
        source_sha = {p: digest(root/p) for p in source_paths}
        identity = stable_hash({'eda_manifest': eda_manifest, 'source_sha256': source_sha})
        if old_path.exists():
            old = json.loads(old_path.read_text(encoding='utf-8'))
            require(old['run_identity'] == identity, 'Different inputs/source: preserve prior output and use an explicitly versioned protocol.')
            verify_saved(root)
        else:
            require(not data.exists() or not any(data.iterdir()), 'Unmanifested preprocessing output exists.')
        data.mkdir(parents=True, exist_ok=True)
        spec = result['spec']
        save_json(data/'frozen_pipeline.json', spec)
        save_json(data/'feature_contract.json', {'feature_order': FEATURES, 'numeric_features': NUMERIC,
                  'sex_mapping': spec['sex_mapping'], 'target': {'0': 'non-IDA', '1': 'IDA'},
                  'forbidden': sorted(FORBIDDEN), 'raw_units_source': 'docs/CLINICAL_PROTOCOL.md'})
        for name, X, y in [('training', result['X'], result['y']), ('monitoring', result['Xm'], result['ym'])]:
            frame = result['bundle'][name+'_raw']
            np.savez_compressed(data/f'{name}.npz', X=X, y=y, SEQN=frame.SEQN.to_numpy(np.int64))
        for scenario, clients in result['rows'].items():
            (data/scenario).mkdir(exist_ok=True)
            for client, idx in clients.items():
                np.savez_compressed(data/scenario/f'client_{client}.npz', X=result['X'][idx],
                                    y=result['y'][idx], training_rows=idx,
                                    SEQN=result['bundle']['training_raw'].SEQN.to_numpy(np.int64)[idx])
        weight = {'positive_training': int(result['y'].sum()), 'negative_training': int((result['y'] == 0).sum()),
                  'candidate_global_pos_weight': float((result['y'] == 0).sum()/result['y'].sum()),
                  'class_weight_applied': False, 'activation_status': 'PENDING_NOTEBOOK03_PROTOCOL',
                  'scope': 'one global training-only candidate for all clients/algorithms/models',
                  'client_distribution': result['distribution']}
        save_json(data/'class_distribution.json', weight)
        pd.DataFrame(result['distribution']).to_csv(reports/'client_class_distribution.csv', index=False)
        # Confirm EDA bytes still match after export, including procedurally sealed test.
        require(all(digest(root/p) == sha for p, sha in eda_manifest.items()), 'EDA input changed during run.')
        result['checks'].append({'check': 'eda_unchanged_after_export', 'status': 'PASS',
                                 'evidence': f'All {len(eda_manifest)} original manifest fingerprints unchanged.'})
        pd.DataFrame(result['checks']).to_csv(reports/'validation_checks.csv', index=False)
        elapsed, cpu_used = time.perf_counter()-start, time.process_time()-cpu
        _, peak = tracemalloc.get_traced_memory()
        resources = {'elapsed_seconds': elapsed, 'cpu_seconds': cpu_used, 'python_tracemalloc_peak_bytes': peak,
                     'rss_start_bytes': rss_start, 'rss_end_bytes': _rss(),
                     'scope': 'two verified preprocessing passes and artifact export; excludes kernel startup, unit tests and report rendering',
                     'memory_note': 'RSS endpoints only, not peak RAM; tracemalloc does not measure all native/process allocations.',
                     'python': sys.version, 'platform': platform.platform(),
                     'packages': {m: importlib.metadata.version(m) for m in ['numpy', 'pandas', 'scikit-learn', 'nbformat', 'nbclient']}}
        save_json(reports/'resource_usage.json', resources)
        reproducibility = {'status': 'PASS', 'independent_preprocessing_passes': 2,
                           'pipeline_and_arrays_exactly_equal': True,
                           'iid_noniid_shared_canonical_pipeline': True,
                           'raw_second_moment_diagnostics': result['moments_diagnostics'],
                           'split_seed': 42, 'partition_seed': 42, 'training_seeds_not_used': [42, 123, 456],
                           'test_parsed': False, 'test_transformed': False, 'training_performed': False}
        save_json(reports/'reproducibility.json', reproducibility)
        report = final_report(result, weight, resources, len(eda_manifest))
        (reports/'PREPROCESSING_FINAL_REPORT.md').write_text(report, encoding='utf-8')
        (reports/'bab_iii_iv_draft.md').write_text(academic_narrative(resources), encoding='utf-8')
        outputs = list(data.rglob('*.json')) + list(data.rglob('*.npz')) + [reports/p for p in
                   ['client_class_distribution.csv', 'validation_checks.csv', 'resource_usage.json',
                    'reproducibility.json', 'PREPROCESSING_FINAL_REPORT.md', 'bab_iii_iv_draft.md']]
        manifest = {'schema_version': 1, 'status': 'WARNING', 'technical_validation': 'PASS',
                    'training_authorized': False, 'cohort': 'A', 'run_identity': identity,
                    'source_sha256': source_sha, 'eda_manifest_sha256': digest(root/'results/reports/eda/artifact_manifest.json'),
                    'eda_input_sha256': eda_manifest, 'candidate_global_pos_weight': weight['candidate_global_pos_weight'],
                    'test_parsed': False, 'test_transformed': False,
                    'output_sha256': {p.relative_to(root).as_posix(): digest(p) for p in outputs}}
        save_json(old_path, manifest)
        round_trip = verify_saved(root, result)
        save_json(reports/'round_trip_validation.json', round_trip)
        save_json(reports/'execution_status.json', {'status': 'WARNING', 'technical_validation': 'PASS',
                  'qa_checks_passed': len(result['checks']), 'round_trip': 'PASS',
                  'reason': 'Clinical/minority limitations retained; Notebook03 training protocol pending.',
                  'timestamp_utc': datetime.now(timezone.utc).isoformat()})
        return {'status': 'WARNING', 'technical_validation': 'PASS', 'checks': len(result['checks']),
                'class_distribution': weight, 'resources': resources, 'report': report}
    finally:
        if own_trace:
            tracemalloc.stop()


def final_report(result, weight, resources, count):
    return f'''# Notebook 02 — Laporan Akhir Preprocessing

Status teknis **PASS**; kesiapan tahap berikutnya **WARNING**. Pelatihan belum diotorisasi/dilakukan.

## A. Temuan literatur
Lima referensi wajib, verifikasi, bagian metode, dan batas penerapan ada di [tinjauan literatur](../../../docs/PREPROCESSING_LITERATURE_REVIEW.md).
Dasar literatur dibedakan dari hasil EDA serta rekomendasi engineering dalam [traceability](../../../docs/PREPROCESSING_TRACEABILITY.csv).

## B. Metode terpilih
Delapan fitur dan urutannya tetap. RIAGENDR dipetakan 1→0/2→1 tanpa standardisasi.
Tujuh fitur numerik menggunakan mean dan population variance training, melalui penggabungan momen client dengan algoritma Chan float64.
Satu pipeline kanonis dipakai IID/Non-IID, Logistic Regression dan MLP 32–16, serta ketiga algoritma FL.
Referensi sklearn hanya audit simulasi offline. Monitoring hanya ditransformasi. Nilai ekstrem dipertahankan berdasarkan audit EDA;
StandardScaler tetap peka terhadap nilai ekstrem, sehingga keputusan ini bukan klaim robust atau optimal.

## C. Metode ditolak/ditunda
Tidak ada imputasi karena prediktor lengkap; tidak ada clipping, log, seleksi fitur tambahan, PCA,
oversampling, SMOTE, augmentasi, atau focal loss. [Tabel keputusan](../../../docs/PREPROCESSING_METHOD_DECISIONS.csv) membahas kebutuhan dan biaya setiap pilihan.

## D. Efisiensi sumber daya
Elapsed {resources['elapsed_seconds']:.3f} detik; CPU {resources['cpu_seconds']:.3f} detik.
Puncak alokasi terlacak Python {resources['python_tracemalloc_peak_bytes']/1048576:.2f} MiB.
RSS awal/akhir tersimpan di resource_usage.json; ini bukan pengukuran peak RAM proses.
Cakupan mencakup dua pass preprocessing dan ekspor; tidak mencakup startup kernel/unit test/render laporan.
Dependensi numerik menggunakan instalasi EDA yang ada; PyTorch tidak diperlukan. Pipeline diekspor sekali dan dipakai ulang untuk 36 run.
Array client kecil diekspor eksplisit untuk memenuhi kontrak; training_rows mempertahankan hubungan dengan pool kanonis.

## E. Integritas data dan leakage
Cohort A tetap 1.751; training/monitoring/test 1.260/140/351. Seluruh {count} fingerprint manifest EDA tetap.
Training {weight['positive_training']} IDA/{weight['negative_training']} non-IDA. Label tidak dihitung ulang.
{len(result['checks'])} pemeriksaan lulus; round_trip_validation.json memverifikasi berkas tersimpan.
Split dan partisi tersimpan tidak dibuat ulang; client0/1/2 IID=420/420/420, Non-IID=249/856/155 dengan IDA=51/14/5.
Hash byte test diverifikasi, tetapi CSV test tidak diparse, dieksplorasi, ditransformasi, atau dipakai fitting.
Mean/variance kedua agregasi setara sklearn; setiap peserta mempunyai nilai transformasi identik di kedua skenario.

## F. Class imbalance untuk tahap berikutnya
Candidate global pos_weight={weight['candidate_global_pos_weight']:.1f}, belum diterapkan. Weighted BCE tidak menggandakan pasien.
Pembobotan dapat mengubah precision/recall dan kalibrasi; tidak menjamin objective seluruh algoritma ekuivalen atau menghilangkan heterogenitas.
Pembobotan RF dan pos_weight BCE berbeda secara teknis. Jangan otomatis menambahkan balancing lain atau run baru.

## G. Artefak
- data/processed/preprocessing/: training.npz, monitoring.npz, iid/client_0–2.npz, noniid/client_0–2.npz.
- frozen_pipeline.json: pipeline fitted portabel dengan mean/var/scale; feature_contract.json: fitur/encoding; class_distribution.json: metadata kelas.
- results/reports/preprocessing/: validasi, reproducibility, resource_usage, manifest, round-trip, laporan ini, bab_iii_iv_draft.md.
- docs/: review notebook awal, literature review, keputusan metode, traceability, kontrak Notebook03.
- src/anemia/preprocessing.py: fungsi reusable; tests/test_preprocessing.py: uji integritas/isolation/regresi numerik.

## H. Kesiapan Notebook 03
**WARNING**: artefak preprocessing lulus audit teknis; keputusan eksperimen/pembobotan belum disahkan.
Tidak membuat Notebook03/04 dan tidak melatih model. Kontrak tersedia di docs/NOTEBOOK03_INPUT_CONTRACT.md.

## I. Keterbatasan
Complete-case selection berpotensi bias. Label memakai ferritin kondisional CRP, bukan BRINDA; CRP tanpa AGP dan Hb tanpa koreksi merokok/elevasi.
Training hanya 70 kasus positif (laki-laki 3), client terkecil positif 5; monitoring positif sedikit.
Proporsi sampel bukan estimasi prevalensi nasional berbobot NHANES. Data bukan validasi klinis eksternal.
Ringkasan statistik tidak merupakan secure aggregation/differential privacy. Implementasi pembanding lama belum tersedia.
Lightweight LLM berada di tahap pendukung keputusan berikutnya dan tidak dipakai untuk preprocessing/label.

## J. Keputusan sebelum training
Sahkan aktivasi satu Weighted BCE global (atau alternatif yang dipraputuskan), konfigurasi optimizer/LR/local steps,
FedProx mu, normalisasi FedNova, aturan agregasi loss, metrik utama, threshold dan pemilihan via monitoring,
serta prosedur pembukaan test pada evaluasi akhir. Tiga training seed 42/123/456 tidak mengubah split/pipeline.

Hasil tidak membuktikan peningkatan accuracy/F1, keunggulan pembobotan, atau kesiapan klinis.
'''


def academic_narrative(resources):
    return f'''# Draf Bab III dan Bab IV — Notebook 02

## Bab III — Metode
Penelitian menggunakan Cohort A NHANES 2017–2018 yang telah ditetapkan pada EDA. Split seed42 dan partisi seed42
dipertahankan melalui verifikasi SHA-256 dan identitas peserta. Delapan prediktor mengikuti kontrak apriori;
Hb, ferritin, CRP, SEQN serta turunan matematis yang dilarang tidak menjadi input model.
Tidak dilakukan imputasi karena prediktor training lengkap setelah seleksi cohort. Seleksi complete-case tetap berpotensi bias.
Jenis kelamin dipetakan secara eksplisit menjadi biner, sedangkan tujuh prediktor numerik distandardisasi menggunakan
statistik training yang digabungkan dari tiga client. Akumulasi float64 memakai parallel variance terpusat untuk mengurangi
cancellation, kemudian data model disimpan float32. Satu scaler kanonis digunakan pada seluruh skenario dan algoritma,
agar perbedaan hasil tidak ditimbulkan oleh transformasi antarclient yang berbeda. Nilai ekstrem yang lolos audit EDA
dipertahankan; scaler ini tetap sensitif terhadap outlier. Tidak ada transformasi berdasarkan performa test.
Monitoring hanya menerima transformasi beku; test tidak diparse dan baru ditransformasi pada evaluasi akhir.
Ketimpangan kelas disiapkan sebagai kandidat bobot positif global training, tanpa menerapkan loss/resampling.
Dasar literatur, EDA dan pertimbangan implementasi dipisahkan dalam PREPROCESSING_LITERATURE_REVIEW.md dan PREPROCESSING_TRACEABILITY.csv.
Ringkasan client bukan jaminan privasi; simulasi ini tidak memakai secure aggregation maupun differential privacy.

## Bab IV — Hasil preprocessing
Identitas training sebanyak 1.260 peserta (70 IDA, 1.190 non-IDA) dan monitoring140 dipertahankan.
Pipeline menghasilkan delapan kolom; tujuh kolom numerik memiliki mean mendekati nol dan simpangan baku populasi mendekati satu.
Encoding jenis kelamin bernilai0/1. Pos_weight kandidat17 dihitung hanya dari training dan belum diterapkan.
Ukuran client IID420/420/420 dan Non-IID249/856/155 tidak berubah; jumlah positif Non-IID51/14/5 tetap.
Dua pengulangan menghasilkan parameter dan array yang identik; agregasi kedua partisi setara StandardScaler training dalam toleransi numerik.
Elapsed preprocessing {resources['elapsed_seconds']:.3f} detik dan CPU {resources['cpu_seconds']:.3f} detik hanya berlaku untuk lingkungan/cakupan tercatat,
bukan benchmark umum. Memori Python terlacak dan RSS endpoint dicatat secara terpisah tanpa klaim peak RAM proses.
Hasil ini menunjukkan konsistensi persiapan input, belum menunjukkan performa klasifikasi, keunggulan algoritma, atau kelayakan klinis.
'''
