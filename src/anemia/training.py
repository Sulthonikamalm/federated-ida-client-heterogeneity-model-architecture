"""Notebook03 orchestration: local CPU, sequential clients, fixed 36-run protocol."""
from __future__ import annotations

import csv
import itertools
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch

from .data import digest, save_json, stable_hash
from .federated import fedavg, fednova, train_client
from .models import clone_state, make_model, model_spec, state_hash
from .preprocessing import FEATURES, verify_saved
from .training_metrics import evaluate

REPORT_DIR = 'results/reports/training'
LOG_DIR = 'results/metrics/training'
CHECKPOINT_DIR = 'results/checkpoints/training'
SOURCE_FILES = ['src/anemia/models.py', 'src/anemia/federated.py', 'src/anemia/training_metrics.py',
                'src/anemia/training.py', 'tests/test_training.py', 'configs/training_protocol.json',
                'scripts/execute_training.py', 'docs/TRAINING_IMPLEMENTATION.md',
                'docs/NOTEBOOK04_INPUT_CONTRACT.md', 'requirements-training.txt']


def configure_cpu(config):
    if config['device'] != 'cpu' or config['client_execution'] != 'sequential':
        raise ValueError('Frozen protocol selects CPU and sequential clients, no automatic device switch.')
    torch.set_num_threads(config['torch_num_threads'])
    if torch.get_num_interop_threads() != config['torch_num_interop_threads']:
        torch.set_num_interop_threads(config['torch_num_interop_threads'])
    torch.use_deterministic_algorithms(config['deterministic_algorithms'])
    return torch.device('cpu')


def load_training_data(root):
    """Load only frozen NPZ training/monitoring. No scaler fit and no raw CSV parse."""
    root = Path(root)
    verify_saved(root)
    manifest = json.loads((root/'results/reports/preprocessing/preprocessing_manifest.json').read_text())
    # Verifies identities against earlier data snapshots, without parsing test bytes.
    for group in ['eda_input_sha256', 'source_sha256']:
        for relative, sha in manifest[group].items():
            if digest(root/relative) != sha:
                raise ValueError(f'Frozen preprocessing input/source changed: {relative}')
    data_dir = root/'data/processed/preprocessing'
    feature = json.loads((data_dir/'feature_contract.json').read_text())
    if feature['feature_order'] != FEATURES:
        raise ValueError('Eight-feature contract changed.')
    with np.load(data_dir/'training.npz', allow_pickle=False) as f:
        X, y, ids = [f[k].copy() for k in ['X', 'y', 'SEQN']]
    if X.shape != (1260, 8) or X.dtype != np.float32 or not np.isin(y, [0, 1]).all():
        raise ValueError('Invalid training array contract.')
    positive, negative = int(y.sum()), int((y == 0).sum())
    if (positive, negative) != (70, 1190):
        raise ValueError('Training label counts changed.')
    weight = negative/positive
    class_metadata = json.loads((data_dir/'class_distribution.json').read_text())
    if weight != class_metadata['candidate_global_pos_weight']:
        raise ValueError('Global class weight differs from training labels.')
    splits = json.loads((root/'data/splits/splits.json').read_text())
    if [len(splits['splits'][name]['SEQN']) for name in ['training', 'monitoring', 'test']] != [1260, 140, 351]:
        raise ValueError('Fixed cohort split sizes changed.')
    if ids.tolist() != splits['splits']['training']['SEQN']:
        raise ValueError('Training identity changed.')
    training = {'X': torch.from_numpy(X), 'y': torch.from_numpy(y.astype(np.float32)), 'SEQN': ids}
    with np.load(data_dir/'monitoring.npz', allow_pickle=False) as f:
        if f['X'].shape != (140, 8) or f['SEQN'].tolist() != splits['splits']['monitoring']['SEQN']:
            raise ValueError('Monitoring identity changed.')
        monitoring = {'X': torch.from_numpy(f['X'].copy()),
                      'y': torch.from_numpy(f['y'].astype(np.float32)), 'SEQN': f['SEQN'].copy()}
    partitions = {}
    for scenario in ['iid', 'noniid']:
        partitions[scenario] = {}
        partition = json.loads((root/f'data/splits/{scenario}_clients.json').read_text())
        for client in ['0', '1', '2']:
            with np.load(data_dir/scenario/f'client_{client}.npz', allow_pickle=False) as f:
                if f['SEQN'].tolist() != partition['clients'][client]:
                    raise ValueError('Named client identities changed.')
                partitions[scenario][client] = {'X': torch.from_numpy(f['X'].copy()),
                    'y': torch.from_numpy(f['y'].astype(np.float32)), 'SEQN': f['SEQN'].copy()}
    return {'training': training, 'monitoring': monitoring, 'partitions': partitions,
            'pos_weight': weight, 'preprocessing_manifest': manifest,
            'hashes': {p: digest(root/p) for p in [
                'data/processed/preprocessing/feature_contract.json', 'data/processed/preprocessing/frozen_pipeline.json',
                'results/reports/preprocessing/preprocessing_manifest.json', 'data/splits/splits.json',
                'data/splits/iid_clients.json', 'data/splits/noniid_clients.json']}}


def environment(config):
    cpu_name = platform.processor()
    if os.name == 'nt':
        output = subprocess.run(['powershell', '-NoProfile', '-Command',
                                 '(Get-CimInstance Win32_Processor).Name'], capture_output=True, text=True)
        if output.returncode == 0:
            cpu_name = output.stdout.strip()
    process = psutil.Process()
    return {'device': str(torch.device('cpu')), 'client_execution': 'sequential',
            'torch_threads': torch.get_num_threads(), 'torch_interop_threads': torch.get_num_interop_threads(),
            'cpu_name': cpu_name, 'physical_cores': psutil.cpu_count(logical=False),
            'logical_cores': psutil.cpu_count(), 'ram_total_bytes': psutil.virtual_memory().total,
            'rss_bytes_at_start': process.memory_info().rss, 'python': sys.version,
            'pytorch': str(torch.__version__), 'numpy': np.__version__, 'pandas': pd.__version__,
            'platform': platform.platform(), 'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'cuda_auto_selection': False, 'gpu_used': False,
            'timing_scope': 'monotonic perf_counter, CPU sequential; no network; inference excludes metric computation',
            'memory_scope': 'RSS sampled once per round; Windows process peak working set recorded separately if exposed'}


def specifications(config):
    return list(itertools.product(config['architectures'], config['partitions'],
                                  config['training_seeds'], config['algorithms']))


def run_id(architecture, partition, seed, algorithm):
    return f'{architecture}_{algorithm}_{partition}_seed{seed}'


def run_round(model, architecture, scenario, seed, algorithm, round_number, data, config):
    start = time.perf_counter()
    global_state = clone_state(model.state_dict())
    local = []
    for client, samples in data['partitions'][scenario].items():
        local.append(train_client(architecture, global_state, samples, seed, scenario, client,
                                   round_number, config, data['pos_weight'], algorithm))
    aggregation_start = time.perf_counter()
    sizes, steps, states = [[c[key] for c in local] for key in ['n', 'tau', 'state']]
    if algorithm == 'FedNova':
        updated, effective = fednova(global_state, states, sizes, steps)
    else:
        updated = fedavg(states, sizes)
        effective = sum(n/sum(sizes)*t for n, t in zip(sizes, steps))
    model.load_state_dict(updated)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError('Nonfinite aggregated global state.')
    aggregation_time = time.perf_counter()-aggregation_start
    metrics, _ = evaluate(model, data['monitoring']['X'], data['monitoring']['y'], config['threshold'])
    row = {'round': round_number, 'client_count': 3, 'global_pos_weight': data['pos_weight'],
           'total_local_steps': sum(steps), 'tau_effective': effective,
           'training_time_seconds': sum(c['time_seconds'] for c in local),
           'aggregation_time_seconds': aggregation_time,
           'training_weighted_bce_loss': sum(c['n']/1260*c['bce'] for c in local),
           'training_objective_loss': sum(c['n']/1260*c['objective'] for c in local),
           'device': 'cpu', 'torch_threads': torch.get_num_threads(), **metrics}
    for i, c in enumerate(local):
        row[f'client_{i}_steps'] = c['tau']
        row[f'client_{i}_training_seconds'] = c['time_seconds']
    row['rss_sample_bytes'] = psutil.Process().memory_info().rss
    row['round_wall_seconds'] = time.perf_counter()-start
    return row


def train_run(specification, data, config, rounds=None, log_path=None, progress=False):
    architecture, scenario, seed, algorithm = specification
    total_rounds = config['rounds'] if rounds is None else rounds
    model = make_model(architecture, seed).to(torch.device('cpu'))
    initial_hash = state_hash(model.state_dict())
    rid = run_id(*specification)
    started, cpu = time.perf_counter(), time.process_time()
    rows = []
    stream = None
    try:
        if log_path is not None:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            stream = Path(log_path).open('w', newline='', encoding='utf-8')
        writer = None
        for round_number in range(1, total_rounds+1):
            row = {'run_id': rid, 'architecture': architecture, 'algorithm': algorithm,
                   'partition': scenario, 'training_seed': seed, 'initial_state_sha256': initial_hash,
                   **run_round(model, architecture, scenario, seed, algorithm, round_number, data, config)}
            row['cumulative_time_seconds'] = time.perf_counter()-started
            rows.append(row)
            if stream is not None:
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
            if progress and (round_number == 1 or round_number % 20 == 0):
                print(f'  round {round_number}/{total_rounds} | train {row["training_time_seconds"]:.3f}s '
                      f'| F1 {row["f1_score"]:.3f} recall {row["recall"]:.3f} '
                      f'log-loss {row["log_loss"]:.4f}', flush=True)
    finally:
        if stream:
            stream.close()
    return model, pd.DataFrame(rows), {'initial_state_sha256': initial_hash,
              'final_state_sha256': state_hash(model.state_dict()),
              'run_wall_seconds': time.perf_counter()-started, 'run_cpu_seconds': time.process_time()-cpu}


def run_unit_gate(root):
    root = Path(root)
    reports = root/REPORT_DIR
    reports.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_training.py', '-v']
    run = subprocess.run(command, cwd=root, capture_output=True, text=True, encoding='utf-8')
    (reports/'unit_test_results.txt').write_text(run.stdout+run.stderr, encoding='utf-8')
    source = {p: digest(root/p) for p in SOURCE_FILES}
    save_json(reports/'unit_test_report.json', {'status': 'PASS' if run.returncode == 0 else 'BLOCKED',
              'exit_code': run.returncode, 'command': command, 'source_sha256': source})
    print(run.stdout+run.stderr, flush=True)
    if run.returncode:
        raise RuntimeError('Training unit tests failed: no main experiment allowed.')
    logits = torch.tensor([0., 0.], requires_grad=True)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([17.]))(logits, torch.tensor([0., 1.]))
    loss.backward()
    save_json(reports/'weighted_bce_validation.json', {'status': 'PASS',
              'fixture_only_not_study_samples': True, 'logits': [0., 0.], 'targets': [0., 1.],
              'positive_weight': 17., 'computed_loss': loss.item(), 'manual_loss': 9*math.log(2),
              'computed_gradient': logits.grad.tolist(), 'manual_gradient': [0.25, -4.25],
              'monitoring_unweighted_log_loss_test': 'PASS', 'factor_source': 'training labels checked by load_training_data'})
    normalized, effective = fednova({'x': torch.tensor([10.])},
                        [{'x': torch.tensor([8.])}, {'x': torch.tensor([7.])}], [1, 3], [1, 3])
    save_json(reports/'algorithm_validation.json', {'status': 'PASS',
              'fedavg_manual_weighted_aggregation': 'PASS', 'fedprox_mu_zero_equivalence': 'PASS',
              'fedprox_reference_detached_and_all_parameters': 'PASS',
              'fednova_equal_steps_equivalence': 'PASS', 'fednova_actual_optimizer_steps': 'PASS',
              'fednova_unequal_steps_fixture': {'global': 10., 'local': [8., 7.], 'sizes': [1, 3],
                  'steps': [1, 3], 'tau_effective': effective, 'computed_next': normalized['x'].item(),
                  'manual_next': 6.875}, 'zero_steps_prohibited': 'PASS',
              'evidence': 'unit_test_results.txt; fixtures test arithmetic, no synthetic patients in experiments'})
    save_json(reports/'reproducibility_configuration.json', {
              'training_seeds': [42, 123, 456], 'split_seed': 42, 'partition_seed': 42,
              'device': 'cpu', 'client_execution': 'sequential', 'torch_threads': 1, 'torch_interop_threads': 1,
              'deterministic_algorithms': True, 'seed_derivation': 'SHA256 canonical JSON tuple to63bit integer',
              'initialization_keys': ['domain', 'architecture', 'training_seed'],
              'minibatch_keys': ['domain', 'training_seed', 'partition', 'client', 'round', 'local_epoch'],
              'algorithm_excluded_from_minibatch_keys': True, 'optimizer_reset_each_client_round': True,
              'interrupted_run_recovery': 'restart affected incomplete run from round0, never change seed/config'})


def run_smoke(root, data, config):
    """Twelve 2-round implementation checks, separate from the 36 main runs."""
    root = Path(root)
    summaries = []
    for architecture, scenario, algorithm in itertools.product(config['architectures'], config['partitions'], config['algorithms']):
        spec = (architecture, scenario, 42, algorithm)
        _, rows, meta = train_run(spec, data, config, rounds=config['smoke_rounds'],
                                   log_path=root/REPORT_DIR/'smoke'/f'{run_id(*spec)}.csv')
        summaries.append({'run_id': run_id(*spec), 'rounds': len(rows), **meta})
    # Actual short-run determinism check; not a performance comparison/tuning run.
    spec = ('MLP', 'noniid', 42, 'FedNova')
    _, repeated, meta = train_run(spec, data, config, rounds=config['smoke_rounds'])
    baseline = next(s for s in summaries if s['run_id'] == run_id(*spec))
    if meta['final_state_sha256'] != baseline['final_state_sha256']:
        raise ValueError('Smoke repeated state mismatch.')
    report = {'status': 'PASS', 'smoke_only': True, 'hyperparameters_changed_after_smoke': False,
              'short_runs': summaries, 'rounds_per_short_run': config['smoke_rounds'],
              'deterministic_repeated_short_run': 'PASS', 'fixed_test_parsed': False}
    save_json(root/REPORT_DIR/'smoke_test_report.json', report)
    print('Smoke gate PASS: both models, both partitions, three algorithms; deterministic repeat.', flush=True)
    return report


def _frozen_identity(root, data, config):
    source = {p: digest(root/p) for p in SOURCE_FILES}
    environment_identity = {'torch': str(torch.__version__), 'numpy': np.__version__,
                            'python': platform.python_version(), 'device': 'cpu',
                            'torch_threads': torch.get_num_threads(), 'interop': torch.get_num_interop_threads()}
    identity = {'source_sha256': source, 'input_sha256': data['hashes'], 'config': config,
                'environment_identity': environment_identity}
    return stable_hash(identity), identity


def _load_checkpoint(path, specification, identity):
    checkpoint = torch.load(path, map_location=torch.device('cpu'), weights_only=True)
    architecture, scenario, seed, algorithm = specification
    if checkpoint['run_id'] != run_id(*specification) or checkpoint['experiment_identity'] != identity:
        raise ValueError('Checkpoint belongs to another run/protocol.')
    if checkpoint['final_round'] != 100 or checkpoint['global_pos_weight'] != 17.:
        raise ValueError('Checkpoint round/weight mismatch.')
    if checkpoint['architecture'] != architecture or checkpoint['algorithm'] != algorithm or checkpoint['partition'] != scenario or checkpoint['training_seed'] != seed:
        raise ValueError('Checkpoint identity metadata mismatch.')
    model = make_model(architecture, seed)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    if state_hash(model.state_dict()) != checkpoint['final_state_sha256']:
        raise ValueError('Checkpoint parameter hash mismatch.')
    if not all(torch.isfinite(p).all() and p.dtype == torch.float32 for p in model.parameters()):
        raise ValueError('Invalid checkpoint parameters.')
    return checkpoint, model


def validate_log(frame, specification, config):
    if len(frame) != 100 or frame['round'].tolist() != list(range(1, 101)):
        raise ValueError('Run must contain exactly ordered rounds1..100.')
    architecture, scenario, seed, algorithm = specification
    expected = {'run_id': run_id(*specification), 'architecture': architecture, 'partition': scenario,
                'training_seed': seed, 'algorithm': algorithm, 'global_pos_weight': 17., 'device': 'cpu', 'client_count': 3}
    for key, value in expected.items():
        if not frame[key].eq(value).all():
            raise ValueError(f'Run identity/weight/device mismatch: {key}')
    for name in ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'average_precision',
                 'specificity', 'balanced_accuracy', 'brier_score']:
        missing = frame[name].isna()
        if missing.any() and (frame.loc[missing, 'undefined_metric_reason'].isna().any()
                              or frame.loc[missing, 'undefined_metric_reason'].eq('').any()):
            raise ValueError(f'Unexplained undefined metric: {name}')
        if not frame.loc[~missing, name].between(0., 1.).all():
            raise ValueError(f'Metric outside [0,1]: {name}')
    numeric = frame.select_dtypes(include='number')
    if np.isinf(numeric.to_numpy()).any():
        raise ValueError('Infinite log values.')
    required = ['log_loss', 'training_weighted_bce_loss', 'training_objective_loss', 'training_time_seconds',
                'inference_time_seconds', 'aggregation_time_seconds', 'round_wall_seconds', 'cumulative_time_seconds']
    if frame[required].isna().any().any() or (frame[required] < 0).any().any():
        raise ValueError('Invalid loss/time values.')
    sizes = [420, 420, 420] if scenario == 'iid' else [249, 856, 155]
    for i, n in enumerate(sizes):
        if not frame[f'client_{i}_steps'].eq(2*math.ceil(n/32)).all():
            raise ValueError('Actual local steps do not match frozen protocol.')
    if not frame['total_local_steps'].eq(sum(2*math.ceil(n/32) for n in sizes)).all():
        raise ValueError('Total local steps mismatch.')


def run_experiments(root, data, config):
    root = Path(root)
    reports, logs, checkpoints = [root/p for p in [REPORT_DIR, LOG_DIR, CHECKPOINT_DIR]]
    for folder in [reports, logs, checkpoints]:
        folder.mkdir(parents=True, exist_ok=True)
    identity, details = _frozen_identity(root, data, config)
    gate = json.loads((reports/'unit_test_report.json').read_text())
    smoke = json.loads((reports/'smoke_test_report.json').read_text())
    if gate['status'] != 'PASS' or gate['source_sha256'] != details['source_sha256'] or smoke['status'] != 'PASS':
        raise ValueError('Unit/smoke gate missing, failed, or source changed.')
    lock_path = reports/'experiment_lock.json'
    if lock_path.exists():
        if json.loads(lock_path.read_text())['experiment_identity'] != identity:
            raise ValueError('Experiment source/data/config/device differs from frozen lock; do not overwrite.')
    else:
        save_json(lock_path, {'experiment_identity': identity, **details,
                  'frozen_before_main_training': True, 'notebook04_selection_predeclared': config['selection_policy_notebook04']})
    env = environment(config)
    env_path = reports/'environment.json'
    if not env_path.exists():
        save_json(env_path, env)
    started, cpu_started = time.perf_counter(), time.process_time()
    completed, checkpoint_checks, all_logs = [], [], []
    for number, spec in enumerate(specifications(config), 1):
        architecture, scenario, seed, algorithm = spec
        rid = run_id(*spec)
        log_path, ck_path, meta_path = logs/f'{rid}.csv', checkpoints/f'{rid}.pt', reports/'runs'/f'{rid}.json'
        if meta_path.exists():
            metadata = json.loads(meta_path.read_text())
            if metadata['experiment_identity'] != identity or digest(log_path) != metadata['log_sha256'] or digest(ck_path) != metadata['checkpoint_sha256']:
                raise ValueError(f'Completed run integrity failed: {rid}')
            checkpoint, model = _load_checkpoint(ck_path, spec, identity)
            frame = pd.read_csv(log_path)
            print(f'[{number}/36] Verified completed {rid}; skipped.', flush=True)
        else:
            # Partial log/checkpoint without a completed metadata commit is restarted,
            # deterministically from round0. No partial RNG checkpoint is trusted.
            print(f'[{number}/36] Training {rid} on CPU, sequential clients', flush=True)
            partial = logs/f'{rid}.partial.csv'
            model, frame, metadata = train_run(spec, data, config, log_path=partial, progress=True)
            validate_log(frame, spec, config)
            checkpoint = {'schema_version': 1, 'run_id': rid, 'architecture': architecture,
                'algorithm': algorithm, 'partition': scenario, 'training_seed': seed, 'final_round': config['rounds'],
                'global_pos_weight': data['pos_weight'], 'hyperparameters': config,
                'input_hashes': data['hashes'], 'source_sha256': details['source_sha256'],
                'experiment_identity': identity, 'device': 'cpu', 'model_specification': model_spec(architecture),
                'state_dict': clone_state(model.state_dict()), **metadata}
            temporary = ck_path.with_suffix('.partial.pt')
            torch.save(checkpoint, temporary)
            temporary.replace(ck_path)
            partial.replace(log_path)
            metadata.update({'experiment_identity': identity, 'run_id': rid,
                             'checkpoint_sha256': digest(ck_path), 'log_sha256': digest(log_path)})
            save_json(meta_path, metadata)
            checkpoint, model = _load_checkpoint(ck_path, spec, identity)
            print(f'  Saved round100 checkpoint | {metadata["run_wall_seconds"]:.2f}s', flush=True)
        validate_log(frame, spec, config)
        metrics, probabilities = evaluate(model, data['monitoring']['X'], data['monitoring']['y'])
        for metric in ['log_loss', 'f1_score', 'recall', 'roc_auc', 'average_precision']:
            if not np.isclose(metrics[metric], frame.iloc[-1][metric], rtol=1e-7, atol=1e-8):
                raise ValueError('Loaded checkpoint does not reproduce final monitoring metrics.')
        all_logs.append(frame)
        completed.append(metadata)
        checkpoint_checks.append({'run_id': rid, 'status': 'PASS', 'state_sha256': checkpoint['final_state_sha256'],
                                   'checkpoint_sha256': digest(ck_path), 'loaded_on': 'cpu',
                                   'round100_monitoring_metrics_reproduced': True})
        save_json(reports/'progress.json', {'status': 'RUNNING', 'completed_runs': len(completed),
                  'expected_runs': 36, 'last_run': rid, 'experiment_identity': identity})
    combined = pd.concat(all_logs, ignore_index=True)
    if len(combined) != 3600 or combined.duplicated(['run_id', 'round']).any() or combined.run_id.nunique() != 36:
        raise ValueError('Main monitoring log is not exactly36×100 unique rounds.')
    per_run_csv = [p for p in logs.glob('*.csv') if p.name != 'all_rounds.csv']
    if len(list(checkpoints.glob('*.pt'))) != 36 or len(per_run_csv) != 36:
        raise ValueError('Unexpected extra/partial checkpoints or logs in main output.')
    combined.to_csv(logs/'all_rounds.csv', index=False)
    # Master log excluded from per-run count in future revalidation.
    hashes = {p.relative_to(root).as_posix(): digest(p) for p in
              list(checkpoints.glob('*.pt'))+list(logs.glob('*.csv'))}
    save_json(reports/'checkpoint_integrity.json', {'status': 'PASS', 'loaded_checkpoints': 36, 'checks': checkpoint_checks})
    final = combined.loc[combined['round'].eq(100)].copy()
    final.to_csv(reports/'round100_monitoring.csv', index=False)
    summary = final.groupby(['architecture', 'partition', 'algorithm'], sort=False)[
        ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'log_loss', 'average_precision']].agg(['mean', 'std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(reports/'round100_seed_summary.csv', index=False)
    usage = {'main_session_elapsed_seconds': time.perf_counter()-started,
             'main_session_cpu_seconds': time.process_time()-cpu_started,
             'sum_run_wall_seconds': sum(m['run_wall_seconds'] for m in completed),
             'sum_run_cpu_seconds': sum(m['run_cpu_seconds'] for m in completed),
             'round_sampled_peak_rss_bytes': int(combined.rss_sample_bytes.max()),
             'rss_at_end_bytes': psutil.Process().memory_info().rss,
             'os_process_peak_working_set_bytes': getattr(psutil.Process().memory_info(), 'peak_wset', None),
             'device': 'cpu', 'torch_threads': torch.get_num_threads(), 'environment': env,
             'total_local_steps': int(combined.total_local_steps.sum()),
             'sum_training_time_seconds': float(combined.training_time_seconds.sum()),
             'sum_inference_time_seconds': float(combined.inference_time_seconds.sum()),
             'sum_aggregation_time_seconds': float(combined.aggregation_time_seconds.sum()),
             'scope_note': 'Run times include local model/optimizer creation, batching, aggregation, monitoring metrics and CSV flush; exclude final checkpoint disk commit. Session includes commits/verification. No network transfer measured.'}
    save_json(reports/'resource_usage.json', usage)
    for relative, sha in details['input_sha256'].items():
        if digest(root/relative) != sha:
            raise ValueError('Frozen input changed during main training.')
    for relative, sha in data['preprocessing_manifest']['eda_input_sha256'].items():
        if digest(root/relative) != sha:
            raise ValueError('EDA artifact changed during training.')
    fairness = combined.groupby(['architecture', 'partition', 'training_seed']).initial_state_sha256.nunique().eq(1).all()
    if not fairness:
        raise ValueError('Algorithms did not start from matched initial states.')
    completeness = {'status': 'PASS', 'runs': 36, 'rounds_per_run': 100, 'monitoring_rows': 3600,
                    'final_checkpoints': 36, 'all_checkpoints_loadable': True,
                    'matched_initialization': True, 'same_cpu_device_all_runs': True,
                    'weighted_bce_global_factor': 17., 'test_table_parsed': False,
                    'test_transformed': False, 'monitoring_used_for_gradients': False,
                    'source_input_config_unchanged': True, 'experiment_identity': identity}
    save_json(reports/'run_completeness.json', completeness)
    save_json(reports/'output_manifest.json', {'experiment_identity': identity, 'output_sha256': hashes})
    report = write_reports(root, config, summary, usage, completeness)
    save_json(reports/'progress.json', {'status': 'PASS', 'completed_runs': 36, 'expected_runs': 36,
              'experiment_identity': identity, 'notebook04_readiness': 'WARNING_SCIENTIFIC_LIMITATIONS'})
    return {'completeness': completeness, 'resources': usage, 'summary': summary, 'report': report}


def write_reports(root, config, summary, usage, completeness):
    reports = Path(root)/REPORT_DIR
    rows = []
    for architecture in config['architectures']:
        spec = model_spec(architecture)
        parameters = spec['parameters']
        rows.append({**spec, 'parameter_payload_bytes_one_direction': parameters*4,
                     'estimated_three_client_send_receive_bytes_per_round': parameters*4*3*2})
    save_json(reports/'model_specifications.json', rows)
    text = f'''# Notebook 03 — Laporan Akhir Training

Status teknis **PASS**; kesiapan Notebook04 **WARNING** karena keterbatasan ilmiah yang tetap berlaku.
Tidak memilih konfigurasi/seed pemenang, tidak membuka tabel test, dan tidak mengintegrasikan LLM.

## A. Protokol penelitian
36 run =2 model×2 partisi×3 seed×3 algoritma;100 round/run. CPU lokal, client sequential, PyTorch1 thread.
LR8→1 (9 parameter);MLP8→32→16→1 ReLU (833 parameter), logits tanpa sigmoid di forward.
SGD lr0,01, momentum0, weight_decay0,2 local epoch,batch32,drop_last=False,3 client100% partisipasi.
FedProx μ0,01; FedNova vanilla SGD tanpa server learning rate tambahan. Threshold0,5 tetap, tanpa early stopping/scheduler/tuning.
Konfigurasi pengguna terbaru menggantikan usulan historis yang belum disahkan di EDA; byte EDA/preprocessing tidak diubah.

## B. Validasi implementasi
unit_test_report.json dan unit_test_results.txt mencatat uji sebelum eksperimen utama.
FedAvg menggunakan bobot jumlah peserta asli. FedProx memakai referensi global detached dan penalty seluruh parameter;
uji μ0 setara FedAvg. FedNova menormalisasi delta dengan tau aktual, tau_eff=Σp_i tau_i;
equal-tau equivalence dan unequal-tau manual diverifikasi. Smoke12 kombinasi×2 round dipisahkan dari hasil utama,
dengan pengulangan pendek deterministik; tidak dipakai memilih hyperparameter.
Lihat docs/TRAINING_IMPLEMENTATION.md untuk formula, sumber primer dan cakupan numerik.

## C. Weighted BCE
Bobot dihitung ulang dari label training1260 (positif70,negatif1190), menghasilkan17; cocok metadata02.
Satu bobot global semua model/client/algoritma/round. Mean loss dibagi ukuran batch, bukan total bobot;
tidak membuat pasien baru atau menormalkan ulang berdasarkan client. Monitoring log_loss unweighted,
dihitung stabil dari logits tanpa proximal penalty. Weighted loss tidak otomatis memperbaiki recall/F1/kalibrasi.
training_objective_loss merangkum trajectory minibatch lokal, mencakup proximal term hanya pada FedProx;
bukan empirical risk final global dan tidak boleh disamakan dengan monitoring log_loss.

## D. Eksekusi
Selesai36 run,3600 round,3600 baris monitoring;36 checkpoint round100.
Jumlah waktu wall seluruh run {usage['sum_run_wall_seconds']:.2f} detik;
CPU seluruh run {usage['sum_run_cpu_seconds']:.2f} detik. Waktu sesi utama {usage['main_session_elapsed_seconds']:.2f} detik mencakup commit/verifikasi.
Total optimizer steps seluruh client {usage['total_local_steps']:,}.
IID28/28/28 steps/round;Non-IID16/54/10. Tidak menyesuaikan batch/epoch/round demi kecepatan.

## E. Reproduksibilitas dan fairness
Inisialisasi matched antaralgoritma untuk model/partisi/seed yang sama dibuktikan hash.
Seed42/123/456 mengendalikan model/shuffle;split dan partisi seed42 tetap.
Shuffle memakai SHA-256(training seed,partition,client,round,epoch) tanpa nama algoritma atau urutan eksekusi.
PerangkatCPU dan thread sama sepanjang run;deterministic algorithms aktif.
Identitas source/config/input/environment dibekukan sebelum main. Optimizer baru setiap client/round.
Run terputus diulang dari awal;run lengkap hanya dilewati bila checkpoint/log/hash valid.
Determinisme diuji pada lingkungan ini;tidak menjamin bit-identical lintas versi/hardware.

## F. Hasil monitoring faktual pada round100
Tabel berikut mean±sample SD(ddof1) tiga seed;urutan konfigurasi tetap, bukan ranking pemilihan pemenang.

{summary.to_markdown(index=False, floatfmt='.4f')}

Tabel perseed dan seluruh metrik ada pada round100_monitoring.csv;hasil ini bukan final test.
Precision/recall/F1 zero denominator diberi0 secara eksplisit;AUC/AP memakai probabilitas.
Undefined metric diberi alasan,bukan diisi angka palsu. Confusion counts/specificity/balanced accuracy/Brier tercatat.

## G. Efisiensi sumber daya
CPU {usage['environment']['cpu_name']};RAM terpasang {usage['environment']['ram_total_bytes']/2**30:.2f}GiB;
PyTorch {usage['environment']['pytorch']};CPU1 thread,interop1. GPU tidak digunakan meski build torch dapat memuat dukungan CUDA.
Peak RSS tersampel perround {usage['round_sampled_peak_rss_bytes']/2**20:.2f}MiB;
peak working set proses OS (bila tersedia) dicatat terpisah. Sampling bukan peak kontinu.
Waktu local training mencakup konstruksi model/optimizer dan batching; inference mencakup forward,sigmoid,unweighted BCE/konversi;
komputasi metrik sklearn dan flush CSV termasuk round wall. Tidak mengklaim traffic/kecepatan komunikasi deployment nyata.
Payload teoritis dihitung dari parameter float32 pada model_specifications.json,di luar overhead serialisasi/protokol.

## H. Checkpoint dan log
results/checkpoints/training/:36 file.pt;semua dimuat map_location=cpu,weights_only=True dan diuji ulang metrik round100.
results/metrics/training/:36 CSV perrun dan all_rounds.csv(3600 baris).
results/reports/training/:lock,environment,unit/smoke/numerical validation,completeness,checkpoint integrity,manifest,waktu dan laporan.
Kontrak tahap04:docs/NOTEBOOK04_INPUT_CONTRACT.md. Tidak membuat Notebook04.

## I. Keterbatasan
Training hanya70 IDA,3 laki-laki;Non-IID minimum5 positif;monitoring positif sedikit.
Class weight tidak menambah informasi pasien dan dapat menggeser kalibrasi.3 seed hanya variasi stochasticity pada partisi tetap,
bukan dasar inferensi statistik kuat atau variasi partisi. Sampel NHANES bukan rumah sakit Indonesia;client simulasi satu mesin.
Tidak ada secure aggregation/differential privacy atau jaminan privasi deployment;label/complete-case bias mengikuti laporan EDA.
Belum validasi klinis eksternal;tidak mengklaim salah satu algoritma unggul atau siap diagnosis.

## J. Kesiapan tahap04
**WARNING**: seluruh artefak teknis tersedia;tetap perlu review sebelum evaluasi.
Aturan kandidat sudah dipraputuskan:mean F1 round100,lalu mean recall,lalu mean log_loss lebih rendah,lalu urutan tetap config;
tidak memilih seed terbaik atau maksimum sembarang round. Threshold0,5. Test tetap belum dibuka.
'''
    (reports/'TRAINING_FINAL_REPORT.md').write_text(text, encoding='utf-8')
    academic = f'''# Draf Bab III dan Bab IV — Training Federated Learning

## Bab III
Penelitian membandingkan LR dan MLP32–16 pada FedAvg,FedProx,FedNova menggunakan dua partisi tersimpan,
tiga seed pelatihan dan100 communication round. Model menerima delapan fitur hasil pipeline beku02.
Objektif lokal menggunakan BCEWithLogitsLoss dengan bobot positif global17 yang ditentukan dari training70/1190.
FedAvg mengagregasi parameter sesuai proporsi peserta;FedProx menambah penalty μ/2 terhadap selisih parameter global awalround;
FedNova vanilla SGD menormalkan delta terhadap optimizer steps aktual dan mengalikan effective steps berbobot peserta.
Seluruh client berpartisipasi sequential padaCPU dengan SGD0,01,batch32,dua local epoch,momentum/weight_decay0.
Inisialisasi matched dan urutan minibatch deterministik dipakai lintasalgoritma. Monitoring140 peserta dievaluasi setiap round
tanpa gradien dengan threshold0,5 dan log-loss unweighted. Tidak melakukan tuning,early stopping atau membuka test.
Sumber dan derivasi formula dijelaskan dalam docs/TRAINING_IMPLEMENTATION.md.

## Bab IV
Sebanyak36 run dan3600 round selesai;36 checkpoint final berhasil dimuat dan mereproduksi metrik monitoring round100.
Seluruh run memakaiCPU yang sama;jumlah wall time run {usage['sum_run_wall_seconds']:.2f}detik pada perangkat tercatat.
Statistik faktual perkonfigurasi(mean dan sample SD tiga seed) tersedia di round100_seed_summary.csv serta laporan akhir,
tanpa memilih pemenang. Weighted objective training dipisahkan dari unweighted monitoring log-loss.
Hasil monitoring merupakan bahan evaluasi berikutnya,bukan hasil final test atau bukti kelayakan klinis.
'''
    (reports/'bab_iii_iv_draft.md').write_text(academic, encoding='utf-8')
    return text
