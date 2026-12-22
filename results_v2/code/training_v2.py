# %% environment
"""Integrated Notebook 03 V2 implementation. Definitions are embedded in the notebook."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import io
import itertools
import json
import math
import os
import platform
import random
import sys
import time
import traceback
import warnings
import importlib.metadata

import numpy as np
import pandas as pd
import psutil
import torch
from torch import nn
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             roc_auc_score)
from IPython.display import display, Markdown

ROOT = Path.cwd().resolve()
if not (ROOT/'configs/training_protocol.json').exists():
    ROOT = ROOT.parent
assert (ROOT/'configs/training_protocol.json').exists(), 'Run from project root or notebooks/.'
OUT = ROOT/'results_v2'
FEATURES = ['RIDAGEYR', 'RIAGENDR', 'LBXRBCSI', 'LBXMCVSI', 'LBXRDW', 'LBXWBCSI', 'LBXPLTSI', 'LBXMPSI']
MODELS = ['LR', 'MLP', 'MLP_LN', 'ResMLP']
ALGORITHMS = ['FedAvg', 'FedProx', 'FedNova']
SCENARIOS = {'iid': None, 'noniid_alpha_0p5': 0.5, 'noniid_alpha_0p1': 0.1}
SEEDS = [42, 123, 456]
CFG = {'version': 'federated-anemia-training-v2', 'models': MODELS, 'algorithms': ALGORITHMS,
       'scenarios': SCENARIOS, 'training_seeds': SEEDS, 'rounds': 100, 'local_epochs': 2,
       'batch_size': 32, 'drop_last': False, 'optimizer': 'SGD', 'learning_rate': 0.01,
       'momentum': 0.0, 'weight_decay': 0.0, 'client_count': 3, 'participation': 1.0,
       'pos_weight': 17.0, 'fedprox_mu': 0.01, 'threshold': 0.5, 'device': 'cpu',
       'torch_threads': 1, 'torch_interop_threads': 1, 'deterministic_algorithms': True,
       'partition_seed': 42, 'minimum_client_size': 32, 'maximum_partition_attempts': 100,
       'partition_acceptance': 'Inherited V1 minimum-size-only rule, no seed retry or performance selection',
       'loss': 'BCEWithLogitsLoss(pos_weight=17), mean over batch examples',
       'monitoring_loss': 'Unweighted BCEWithLogitsLoss over all 140 participants',
       'fednova': 'tau_eff=sum(p_k*tau_k); w_next=w-tau_eff*sum(p_k*(w-w_k)/tau_k)',
       'client_execution': 'sequential; optimizer reset every client/round',
       'checkpoint_policy': 'final round 100 only; resume validates receipts, logs, state and predictions',
       'undefined_metric_policy': 'NaN with explicit reason for zero denominator; never fabricated',
       'seed_policy': {'partition': 42,
           'initialization': 'SHA256(domain=initial_model_v1, model, training_seed), independent of scenario/algorithm',
           'minibatch': 'SHA256(domain=minibatch_v1, seed, scenario, client, round, epoch), excludes model/algorithm',
           'scope': 'Python/NumPy/Torch seeded; independent local generators; no run-order dependence'},
       'test_history': 'Fixed test opened in V1 before V2 design; exploratory extension, not independent confirmation',
       'test_access': 'PROHIBITED', 'selection': 'No checkpoint/configuration selection in Notebook03; round100 for every run'}
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

def install_access_guard(root, output):
    """Audit-hook deny test/raw payload access and writes outside V2; receipt logs reads."""
    reads, denied = set(), []
    root_s, out_s = os.path.normcase(str(root)), os.path.normcase(str(output))
    def guard(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        if not (path == root_s or path.startswith(root_s + os.sep)):
            return
        rel = os.path.relpath(path, root_s).replace('\\', '/').lower()
        mode, flags = args[1], args[2]
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or bool(
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if writing and not (path == out_s or path.startswith(out_s + os.sep)):
            denied.append({'path': rel, 'operation': 'write'})
            raise PermissionError('V2 write protection: '+rel)
        if not writing:
            if 'test_raw' in rel or '/final_test/' in '/'+rel or 'test_predictions' in rel or rel.endswith('.xpt'):
                denied.append({'path': rel, 'operation': 'read'})
                raise PermissionError('Test/raw payload access prohibited: '+rel)
            reads.add(rel)
    sys.addaudithook(guard)
    return reads, denied

ACCESSED_PATHS, DENIED_ACCESSES = install_access_guard(ROOT, OUT)
for rel in ['configs', 'partitions', 'metrics/training/runs', 'checkpoints/training',
            'manifests', 'reports/runs', 'reports/invalid_runs']:
    (OUT/rel).mkdir(parents=True, exist_ok=True)

def require(condition, message):
    if not condition:
        raise ValueError(message)

def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def safe_json(value):
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value

def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(safe_json(value), indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)

def atomic_csv(path, frame):
    path = Path(path)
    temp = path.with_name(path.name+'.tmp')
    frame.to_csv(temp, index=False)
    os.replace(temp, path)

def atomic_torch(path, value):
    path = Path(path)
    temp = path.with_name(path.name+'.tmp')
    torch.save(value, temp)
    os.replace(temp, path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def verify_preserved():
    receipt = read_json(OUT/'manifests/v1_preservation_manifest.json')
    n_hash, n_stat = 0, 0
    for rel, info in receipt['files'].items():
        path = ROOT/rel
        require(path.is_file(), 'Protected V1 artifact missing: '+rel)
        if 'sha256' in info:
            require(file_sha(path) == info['sha256'], 'Protected V1 artifact changed: '+rel)
            n_hash += 1
        else:
            stat = path.stat()
            require(stat.st_size == info['size'] and stat.st_mtime_ns == info['mtime_ns'], 'Sealed payload metadata changed: '+rel)
            n_stat += 1
    return {'sha256_verified_files': n_hash, 'metadata_only_sealed_files': n_stat,
            'sealed_payload_bytes_opened': False}

require((OUT/'reports/REPOSITORY_AND_PROTOCOL_AUDIT.md').exists(), 'Repository audit required before V2.')

# %% data
def load_frozen_data():
    base = ROOT/'data/processed/preprocessing'
    manifest = read_json(ROOT/'results/reports/preprocessing/preprocessing_manifest.json')
    # Only preprocessing outputs are hashed here; EDA test payload hashes are not re-read.
    for rel, expected in manifest['output_sha256'].items():
        require(file_sha(ROOT/rel) == expected, 'Frozen preprocessing hash mismatch: '+rel)
    contract = read_json(base/'feature_contract.json')
    pipeline = read_json(base/'frozen_pipeline.json')
    require(contract['feature_order'] == FEATURES == pipeline['feature_order'], 'Feature order mismatch')
    require(contract['sex_mapping'] == pipeline['sex_mapping'] == {'1': 0, '2': 1}, 'Sex mapping changed')
    numeric = [name for name in FEATURES if name != 'RIAGENDR']
    require(pipeline['numeric_features'] == numeric and pipeline['training_sample_n'] == 1260, 'Scaler contract changed')
    require(pipeline['fit_scope'] == 'fixed training only', 'Scaler fit scope mismatch')
    require(not pipeline['imputation'] and not pipeline['resampling'] and not pipeline['clipping'], 'Unexpected preprocessing')
    splits = read_json(ROOT/'data/splits/splits.json')['splits']
    id_sets = [set(splits[s]['SEQN']) for s in ['training', 'monitoring', 'test']]
    require([len(s) for s in id_sets] == [1260, 140, 351], 'Split counts mismatch')
    require(all(not a.intersection(b) for a, b in itertools.combinations(id_sets, 2)), 'Participant overlap')
    tensors = {}
    for name, n, positive in [('training', 1260, 70), ('monitoring', 140, 8)]:
        with np.load(base/f'{name}.npz', allow_pickle=False) as payload:
            X, y, ids = [payload[key].copy() for key in ['X', 'y', 'SEQN']]
        require(X.shape == (n, 8) and X.dtype == np.float32, name+' X shape/dtype')
        require(y.shape == (n,) and y.dtype == np.int64 and np.isin(y, [0, 1]).all(), name+' labels invalid')
        require(np.isfinite(X).all() and int(y.sum()) == positive, name+' finite/count mismatch')
        require(ids.tolist() == splits[name]['SEQN'] and len(set(ids)) == n, name+' IDs mismatch')
        require(set(np.unique(X[:, 1])) <= {0., 1.}, 'Encoded sex not binary')
        # Apply frozen arithmetic only: no fitting, label reconstruction or feature engineering.
        raw = pd.read_csv(ROOT/f'data/processed/{name}_raw.csv', usecols=['SEQN', 'IDA']+FEATURES)
        require(raw.SEQN.tolist() == ids.tolist(), 'Raw/frozen ordering mismatch')
        restored = raw[FEATURES].to_numpy(np.float64)
        columns = [FEATURES.index(f) for f in numeric]
        restored[:, columns] = (raw[numeric].to_numpy(np.float64)-np.array(pipeline['mean']))/np.array(pipeline['scale'])
        restored[:, 1] = raw.RIAGENDR.map({1: 0, 2: 1}).to_numpy()
        np.testing.assert_array_equal(restored.astype(np.float32), X)
        np.testing.assert_array_equal(raw.IDA.to_numpy(np.int64), y)
        tensors[name] = {'X': torch.from_numpy(X), 'y': torch.from_numpy(y.astype(np.float32)), 'SEQN': ids}
    require((1260-int(tensors['training']['y'].sum()))/int(tensors['training']['y'].sum()) == CFG['pos_weight'], 'Global pos_weight')
    inputs = {rel: file_sha(ROOT/rel) for rel in [
        'data/processed/preprocessing/feature_contract.json', 'data/processed/preprocessing/frozen_pipeline.json',
        'data/processed/preprocessing/training.npz', 'data/processed/preprocessing/monitoring.npz',
        'data/splits/splits.json', 'data/splits/iid_clients.json', 'data/splits/noniid_clients.json',
        'results/reports/preprocessing/preprocessing_manifest.json']}
    tensors['input_hashes'] = inputs
    tensors['pipeline'] = pipeline
    (OUT/'reports/PREPROCESSING_COMPATIBILITY_AUDIT.md').write_text(
        '# Preprocessing Compatibility Audit\n\nPASS: delapan fitur, urutan, sex mapping, finite float32, '
        '1260/70 training dan 140/8 monitoring. Transformasi memakai mean/scale beku menghasilkan '
        'array identik dengan NPZ tersimpan. Tidak ada scaler fit ulang. Participant IDs ketiga split '
        'disjoint menurut metadata; test 351 hanya diperiksa dari metadata, tanpa membuka payload. '
        'Seluruh hash output preprocessing cocok dengan manifest V1. Semua arsitektur memakai tensor yang sama.\n', encoding='utf-8')
    return tensors

# %% partitions
def draw_dirichlet(training, alpha, seed=42, minimum_size=32, maximum_attempts=100):
    """Exact V1 mechanism and acceptance rule; no model/monitoring argument."""
    rng = np.random.default_rng(seed)
    ids, labels = training['SEQN'], training['y'].numpy().astype(np.int64)
    attempts = []
    for attempt in range(1, maximum_attempts+1):
        clients, draws = {str(i): [] for i in range(3)}, {}
        for label in sorted(np.unique(labels)):
            shuffled = rng.permutation(ids[labels == label])
            p = rng.dirichlet(np.repeat(alpha, 3))
            sizes = rng.multinomial(len(shuffled), p)
            draws[str(int(label))] = {'sampled_proportions': p.tolist(), 'allocated_counts': sizes.tolist()}
            for i, group in enumerate(np.split(shuffled, np.cumsum(sizes)[:-1])):
                clients[str(i)].extend(map(int, group))
        sizes = [len(group) for group in clients.values()]
        accepted = min(sizes) >= minimum_size
        attempts.append({'attempt': attempt, 'sizes': sizes, 'accepted': accepted, 'class_draws': draws})
        if accepted:
            return {k: sorted(v) for k, v in clients.items()}, attempts
    raise RuntimeError('Partition failed inherited minimum-size rule; no seed change permitted.')

def prepare_partitions(data):
    training = data['training']
    id_to_row = {int(identifier): row for row, identifier in enumerate(training['SEQN'])}
    partitions, manifest, report = {}, {}, []
    for scenario, original in [('iid', 'iid'), ('noniid_alpha_0p5', 'noniid')]:
        doc = read_json(ROOT/f'data/splits/{original}_clients.json')
        indices = {}
        for client in ['0', '1', '2']:
            with np.load(ROOT/f'data/processed/preprocessing/{original}/client_{client}.npz', allow_pickle=False) as payload:
                idx = payload['training_rows'].copy()
                require(payload['SEQN'].tolist() == doc['clients'][client], 'Frozen client IDs mismatch')
                for key in ['X', 'y']:
                    np.testing.assert_array_equal(payload[key], training[key].numpy()[idx])
                require(payload['SEQN'].tolist() == training['SEQN'][idx].tolist(), 'Frozen client order mismatch')
            indices[client] = idx
        partitions[scenario] = indices
        manifest[scenario] = {'alpha': SCENARIOS[scenario], 'seed': doc['metadata']['seed'],
             'origin': f'data/splits/{original}_clients.json', 'source_sha256': file_sha(ROOT/f'data/splits/{original}_clients.json'),
             'regenerated': False}
    frozen = OUT/'partitions/noniid_alpha_0p1_indices.npz'
    receipt = OUT/'partitions/noniid_alpha_0p1_draw.json'
    if frozen.exists() or receipt.exists():
        require(frozen.exists() and receipt.exists(), 'Incomplete frozen partition pair; inspect before proceeding')
        doc = read_json(receipt)
        require(doc['training_sha256'] == data['input_hashes']['data/processed/preprocessing/training.npz'], 'New partition training changed')
        require(file_sha(frozen) == doc['indices_sha256'], 'Alpha0.1 frozen indices changed')
        with np.load(frozen, allow_pickle=False) as payload:
            indices = {str(i): payload[f'client_{i}'].copy() for i in range(3)}
    else:
        clients, attempts = draw_dirichlet(training, 0.1, CFG['partition_seed'], CFG['minimum_client_size'], CFG['maximum_partition_attempts'])
        indices = {k: np.array([id_to_row[i] for i in group], dtype=np.int64) for k, group in clients.items()}
        temp = frozen.with_name(frozen.name+'.tmp')
        with temp.open('wb') as stream:
            np.savez_compressed(stream, **{f'client_{k}': v for k, v in indices.items()})
        os.replace(temp, frozen)
        doc = {'alpha': 0.1, 'seed': 42, 'minimum_client_size': 32, 'maximum_partition_attempts': 100,
               'acceptance_rule': CFG['partition_acceptance'], 'attempts': attempts, 'clients': clients,
               'training_sha256': data['input_hashes']['data/processed/preprocessing/training.npz'],
               'indices_sha256': file_sha(frozen), 'monitoring_used': False, 'test_used': False}
        atomic_json(receipt, doc)
    partitions['noniid_alpha_0p1'] = indices
    manifest['noniid_alpha_0p1'] = {'alpha': 0.1, 'seed': 42, 'origin': str(frozen.relative_to(ROOT)),
                                  'source_sha256': file_sha(frozen), 'draw_receipt': str(receipt.relative_to(ROOT)),
                                  'accepted_attempt': len(doc['attempts'])}
    for scenario, clients in partitions.items():
        flattened = np.concatenate(list(clients.values()))
        require(np.array_equal(np.sort(flattened), np.arange(1260)), 'Client coverage/overlap failure')
        require(all(len(v) > 0 for v in clients.values()), 'Empty client: STOP')
        for client, idx in clients.items():
            n, positive = len(idx), int(training['y'][idx].sum())
            report.append({'scenario': scenario, 'alpha': SCENARIOS[scenario], 'client': int(client)+1,
                           'n': n, 'IDA': positive, 'non_IDA': n-positive, 'IDA_proportion': positive/n,
                           'local_optimizer_steps': 2*math.ceil(n/32), 'last_batch_size': n % 32 or 32,
                           'zero_IDA': positive == 0, 'single_class': positive in [0, n]})
            clients[client] = {'X': training['X'][idx], 'y': training['y'][idx], 'training_rows': idx,
                               'SEQN': training['SEQN'][idx]}
        manifest[scenario]['membership_sha256'] = canonical_hash({k: c['SEQN'].tolist() for k, c in clients.items()})
    data['partitions'] = partitions
    frame = pd.DataFrame(report)
    atomic_csv(OUT/'partitions/client_distribution_report.csv', frame)
    atomic_json(OUT/'partitions/partition_manifest.json', manifest)
    (OUT/'partitions/partition_integrity_report.md').write_text(
        '# Partition Integrity Report\n\nPASS: setiap skenario mencakup tepat 1.260 training rows, '
        'tanpa overlap atau duplikasi; tidak ada empty client. IID dan α=0,5 dimuat dari artefak asli '
        'tanpa pembangkitan ulang. α=0,1 memakai aturan generator V1 yang telah ditetapkan dalam audit. '
        f'Accepted attempt: {len(doc["attempts"])}. Semua attempts tersimpan dalam draw receipt. '
        'Tidak ada seleksi berdasarkan monitoring/test. Partisi membekukan label skew sekaligus quantity skew. '
        'Client dengan nol IDA ditandai; tidak dihitung local AUC.\n', encoding='utf-8')
    return frame, manifest

# %% models
def derive_seed(*parts):
    payload = json.dumps(parts, separators=(',', ':'), ensure_ascii=True)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], 'big') % (2**63-1)

class LogisticRegression(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 1)
    def forward(self, x):
        return self.linear(x).squeeze(-1)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(self, x):
        return self.layers(x).squeeze(-1)

class MLPLayerNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(8, 32), nn.LayerNorm(32), nn.ReLU(),
                                    nn.Linear(32, 16), nn.LayerNorm(16), nn.ReLU(), nn.Linear(16, 1))
    def forward(self, x):
        return self.layers(x).squeeze(-1)

class ResidualMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(8, 32)
        self.block = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 32))
        self.hidden = nn.Linear(32, 16)
        self.output = nn.Linear(16, 1)
    def forward(self, x):
        h = torch.relu(self.input(x))
        h = torch.relu(h+self.block(h))
        return self.output(torch.relu(self.hidden(h))).squeeze(-1)

def make_model(name, seed=42):
    classes = {'LR': LogisticRegression, 'MLP': MLP, 'MLP_LN': MLPLayerNorm, 'ResMLP': ResidualMLP}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derive_seed('initial_model_v1', name, int(seed)))
        return classes[name]()

def clone_state(state):
    return {k: v.detach().clone() for k, v in state.items()}

def state_hash(state):
    h = hashlib.sha256()
    for key, value in state.items():
        tensor = value.detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(str(tensor.dtype).encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()

def export_model_specs():
    rows = []
    for name in MODELS:
        model = make_model(name)
        rows.append({'model': name, 'architecture_definition': str(model), 'input_features': ','.join(FEATURES),
            'input_dimensionality': 8, 'hidden_layers': '' if name == 'LR' else ('32,32,32,16' if name == 'ResMLP' else '32,16'),
            'activation': 'none' if name == 'LR' else 'ReLU', 'normalization': 'LayerNorm(32),LayerNorm(16)' if name == 'MLP_LN' else 'none',
            'residual_connection': name == 'ResMLP', 'output': 'raw logit shape(batch,)', 'dtype': 'float32',
            'loss': CFG['loss'], 'parameter_count': sum(p.numel() for p in model.parameters()),
            'trainable_parameter_count': sum(p.numel() for p in model.parameters() if p.requires_grad)})
    frame = pd.DataFrame(rows)
    atomic_csv(OUT/'reports/local_model_architectures.csv', frame)
    return frame

# %% algorithms
def minibatch_order(n, seed, scenario, client, round_number, epoch):
    generator = torch.Generator(device='cpu')
    generator.manual_seed(derive_seed('minibatch_v1', int(seed), scenario, str(client), int(round_number), int(epoch)))
    return torch.randperm(n, generator=generator)

def proximal_penalty(model, reference, mu):
    return (mu/2)*sum((p-reference[name].detach()).square().sum() for name, p in model.named_parameters())

def train_client(name, global_state, samples, seed, scenario, client, round_number, algorithm, config=CFG):
    model = make_model(name, seed)
    model.load_state_dict(global_state, strict=True)
    model.train()
    reference = clone_state(global_state)
    optimizer = torch.optim.SGD(model.parameters(), lr=config['learning_rate'], momentum=config['momentum'], weight_decay=config['weight_decay'])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([config['pos_weight']], dtype=torch.float32))
    X, y = samples['X'], samples['y']
    require(len(y) > 0, 'Empty client cannot train')
    tau, total_bce, total_objective, exposed = 0, 0., 0., 0
    for epoch in range(config['local_epochs']):
        order = minibatch_order(len(y), seed, scenario, client, round_number, epoch)
        for idx in order.split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            bce = criterion(model(X[idx]), y[idx])
            objective = bce + proximal_penalty(model, reference, config['fedprox_mu']) if algorithm == 'FedProx' else bce
            require(torch.isfinite(objective).item(), 'Nonfinite local objective')
            objective.backward()
            optimizer.step()
            tau += 1
            exposed += len(idx)
            total_bce += float(bce.detach())*len(idx)
            total_objective += float(objective.detach())*len(idx)
    require(tau == config['local_epochs']*math.ceil(len(y)/config['batch_size']), 'Actual steps mismatch')
    state = clone_state(model.state_dict())
    require(all(torch.isfinite(v).all().item() for v in state.values()), 'Nonfinite local state')
    return {'state': state, 'tau': tau, 'n': len(y), 'weighted_bce': total_bce/exposed, 'objective': total_objective/exposed}

def aggregation_weights(states, sizes):
    require(len(states) == len(sizes) and len(states) > 0 and all(n > 0 for n in sizes), 'Invalid aggregation sizes')
    keys = list(states[0])
    for state in states:
        require(list(state) == keys, 'State keys mismatch')
        for key in keys:
            require(state[key].shape == states[0][key].shape and state[key].dtype == states[0][key].dtype, 'State shape/dtype mismatch')
            require(torch.isfinite(state[key]).all().item(), 'Nonfinite state')
    return np.array(sizes, np.float64)/sum(sizes)

def fedavg(states, sizes):
    weights = aggregation_weights(states, sizes)
    return {key: sum(float(p)*state[key].to(torch.float64) for p, state in zip(weights, states)).to(states[0][key].dtype)
            for key in states[0]}

def fednova(global_state, states, sizes, steps):
    weights = aggregation_weights(states, sizes)
    require(len(steps) == len(states) and all(isinstance(t, int) and t > 0 for t in steps), 'Positive actual steps required')
    require(list(global_state) == list(states[0]), 'Global/local keys mismatch')
    effective = sum(float(p)*tau for p, tau in zip(weights, steps))
    updated = {}
    for key, value in global_state.items():
        require(value.shape == states[0][key].shape and value.dtype == states[0][key].dtype, 'Global/local state mismatch')
        initial = value.to(torch.float64)
        normalized = sum(float(p)*(initial-state[key].to(torch.float64))/tau for p, state, tau in zip(weights, states, steps))
        updated[key] = (initial-effective*normalized).to(value.dtype)
    return updated, effective

def export_algorithm_specs():
    rows = []
    for algorithm in ALGORITHMS:
        rows.append({'algorithm': algorithm,
          'server_aggregation': CFG['fednova'] if algorithm == 'FedNova' else 'w_next=sum((n_k/1260)*w_k), float64 accumulation -> float32',
          'local_objective': CFG['loss']+(' + (mu/2)*sum_parameter_and_bias((w-w_global_detached)^2)' if algorithm == 'FedProx' else ''),
          'special_parameter': 'mu=0.01' if algorithm == 'FedProx' else 'none', 'weighting_policy': 'original participant count n_k/1260',
          'local_step_normalization': 'actual tau_k=2*ceil(n_k/32); partial batch kept; no extra server LR' if algorithm == 'FedNova' else 'none',
          'implementation_reference': '03_Federated_Training_V2.ipynb section 6; identical functions in results_v2/code/training_v2.py'})
    frame = pd.DataFrame(rows)
    atomic_csv(OUT/'reports/federated_algorithm_specifications.csv', frame)
    return frame

# %% metrics
METRIC_COLUMNS = ['monitoring_log_loss', 'monitoring_precision', 'monitoring_recall', 'monitoring_f1',
                  'monitoring_specificity', 'monitoring_roc_auc', 'monitoring_average_precision', 'monitoring_mcc', 'monitoring_brier']

def monitoring_metrics(model, samples):
    model.eval()
    with torch.inference_mode():
        logits = model(samples['X'])
        loss = nn.functional.binary_cross_entropy_with_logits(logits, samples['y']).item()
        scores = torch.sigmoid(logits).numpy().astype(np.float64)
    require(np.isfinite(scores).all() and np.isfinite(loss), 'Nonfinite monitoring output')
    target = samples['y'].numpy().astype(np.int64)
    predicted = (scores >= CFG['threshold']).astype(np.int64)
    tn, fp, fn, tp = map(int, confusion_matrix(target, predicted, labels=[0, 1]).ravel())
    reasons = []
    def ratio(num, den, name):
        if den == 0:
            reasons.append(name+': zero denominator')
            return float('nan')
        return num/den
    two_classes = len(np.unique(target)) == 2
    if not two_classes:
        reasons.append('ROC-AUC/AP: single target class')
    mcc_den = math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    result = {'monitoring_log_loss': loss, 'monitoring_precision': ratio(tp, tp+fp, 'precision'),
              'monitoring_recall': ratio(tp, tp+fn, 'recall'), 'monitoring_f1': ratio(2*tp, 2*tp+fp+fn, 'f1'),
              'monitoring_specificity': ratio(tn, tn+fp, 'specificity'),
              'monitoring_roc_auc': roc_auc_score(target, scores) if two_classes else float('nan'),
              'monitoring_average_precision': average_precision_score(target, scores) if two_classes else float('nan'),
              'monitoring_mcc': ratio(tp*tn-fp*fn, mcc_den, 'mcc'), 'monitoring_brier': brier_score_loss(target, scores),
              'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'undefined_metric_reason': '; '.join(reasons)}
    return result, scores

# %% tests
def unit_tests(data):
    results = []
    def check(name, fn):
        try:
            evidence = fn()
            results.append({'test': name, 'status': 'PASS', 'evidence': str(evidence or '')})
        except Exception as exc:
            results.append({'test': name, 'status': 'FAIL', 'evidence': repr(exc)})
    def model_checks(name):
        model = make_model(name, 123)
        initial = state_hash(model.state_dict())
        require(initial == state_hash(make_model(name, 123).state_dict()), 'Initialization reproducibility')
        require(initial != state_hash(make_model(name, 456).state_dict()), 'Seeds not distinct')
        batch_sizes = {1, 32}
        for clients in data['partitions'].values():
            batch_sizes.update(len(c['y']) % 32 or 32 for c in clients.values())
        for batch in sorted(batch_sizes):
            X = data['training']['X'][:batch]
            y = data['training']['y'][:batch]
            model.zero_grad(set_to_none=True)
            output = model(X)
            require(output.shape == (batch,) and output.dtype == torch.float32 and torch.isfinite(output).all(), 'Output shape/dtype/finite')
            loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([17.]))(output, y)
            require(torch.isfinite(loss).item(), 'Finite loss')
            loss.backward()
            require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()), 'Every parameter finite gradient')
            before = clone_state(model.state_dict())
            torch.optim.SGD(model.parameters(), lr=0.01).step()
            require(state_hash(before) != state_hash(model.state_dict()), 'Optimizer did not update')
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        restored = make_model(name)
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        torch.testing.assert_close(model(data['monitoring']['X']), restored(data['monitoring']['X']), rtol=0, atol=0)
        if name == 'MLP_LN':
            require([tuple(m.normalized_shape) for m in model.modules() if isinstance(m, nn.LayerNorm)] == [(32,), (16,)], 'LayerNorm dimensions')
        if name == 'ResMLP':
            h = torch.relu(model.input(data['training']['X'][:1]))
            require(h.shape == model.block(h).shape == (1, 32), 'Residual dimensions')
        states, sizes, steps = [], [], []
        ref = clone_state(make_model(name).state_dict())
        ref_hash = state_hash(ref)
        for client, samples in data['partitions']['noniid_alpha_0p1'].items():
            trained = train_client(name, ref, samples, 42, 'noniid_alpha_0p1', client, 1, 'FedNova')
            states.append(trained['state']); sizes.append(trained['n']); steps.append(trained['tau'])
            require(trained['tau'] == 2*math.ceil(len(samples['y'])/32), 'Actual local steps')
        require(state_hash(ref) == ref_hash, 'Local update mutated global')
        for aggregate in [fedavg(states, sizes), fednova(ref, states, sizes, steps)[0]]:
            restored.load_state_dict(aggregate, strict=True)
            require(all(torch.isfinite(v).all() for v in aggregate.values()), 'Finite aggregation')
        reference = {k: p.detach().clone().requires_grad_(True) for k, p in model.named_parameters()}
        with torch.no_grad():
            for p in model.parameters(): p.add_(0.125)
        penalty = proximal_penalty(model, reference, 0.01)
        expected = 0.01/2*sum(p.numel() for p in model.parameters())*0.125**2
        require(math.isclose(float(penalty.detach()), expected, rel_tol=1e-5), 'Prox includes all weights/biases')
        model.zero_grad(set_to_none=True); penalty.backward()
        require(all(p.grad is None for p in reference.values()), 'Prox reference received gradients')
        require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()), 'Prox parameter gradients')
        samples = data['partitions']['iid']['0']
        zero_cfg = dict(CFG, fedprox_mu=0.)
        a = train_client(name, ref, samples, 42, 'iid', '0', 1, 'FedAvg', zero_cfg)
        b = train_client(name, ref, samples, 42, 'iid', '0', 1, 'FedProx', zero_cfg)
        require(state_hash(a['state']) == state_hash(b['state']), 'FedProx mu0 differs from FedAvg')
        return f'batches={sorted(batch_sizes)}; backward/reload/seed/aggregation/prox/local_steps PASS'
    for name in MODELS:
        check('architecture_'+name, lambda name=name: model_checks(name))
    def algorithm_checks():
        g = {'x': torch.tensor([10.])}
        states = [{'x': torch.tensor([8.])}, {'x': torch.tensor([7.])}]
        require(fedavg(states, [1, 3])['x'].item() == 7.25, 'FedAvg hand calculation')
        nova, effective = fednova(g, states, [1, 3], [1, 3])
        require(nova['x'].item() == 6.875 and effective == 2.5, 'FedNova unequal-step arithmetic/sign/LR')
        torch.testing.assert_close(fednova(g, states, [1, 3], [4, 4])[0]['x'], fedavg(states, [1, 3])['x'])
        rejected = False
        try: fednova(g, states, [1, 3], [0, 3])
        except ValueError: rejected = True
        require(rejected, 'Zero steps not rejected')
        bad = False
        try: fedavg([{'x': torch.ones(2)}, {'x': torch.ones(3)}], [1, 1])
        except ValueError: bad = True
        require(bad, 'Shape mismatch not rejected')
        return 'FedAvg=7.25, FedNova=6.875, equal-tau equivalence, invalid-state rejection'
    check('federated_arithmetic', algorithm_checks)
    def loss_metrics_checks():
        z = torch.tensor([0., 0.], requires_grad=True)
        loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([17.]))(z, torch.tensor([0., 1.]))
        require(math.isclose(loss.item(), 9*math.log(2), rel_tol=1e-6), 'Weighted loss normalization')
        loss.backward(); torch.testing.assert_close(z.grad, torch.tensor([0.25, -4.25]))
        model = make_model('LR')
        with torch.no_grad():
            for p in model.parameters(): p.zero_()
        before = state_hash(model.state_dict())
        metrics, scores = monitoring_metrics(model, data['monitoring'])
        require(math.isclose(metrics['monitoring_log_loss'], math.log(2), rel_tol=1e-6), 'Monitoring weighted by mistake')
        require(state_hash(model.state_dict()) == before and all(p.grad is None for p in model.parameters()), 'Monitoring updates model')
        require(np.all(scores == 0.5) and metrics['tp'] == 8 and metrics['fp'] == 132, 'Threshold boundary/counts')
        require(math.isnan(metrics['monitoring_mcc']) and 'mcc' in metrics['undefined_metric_reason'], 'Undefined metric substitution')
        return 'Weighted loss=9log2; monitoring=log2; inference no gradients; undefined metric explicit'
    check('weighted_loss_and_monitoring', loss_metrics_checks)
    def rng_checks():
        order = minibatch_order(155, 42, 'iid', '0', 1, 0)
        require(torch.equal(order, minibatch_order(155, 42, 'iid', '0', 1, 0)), 'Shuffle reproducibility')
        require(sorted(order.tolist()) == list(range(155)), 'Shuffle coverage')
        require(not torch.equal(order, minibatch_order(155, 42, 'iid', '0', 1, 1)), 'Epoch randomness absent')
        state = clone_state(make_model('LR', 123).state_dict())
        samples = data['partitions']['iid']['0']
        a = train_client('LR', state, samples, 123, 'iid', '0', 1, 'FedAvg')
        train_client('MLP', make_model('MLP').state_dict(), samples, 456, 'iid', '0', 1, 'FedNova')
        b = train_client('LR', state, samples, 123, 'iid', '0', 1, 'FedNova')
        require(state_hash(a['state']) == state_hash(b['state']), 'Run-order/algorithm changed local SGD')
        return 'Independent init/shuffle RNG; identical local FedAvg/FedNova updates despite intervening run'
    check('paired_rng_and_run_order', rng_checks)
    frame = pd.DataFrame(results)
    atomic_csv(OUT/'reports/unit_test_results_v2.csv', frame)
    atomic_json(OUT/'reports/unit_test_report_v2.json', {'status': 'PASS' if (frame.status == 'PASS').all() else 'BLOCKED', 'tests': results})
    display(frame)
    require((frame.status == 'PASS').all(), 'Critical unit test failed; full training prohibited')
    return frame

# %% freeze
def notebook_source_hash():
    nb = read_json(ROOT/'notebooks/03_Federated_Training_V2.ipynb')
    return canonical_hash([{'cell_type': c['cell_type'], 'source': ''.join(c['source'])} for c in nb['cells']])

def freeze_experiment(data, partition_manifest, model_specs):
    config_path = OUT/'configs/training_protocol_v2.json'
    if config_path.exists():
        require(read_json(config_path) == CFG, 'Frozen V2 configuration changed: use new version, never overwrite runs')
    else:
        atomic_json(config_path, CFG)
    software = {p: importlib.metadata.version(p) for p in ['torch', 'numpy', 'pandas', 'scikit-learn', 'nbformat', 'nbclient', 'psutil']}
    environment = {'python': sys.version, 'software': software, 'platform': platform.platform(),
         'cpu': os.environ.get('PROCESSOR_IDENTIFIER', platform.processor()), 'logical_cores': psutil.cpu_count(),
         'physical_cores': psutil.cpu_count(logical=False), 'ram_bytes': psutil.virtual_memory().total,
         'torch_threads': torch.get_num_threads(), 'torch_interop_threads': torch.get_num_interop_threads(),
         'device': 'cpu', 'deterministic_algorithms': torch.are_deterministic_algorithms_enabled()}
    identity_fields = {'config': CFG, 'inputs': data['input_hashes'], 'partitions': partition_manifest,
                       'notebook_source_sha256': notebook_source_hash(), 'software': software,
                       'implementation_sha256': file_sha(OUT/'code/training_v2.py')}
    identity = canonical_hash(identity_fields)
    path = OUT/'manifests/experiment_lock_v2.json'
    if path.exists():
        require(read_json(path)['experiment_identity'] == identity, 'Experiment source/input/environment changed; cannot mix outputs')
    else:
        atomic_json(path, {'experiment_identity': identity, 'created_utc': datetime.now(timezone.utc).isoformat(), **identity_fields})
    atomic_json(OUT/'reports/environment_v2.json', environment)
    config_report = {'dataset': 'NHANES 2017-2018; frozen cohort A', 'cohort_size': 1751,
        'classes': {'IDA': 98, 'non_IDA': 1653}, 'feature_count': 8, 'feature_order': FEATURES,
        'split_sizes': {'training': 1260, 'monitoring': 140, 'fixed_test_metadata_only': 351},
        'split_positives': {'training': 70, 'monitoring': 8, 'fixed_test_metadata_only': 20},
        'parameter_counts': dict(zip(model_specs.model, model_specs.parameter_count)),
        'total_runs': 108, 'environment': environment, **CFG}
    atomic_json(OUT/'reports/experimental_configuration_v2.json', config_report)
    return identity, environment

# %% training
def specifications():
    return list(itertools.product(MODELS, ALGORITHMS, SCENARIOS, SEEDS))

def run_identifier(spec):
    name, algorithm, scenario, seed = spec
    return f'{name}_{algorithm}_{scenario}_seed{seed}'

def run_paths(spec):
    rid = run_identifier(spec)
    return {'log': OUT/f'metrics/training/runs/{rid}.csv',
            'checkpoint': OUT/f'checkpoints/training/{rid}.pt', 'receipt': OUT/f'reports/runs/{rid}.json'}

def validate_history(frame, spec):
    name, algorithm, scenario, seed = spec
    rid = run_identifier(spec)
    require(len(frame) == 100 and frame['round'].tolist() == list(range(1, 101)), rid+': incomplete rounds')
    require(pd.api.types.is_integer_dtype(frame['round']) and not frame.duplicated(['run_id', 'round']).any(), rid+': duplicate/invalid rounds')
    for key, value in [('run_id', rid), ('model', name), ('algorithm', algorithm), ('scenario', scenario), ('seed', seed)]:
        require(frame[key].eq(value).all(), rid+': metadata mismatch '+key)
    require(np.isfinite(frame['monitoring_log_loss']).all(), rid+': nonfinite monitoring loss')
    require((frame[['tp', 'fp', 'fn', 'tn']].sum(axis=1) == 140).all(), rid+': confusion total')
    require((frame.tp+frame.fn == 8).all() and (frame.tn+frame.fp == 132).all(), rid+': confusion support')
    for col in METRIC_COLUMNS:
        valid = frame[col].notna()
        require(np.isfinite(frame.loc[valid, col]).all(), rid+': infinite metric '+col)
        if col != 'monitoring_log_loss':
            low = -1 if col == 'monitoring_mcc' else 0
            require(frame.loc[valid, col].between(low-1e-12, 1+1e-12).all(), rid+': metric range '+col)
        if (~valid).any():
            require(frame.loc[~valid, 'undefined_metric_reason'].fillna('').str.len().gt(0).all(), 'Missing undefined reason')
    require(frame.initial_state_sha256.nunique() == 1, rid+': initialization hash changed')

def validate_completed_run(spec, identity, data):
    paths = run_paths(spec)
    require(all(p.exists() for p in paths.values()), 'Missing final run artifact')
    receipt = read_json(paths['receipt'])
    require(receipt['status'] == 'COMPLETE' and receipt['experiment_identity'] == identity, 'Run receipt identity/status')
    require(file_sha(paths['log']) == receipt['log_sha256'], 'Run log hash mismatch')
    require(file_sha(paths['checkpoint']) == receipt['checkpoint_sha256'], 'Checkpoint file hash mismatch')
    frame = pd.read_csv(paths['log'])
    validate_history(frame, spec)
    cp = torch.load(paths['checkpoint'], map_location='cpu', weights_only=True)
    name, algorithm, scenario, seed = spec
    for key, value in [('run_id', run_identifier(spec)), ('algorithm', algorithm), ('model', name),
                       ('architecture_identifier', name), ('scenario', scenario), ('seed', seed),
                       ('final_round', 100), ('experiment_identity', identity)]:
        require(cp[key] == value, 'Checkpoint metadata mismatch: '+key)
    require(cp['configuration'] == CFG and cp['input_sha256'] == data['input_hashes'], 'Checkpoint provenance mismatch')
    require(cp['checkpoint_hash'] == cp['state_sha256'] == state_hash(cp['state_dict']) == receipt['state_sha256'], 'State hash mismatch')
    require(cp['state_sha256'] == frame.iloc[-1].global_model_state_hash, 'Log/final state mismatch')
    model = make_model(name, seed)
    require(cp['parameter_count'] == sum(p.numel() for p in model.parameters()), 'Parameter count mismatch')
    model.load_state_dict(cp['state_dict'], strict=True)
    require(all(torch.isfinite(v).all() for v in model.state_dict().values()), 'Nonfinite checkpoint state')
    metrics, scores = monitoring_metrics(model, data['monitoring'])
    np.testing.assert_allclose(scores, cp['monitoring_scores'].numpy(), rtol=0, atol=0)
    final = frame.iloc[-1]
    for col in METRIC_COLUMNS+['tp', 'fp', 'fn', 'tn']:
        expected = cp['final_monitoring_metrics'][col]
        expected = float('nan') if expected is None else expected
        np.testing.assert_allclose(metrics[col], expected, atol=1e-12, rtol=1e-12, equal_nan=True)
        np.testing.assert_allclose(metrics[col], final[col], atol=1e-12, rtol=1e-12, equal_nan=True)
    return frame, receipt

def train_single_run(spec, identity, data):
    name, algorithm, scenario, seed = spec
    rid, paths = run_identifier(spec), run_paths(spec)
    model = make_model(name, seed)
    initial_hash = state_hash(model.state_dict())
    started, cpu = time.perf_counter(), time.process_time()
    rows = []
    part_log = paths['log'].with_name(paths['log'].name+'.partial')
    with part_log.open('w', newline='', encoding='utf-8') as stream:
        writer = None
        for round_number in range(1, 101):
            round_start = time.perf_counter()
            global_state = clone_state(model.state_dict())
            local_start = time.perf_counter()
            local = [train_client(name, global_state, samples, seed, scenario, client, round_number, algorithm)
                     for client, samples in data['partitions'][scenario].items()]
            local_seconds = time.perf_counter()-local_start
            states, sizes, steps = [[c[key] for c in local] for key in ['state', 'n', 'tau']]
            aggregation_start = time.perf_counter()
            if algorithm == 'FedNova':
                updated, effective = fednova(global_state, states, sizes, steps)
            else:
                updated = fedavg(states, sizes)
                effective = sum(n/1260*t for n, t in zip(sizes, steps))
            model.load_state_dict(updated, strict=True)
            aggregation_seconds = time.perf_counter()-aggregation_start
            evaluation_start = time.perf_counter()
            metrics, scores = monitoring_metrics(model, data['monitoring'])
            row = {'run_id': rid, 'scenario': scenario, 'alpha': SCENARIOS[scenario], 'algorithm': algorithm,
                'model': name, 'seed': seed, 'round': round_number, **metrics, 'total_local_steps': sum(steps),
                'tau_effective': effective, 'initial_state_sha256': initial_hash,
                'global_model_state_hash': state_hash(updated), 'training_weighted_bce': sum(n/1260*c['weighted_bce'] for n, c in zip(sizes, local)),
                'training_objective': sum(n/1260*c['objective'] for n, c in zip(sizes, local)),
                'local_training_seconds': local_seconds, 'aggregation_seconds': aggregation_seconds,
                'monitoring_evaluation_seconds': time.perf_counter()-evaluation_start}
            for i, (n, tau) in enumerate(zip(sizes, steps), 1):
                row[f'client_{i}_steps'] = tau; row[f'client_{i}_size'] = n
            row['round_runtime_seconds'] = time.perf_counter()-round_start
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader()
            writer.writerow(row); stream.flush()
            rows.append(row)
    # Complete checkpoint and log are committed before receipt; receipt is the transaction marker.
    frame = pd.DataFrame(rows)
    validate_history(frame, spec)
    state = clone_state(model.state_dict())
    final_hash = state_hash(state)
    checkpoint = {'schema_version': 2, 'run_id': rid, 'algorithm': algorithm, 'model': name, 'scenario': scenario,
        'alpha': SCENARIOS[scenario], 'seed': seed, 'final_round': 100, 'state_dict': state,
        'architecture_identifier': name, 'feature_order': FEATURES,
        'feature_contract_reference': 'data/processed/preprocessing/feature_contract.json',
        'frozen_preprocessing_reference': 'data/processed/preprocessing/frozen_pipeline.json',
        'training_configuration_reference': 'results_v2/configs/training_protocol_v2.json',
        'parameter_count': sum(p.numel() for p in model.parameters()),
        'configuration': CFG, 'input_sha256': data['input_hashes'], 'experiment_identity': identity,
        'initial_state_sha256': initial_hash, 'state_sha256': final_hash, 'checkpoint_hash': final_hash,
        'checkpoint_hash_scope': 'canonical state dictionary hash; serialized file SHA-256 in external receipt/manifest avoids self-reference',
        'final_monitoring_metrics': safe_json(metrics), 'monitoring_scores': torch.from_numpy(scores.copy()),
        'training_provenance': {'all_weights_retrained_v2': True, 'v1_checkpoint_loaded': False, 'test_accessed': False,
                                'device': 'cpu', 'full_participation': True, 'optimizer_reset_each_client_round': True}}
    atomic_torch(paths['checkpoint'], checkpoint)
    os.replace(part_log, paths['log'])
    receipt = {'status': 'COMPLETE', 'run_id': rid, 'model': name, 'algorithm': algorithm, 'scenario': scenario,
        'seed': seed, 'experiment_identity': identity, 'final_round': 100, 'rounds': 100,
        'initial_state_sha256': initial_hash, 'state_sha256': final_hash,
        'checkpoint_sha256': file_sha(paths['checkpoint']), 'log_sha256': file_sha(paths['log']),
        'run_runtime_seconds': time.perf_counter()-started, 'run_cpu_seconds': time.process_time()-cpu,
        'rss_bytes_at_end': psutil.Process().memory_info().rss,
        'configuration_reference': 'results_v2/configs/training_protocol_v2.json', 'completed_utc': datetime.now(timezone.utc).isoformat()}
    atomic_json(paths['receipt'], receipt)
    return validate_completed_run(spec, identity, data)

def execute_all_runs(identity, data):
    records, failures = [], []
    start = time.perf_counter()
    for index, spec in enumerate(specifications(), 1):
        rid, paths = run_identifier(spec), run_paths(spec)
        action = 'TRAIN'
        try:
            if any(p.exists() for p in paths.values()):
                try:
                    frame, receipt = validate_completed_run(spec, identity, data)
                    action = 'RESUME_VERIFIED'
                except Exception as exc:
                    # Preserve invalid evidence within V2, then restart only this run from round zero.
                    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
                    invalid_dir = OUT/f'reports/invalid_runs/{rid}_{stamp}'
                    invalid_dir.mkdir()
                    for path in paths.values():
                        if path.exists(): os.replace(path, invalid_dir/path.name)
                    atomic_json(invalid_dir/'reason.json', {'reason': str(exc)})
                    frame, receipt = train_single_run(spec, identity, data)
                    action = 'RETRAIN_INVALID'
            else:
                frame, receipt = train_single_run(spec, identity, data)
            records.append(receipt)
            atomic_json(OUT/'manifests/run_manifest_v2.json', {'status': 'RUNNING', 'planned_runs': 108,
                'completed_runs': len(records), 'failed_runs': len(failures), 'runs': records, 'failures': failures,
                'experiment_identity': identity})
            last = frame.iloc[-1]
            print(f'[{index:03d}/108] {action} {rid} | {receipt["run_runtime_seconds"]:.1f}s | F1={last.monitoring_f1:.3f} loss={last.monitoring_log_loss:.4f}', flush=True)
        except Exception as exc:
            failure = {'run_id': rid, 'error': repr(exc), 'traceback': traceback.format_exc()}
            failures.append(failure)
            atomic_json(OUT/f'reports/runs/{rid}_failure.json', failure)
            atomic_json(OUT/'manifests/run_manifest_v2.json', {'status': 'PARTIAL', 'planned_runs': 108,
                'completed_runs': len(records), 'failed_runs': len(failures), 'runs': records, 'failures': failures,
                'experiment_identity': identity})
            print(f'[{index:03d}/108] FAILED {rid}: {exc}', flush=True)
    return records, failures, time.perf_counter()-start

# %% exports
def export_and_validate(identity, data, records, failures):
    frames, verified = [], []
    for spec in specifications():
        if run_identifier(spec) not in {r['run_id'] for r in records}:
            continue
        frame, receipt = validate_completed_run(spec, identity, data)
        frames.append(frame); verified.append(receipt)
    require(bool(frames), 'No completed runs; no synthetic result exports created')
    all_rounds = pd.concat(frames, ignore_index=True)
    require(not all_rounds.duplicated(['run_id', 'round']).any(), 'Duplicate combined history')
    require(all_rounds.groupby(['model', 'seed']).initial_state_sha256.nunique().eq(1).all(), 'Unpaired initialization across algorithms/scenarios')
    per_seed = all_rounds[all_rounds['round'] == 100].copy()
    groups = ['scenario', 'alpha', 'algorithm', 'model']
    convergence = all_rounds.groupby(groups+['round'], dropna=False).agg(
        mean_monitoring_log_loss=('monitoring_log_loss', 'mean'),
        sd_monitoring_log_loss=('monitoring_log_loss', lambda s: s.std(ddof=1)), n_seeds=('seed', 'nunique')).reset_index()
    summary_rows = []
    for key, group in per_seed.groupby(groups, dropna=False):
        row = dict(zip(groups, key)); row['n_seeds'] = group.seed.nunique()
        for col in METRIC_COLUMNS:
            row[col+'_mean'] = group[col].mean(); row[col+'_sd'] = group[col].std(ddof=1)
            row[col+'_n_defined'] = group[col].notna().sum()
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    complete = len(verified) == 108 and not failures
    if complete:
        require(len(all_rounds) == 10800 and len(per_seed) == 108 and len(summary) == 36 and len(convergence) == 3600, 'Export counts mismatch')
        require(convergence.n_seeds.eq(3).all() and summary.n_seeds.eq(3).all(), 'Seed completeness')
        require(per_seed.groupby(groups, dropna=False).seed.apply(lambda s: set(s) == set(SEEDS)).all(), 'Seed identities mismatch')
    runtime = pd.DataFrame(verified)
    for filename, frame in [('all_rounds_v2.csv', all_rounds), ('round100_per_seed_v2.csv', per_seed),
                            ('round100_summary_v2.csv', summary), ('convergence_aggregated_v2.csv', convergence),
                            ('training_runtime_v2.csv', runtime)]:
        atomic_csv(OUT/'metrics/training'/filename, frame)
    checkpoints = []
    for receipt in verified:
        rid = receipt['run_id']
        checkpoints.append({k: receipt[k] for k in ['run_id', 'model', 'algorithm', 'scenario', 'seed', 'final_round',
                                                   'checkpoint_sha256', 'state_sha256', 'log_sha256', 'experiment_identity']})
        checkpoints[-1]['path'] = f'results_v2/checkpoints/training/{rid}.pt'
        checkpoints[-1]['monitoring_reload_prediction_check'] = 'PASS exact float64 score equality'
    atomic_json(OUT/'manifests/checkpoint_manifest_v2.json', {'status': 'PASS' if complete else 'PARTIAL', 'checkpoints': checkpoints,
                'hash_note': 'File SHA-256 external; canonical state hash inside checkpoint; no circular self-hash.'})
    atomic_json(OUT/'manifests/run_manifest_v2.json', {'status': 'COMPLETE' if complete else 'PARTIAL', 'planned_runs': 108,
                'completed_runs': len(verified), 'failed_runs': len(failures), 'monitoring_records': len(all_rounds),
                'experiment_identity': identity, 'runs': verified, 'failures': failures})
    return all_rounds, per_seed, summary, convergence, runtime, complete

# %% final_reports
def independent_reproducibility_check(data, identity):
    # Re-run a real two-round trajectory for each architecture, without changing primary results.
    rows = []
    for name in MODELS:
        spec = (name, 'FedNova', 'noniid_alpha_0p1', 42)
        original = pd.read_csv(run_paths(spec)['log'])
        model = make_model(name, 42)
        for round_number in [1, 2]:
            ref = clone_state(model.state_dict())
            local = [train_client(name, ref, samples, 42, spec[2], client, round_number, spec[1])
                     for client, samples in data['partitions'][spec[2]].items()]
            update, _ = fednova(ref, [c['state'] for c in local], [c['n'] for c in local], [c['tau'] for c in local])
            model.load_state_dict(update)
            require(state_hash(update) == original.iloc[round_number-1].global_model_state_hash, 'Independent trajectory mismatch')
        rows.append({'model': name, 'scenario': spec[2], 'algorithm': spec[1], 'seed': 42, 'replayed_rounds': 2, 'status': 'PASS'})
    atomic_json(OUT/'reports/independent_reproducibility_check.json', rows)
    return rows

def write_final_reports(identity, data, partition_table, summary, all_rounds, runtime, complete, failures, environment, execution_seconds):
    preservation = verify_preserved()
    atomic_json(OUT/'reports/v1_preservation_verification.json', preservation)
    undefined = all_rounds[METRIC_COLUMNS].isna().sum().to_dict()
    qa = [{'check': 'QA1 Completeness', 'status': 'PASS' if complete else 'BLOCKED',
           'evidence': f'{len(runtime)}/108 runs, {len(all_rounds)}/10800 records, {len(runtime)}/108 verified checkpoints'},
          {'check': 'QA2 Methodological consistency', 'status': 'PASS', 'evidence': 'Frozen common features/scaler/splits; common protocol; partition hashes; V1 preservation verified'},
          {'check': 'QA3 Federated correctness', 'status': 'PASS', 'evidence': 'Unit tests: weighted FedAvg, detached full-parameter FedProx, actual-step FedNova and toy equal/unequal-step arithmetic'},
          {'check': 'QA4 Monitoring validity', 'status': 'PASS', 'evidence': 'Global 140/8 each round; unweighted BCE; no-grad; threshold0.50; confusion support validated'},
          {'check': 'QA5 Checkpoint integrity', 'status': 'PASS' if complete else 'BLOCKED', 'evidence': 'Every completed checkpoint reloaded, metadata/file/state hashes and exact stored monitoring scores verified'},
          {'check': 'QA6 Publication data readiness', 'status': 'PASS' if complete else 'BLOCKED', 'evidence': 'Method tables I-III, round100 data IV-VI and 3600-point convergence export; no final publication figure created'},
          {'check': 'Scientific interpretation', 'status': 'WARNING', 'evidence': 'Historical test exposure; 8 monitoring positives; one fixed realization per distribution; model capacity differs; CPU simulation only'}]
    atomic_csv(OUT/'reports/quality_control_v2.csv', pd.DataFrame(qa))
    atomic_json(OUT/'reports/access_audit_v2.json', {'test_payload_accessed': False,
        'guard': 'CPython open audit hook denies test_raw/final_test/test_predictions/raw XPT reads and V1 writes',
        'observed_project_reads': sorted(ACCESSED_PATHS), 'denied_accesses': DENIED_ACCESSES,
        'test_metadata_only': 'data/splits/splits.json participant IDs; historical counts from user protocol',
        'scope': 'Current notebook kernel; no retrospective claim about V1 test exposure'})
    require(not DENIED_ACCESSES, 'An unexpected forbidden operation was attempted')
    integrity = '# Training Integrity Report\n\n'+pd.DataFrame(qa).to_markdown(index=False)+'\n\n'
    integrity += f'Undefined metrics per column: `{json.dumps(undefined)}`. Nilai tidak terdefinisi tetap NaN disertai alasan. '
    integrity += 'Ringkasan mencatat n_defined, agar mean/SD tidak disalahartikan ketika dukungan kurang dari tiga seed. '
    integrity += 'Tidak ada penggantian metric IDA dengan weighted/macro metric. SD memakai ddof=1; bukan confidence interval populasi.\n'
    (OUT/'reports/TRAINING_INTEGRITY_REPORT.md').write_text(integrity, encoding='utf-8')
    repro = '# Reproducibility Report\n\nCPU satu thread, deterministic algorithms, dan seed derivation eksplisit. '
    repro += 'Initialization dipasangkan berdasarkan model/seed, tanpa algorithm/scenario; minibatch order berdasarkan '
    repro += 'seed/scenario/client/round/epoch tanpa algorithm/model. Partition randomness terpisah pada seed 42. '
    repro += 'Urutan run tidak memengaruhi stream RNG lokal. Run lengkap hanya dilewati setelah receipt/log/checkpoint '
    repro += 'dan prediksi monitoring tervalidasi. Run invalid diarsipkan dalam V2 dan diulang dari initial state. '
    repro += 'Konfigurasi, input, notebook source, kode, dan versi software terikat experiment lock. '
    repro += 'Replay independen dua round untuk setiap arsitektur disimpan pada independent_reproducibility_check.json. '
    repro += 'Determinisme bitwise lintas versi PyTorch, BLAS, OS, dan hardware tidak dijamin. '
    repro += f'Verifikasi V1: {preservation}. Payload test tidak di-hash ulang.\n'
    (OUT/'reports/REPRODUCIBILITY_REPORT.md').write_text(repro, encoding='utf-8')
    grouped_runtime = runtime.groupby(['model', 'algorithm', 'scenario']).run_runtime_seconds.agg(['mean', 'std', 'sum']).reset_index()
    atomic_csv(OUT/'metrics/training/runtime_summary_v2.csv', grouped_runtime)
    display(pd.DataFrame(qa))
    total = float(runtime.run_runtime_seconds.sum())
    text = '# Final V2 Training Report\n\n'
    text += f'Status eksekusi: {"COMPLETE" if complete else "PARTIAL"}. Status teknis: {"PASS" if complete else "BLOCKED"}. Status interpretasi ilmiah: WARNING.\n\n'
    text += f'Planned=108; completed={len(runtime)}; failed={len(failures)}; per-round records={len(all_rounds)}; final checkpoints={len(runtime)}. '
    text += 'Seluruh bobot dilatih ulang dari initialization V2; tidak ada checkpoint V1 yang digunakan.\n\n'
    text += '## Dataset dan partisi\n\nNHANES 2017–2018, cohort A 1751/98 IDA; training1260/70, monitoring140/8, test351/20 hanya metadata. '
    text += 'Fitur, encoding, scaler, label, dan split asli dipertahankan; transformasi frozen cocok tepat dengan NPZ.\n\n'
    text += partition_table.to_markdown(index=False)+'\n\n'
    text += '## Arsitektur dan algoritma\n\n'+pd.read_csv(OUT/'reports/local_model_architectures.csv')[['model', 'parameter_count', 'normalization', 'residual_connection']].to_markdown(index=False)+'\n\n'
    text += 'Unit tests PASS untuk empat model, output batch1/32/partial, backward, SGD, serialization, finite gradients, seed pairing, dan ketiga algoritma. '
    text += 'FedNova actual-step normalization diuji terhadap hitungan manual dan hubungan equal-step dengan FedAvg.\n\n'
    text += '## Monitoring round100\n\nSeluruh 36 konfigurasi ditampilkan di bawah, tanpa pemilihan pemenang. Mean dan sample SD tiga seed dihitung setelah inferensi masing-masing run. '
    text += 'Kolom numerik lengkap, termasuk AP, precision, recall, MCC, ROC-AUC, dan n_defined, tersedia pada round100_summary_v2.csv.\n\n'
    for scenario in SCENARIOS:
        columns = ['model', 'algorithm', 'monitoring_f1_mean', 'monitoring_f1_sd', 'monitoring_recall_mean', 'monitoring_roc_auc_mean', 'monitoring_mcc_mean', 'monitoring_log_loss_mean']
        text += '### '+scenario+'\n\n'+summary.loc[summary.scenario.eq(scenario), columns].to_markdown(index=False)+'\n\n'
    text += f'Undefined metric counts: {undefined}.\n\n'
    text += f'## Runtime\n\nTotal waktu 108 run yang tercatat={total:.3f} detik; rerata per run={total/len(runtime):.3f} detik. '
    text += f'Waktu orchestration sesi ini termasuk validasi/resume={execution_seconds:.3f} detik. Hardware={environment["cpu"]}; CPU satu thread, clients sequential. '
    text += 'Waktu ini adalah computational runtime simulasi, bukan latency komunikasi jaringan. Runtime per konfigurasi ada di runtime_summary_v2.csv.\n\n'
    text += '## Reproducibility dan QA\n\n'+pd.DataFrame(qa).to_markdown(index=False)+'\n\n'
    text += 'Seed42/123/456; partition seed42; checkpoint file/state hashes, configuration, dan prediksi monitoring diverifikasi. '
    text += 'Notebook source hash mengecualikan execution outputs untuk rerun yang idempoten. Manifest SHA-256 eksternal menghindari circular self-hash.\n\n'
    text += '## Observasi dan batas interpretasi\n\n'
    if complete:
        ranges = summary.groupby('scenario').monitoring_f1_mean.agg(['min', 'max'])
        for scenario, row in ranges.iterrows():
            text += f'Pada {scenario}, rerata IDA F1 round100 antar konfigurasi berada pada {row["min"]:.4f}–{row["max"]:.4f}. '
        text += 'Rentang ini deskriptif monitoring, bukan estimasi generalisasi. '
    text += 'Delapan kasus monitoring membuat recall diskret pada kelipatan1/8. Partisi hanya satu realisasi per alpha sehingga variasi seed tidak mengukur ketidakpastian partisi. '
    text += 'ResMLP mempunyai kapasitas lebih besar; efek residual tidak terisolasi. Alpha0.1 tidak harus menurunkan semua metrik. '
    text += 'FL merupakan simulasi, tanpa jaminan privasi formal atau implementasi klinis. Fixed test pernah dibuka di V1 sebelum rancangan V2; '
    text += 'hasil V2 tidak diklaim sebagai konfirmasi independen. Tidak ada inferensi test, threshold optimization, LLM, atau figure publikasi dalam tahap ini.\n\n'
    text += '## Next stage\n\n'
    text += ('READY untuk audit dan input 04_Evaluation_V2.ipynb serta P01_Conference_Visualizations.ipynb. ' if complete else 'BLOCKED untuk analisis lengkap; periksa failed/incomplete runs sebelum melanjutkan. ')
    text += 'Notebook lanjutan belum dibuat/dijalankan. Kontrak input dan inventaris path aktual ada di DATA_HANDOFF_V2.md serta output_inventory_v2.json.\n'
    (OUT/'reports/FINAL_V2_TRAINING_REPORT.md').write_text(text, encoding='utf-8')
    handoff = '''# V2 Data Handoff

Status: '''+('READY FOR AUDIT' if complete else 'PARTIAL')+'''

| Consumer | Artifact | Expected complete rows |
|---|---|---:|
| 04 Evaluation V2 | metrics/training/round100_per_seed_v2.csv | 108 |
| 04 Evaluation V2 | manifests/checkpoint_manifest_v2.json + checkpoints/training/*.pt | 108 checkpoints |
| P01 convergence | metrics/training/all_rounds_v2.csv | 10800 |
| P01 convergence | metrics/training/convergence_aggregated_v2.csv | 3600 |
| Tables IV–VI | metrics/training/round100_summary_v2.csv | 36 |
| Table I | reports/federated_algorithm_specifications.csv | 3 |
| Table II | reports/local_model_architectures.csv | 4 |
| Table III | reports/experimental_configuration_v2.json | actual configuration |

Paths above are relative to results_v2. Scenario names: iid, noniid_alpha_0p5, noniid_alpha_0p1. IID alpha is missing/NaN; groupby must use dropna=False or scenario, never silently drop IID. Models: LR, MLP, MLP_LN, ResMLP. Seeds42/123/456. Positive class1=operational laboratory-defined IDA. Threshold0.50, decision >=. All monitoring_* metrics use the global 140 participants. monitoring_log_loss is unweighted BCE on logits; training_weighted_bce and training_objective are distinct. Standard deviations use ddof=1. n_defined flags undefined metrics; never replace NaN with invented values.

Load checkpoints on CPU with torch.load(weights_only=True), instantiate the architecture explicitly defined in Notebook03 V2, strict-load state_dict, verify file SHA-256 against checkpoint_manifest, and confirm feature_order against frozen contract. Checkpoint checkpoint_hash is the canonical state hash, while serialized file SHA-256 is external. Final monitoring scores are serialized as float64 tensor for exact replay checks.

No model selection or test inference has occurred in Notebook03 V2. An explicit V2 evaluation policy must be established in the next stage with supervisor/auditor review. Historical fixed-test exposure is documented; do not characterize V2 as a completely prospective test-independent design. Do not merge V1 and V2 histories. Stop at training and audit before Notebook04 V2.
'''
    (OUT/'reports/DATA_HANDOFF_V2.md').write_text(handoff, encoding='utf-8')
    return pd.DataFrame(qa)

def refresh_output_manifest():
    # Exclude mutable execution receipt and manifest itself; notebook tracked via source hash in lock.
    excluded = {'sha256_manifest_v2.txt', 'output_inventory_v2.json', 'delivery_manifest_v2.json', 'notebook_execution_v2.json', 'execution_stdout_v2.txt'}
    files = [p for p in sorted(OUT.rglob('*')) if p.is_file() and p.name not in excluded
             and '__pycache__' not in p.parts and not p.name.endswith(('.tmp', '.partial'))]
    inventory = [{'path': p.relative_to(ROOT).as_posix(), 'size_bytes': p.stat().st_size, 'sha256': file_sha(p)} for p in files]
    atomic_json(OUT/'manifests/output_inventory_v2.json', inventory)
    manifest = '\n'.join(f'{i["sha256"]}  {i["path"]}' for i in inventory)+'\n'
    (OUT/'manifests/sha256_manifest_v2.txt').write_text(manifest, encoding='utf-8')
    return len(inventory)
