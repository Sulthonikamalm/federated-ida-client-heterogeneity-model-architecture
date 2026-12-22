"""Small raw-logit models; initialization independent of experiment execution order."""
import hashlib
import json

import torch
from torch import nn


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
        self.layers = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 16),
                                    nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def make_model(architecture, seed=42):
    # Fork/restore CPU RNG: model allocation does not influence later initialization.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derive_seed('initial_model_v1', architecture, int(seed)))
        if architecture == 'LR':
            return LogisticRegression()
        if architecture == 'MLP':
            return MLP()
        raise ValueError(f'Unknown architecture: {architecture}')


def clone_state(state):
    return {key: value.detach().clone() for key, value in state.items()}


def state_hash(state):
    h = hashlib.sha256()
    for key, value in state.items():
        tensor = value.detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(str(tensor.dtype).encode())
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def model_spec(architecture):
    m = make_model(architecture)
    return {'architecture': architecture, 'layers': str(m), 'input_features': 8,
            'output': 'raw logit shape(batch,)', 'parameters': sum(p.numel() for p in m.parameters()),
            'initialization': 'PyTorch Linear reset_parameters defaults, deterministic derived CPU seed',
            'dtype': 'float32', 'dropout': False, 'batch_norm': False}
