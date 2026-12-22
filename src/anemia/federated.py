"""Auditable FedAvg/FedProx/FedNova and shared sequential local SGD."""
import math
import time

import numpy as np
import torch
from torch import nn

from .models import clone_state, derive_seed, make_model


def minibatch_order(n, seed, partition, client, round_number, epoch):
    generator = torch.Generator(device='cpu')
    generator.manual_seed(derive_seed('minibatch_v1', int(seed), partition, str(client),
                                      int(round_number), int(epoch)))
    return torch.randperm(n, generator=generator)


def proximal_penalty(model, reference, mu):
    return (mu/2) * sum((p-reference[name].detach()).square().sum()
                        for name, p in model.named_parameters())


def train_client(architecture, global_state, data, seed, partition, client, round_number,
                 config, pos_weight, algorithm):
    """Each call creates a model/optimizer, receives cloned global parameters only.

    Last incomplete batch is kept. The global positive factor is never locally
    renormalized; BCE reduction is arithmetic mean over batch examples.
    """
    started = time.perf_counter()
    device = torch.device(config['device'])
    if device != torch.device('cpu'):
        raise ValueError('This frozen experiment protocol explicitly selects CPU.')
    model = make_model(architecture, seed).to(device)
    model.load_state_dict(global_state)
    model.train()
    reference = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.SGD(model.parameters(), lr=config['learning_rate'],
                                momentum=config['momentum'], weight_decay=config['weight_decay'])
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device),
                                    reduction='mean')
    X, y = data['X'], data['y']
    if X.device != device or y.device != device or X.dtype != torch.float32 or y.dtype != torch.float32:
        raise ValueError('Training inputs/targets must be float32 on the frozen CPU device.')
    tau, total_bce, total_objective, exposed = 0, 0., 0., 0
    for epoch in range(config['local_epochs']):
        order = minibatch_order(len(y), seed, partition, client, round_number, epoch)
        for idx in order.split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            bce = criterion(model(X[idx]), y[idx])
            objective = bce
            if algorithm == 'FedProx':
                objective = bce + proximal_penalty(model, reference, config['fedprox_mu'])
            elif algorithm not in ['FedAvg', 'FedNova']:
                raise ValueError(algorithm)
            if not torch.isfinite(objective):
                raise FloatingPointError('Nonfinite local objective.')
            objective.backward()
            optimizer.step()
            tau += 1
            exposed += len(idx)
            total_bce += float(bce.detach())*len(idx)
            total_objective += float(objective.detach())*len(idx)
    if tau != config['local_epochs']*math.ceil(len(y)/config['batch_size']):
        raise ValueError('Actual local optimization step count differs from complete epochs.')
    state = clone_state(model.state_dict())
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise FloatingPointError('Nonfinite local model.')
    return {'state': state, 'tau': tau, 'n': len(y), 'bce': total_bce/exposed,
            'objective': total_objective/exposed, 'time_seconds': time.perf_counter()-started}


def _weights(states, sizes):
    if len(states) != len(sizes) or not states or any(n <= 0 for n in sizes):
        raise ValueError('Nonempty states and positive original participant counts required.')
    p = np.asarray(sizes, np.float64)/sum(sizes)
    if not np.isclose(p.sum(), 1., atol=1e-12):
        raise ValueError('Aggregation weights must sum to one.')
    keys = list(states[0])
    for state in states:
        if list(state) != keys:
            raise ValueError('Model state keys differ.')
        for key in keys:
            if state[key].shape != states[0][key].shape or not torch.isfinite(state[key]).all():
                raise ValueError('Invalid model state shape/values.')
    return p


def fedavg(states, sizes):
    """Participant-count weighted parameter averaging (float64 accumulation)."""
    weights = _weights(states, sizes)
    return {key: sum(float(p)*state[key].to(torch.float64) for p, state in zip(weights, states))
                 .to(states[0][key].dtype) for key in states[0]}


def fednova(global_state, states, sizes, steps):
    """Vanilla SGD: norm_i=tau_i; tau_eff=sum(p_i*tau_i).

    delta_i=(global-local)/tau_i already contains local learning rate.
    No extra LR multiplication at server. Proximal/momentum variants excluded.
    """
    weights = _weights(states, sizes)
    if len(steps) != len(states) or any(not isinstance(t, int) or t <= 0 for t in steps):
        raise ValueError('Positive integer actual optimizer steps required; zero prohibited.')
    effective = sum(float(p)*t for p, t in zip(weights, steps))
    updated = {}
    for key, value in global_state.items():
        initial = value.to(torch.float64)
        normalized = sum(float(p)*(initial-state[key].to(torch.float64))/tau
                         for p, state, tau in zip(weights, states, steps))
        updated[key] = (initial-effective*normalized).to(value.dtype)
    return updated, effective
