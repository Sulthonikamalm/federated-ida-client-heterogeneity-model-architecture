"""Independent post-training QA, resume validation and deliverable manifest.

Does not train models or access test payloads. Numerical reference calculations
use NumPy/scikit-learn independently from the training metric implementation.
"""
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import nbformat
import numpy as np
import pandas as pd
import torch
from sklearn import metrics

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results_v2'
os.chdir(ROOT)
spec = importlib.util.spec_from_file_location('anemia_v2_verification', OUT/'code/training_v2.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def main():
    history = pd.read_csv(OUT/'metrics/training/all_rounds_v2.csv')
    final = pd.read_csv(OUT/'metrics/training/round100_per_seed_v2.csv')
    summary = pd.read_csv(OUT/'metrics/training/round100_summary_v2.csv')
    curves = pd.read_csv(OUT/'metrics/training/convergence_aggregated_v2.csv')
    runs = module.read_json(OUT/'manifests/run_manifest_v2.json')
    lock = module.read_json(OUT/'manifests/experiment_lock_v2.json')
    assert runs['status'] == 'COMPLETE' and runs['completed_runs'] == 108 and runs['failed_runs'] == 0
    assert len(list((OUT/'checkpoints/training').glob('*.pt'))) == 108
    expected_ids = {module.run_identifier(s) for s in module.specifications()}
    assert set(history.run_id) == set(final.run_id) == expected_ids
    assert history.shape[0] == 10800 and final.shape[0] == 108 and summary.shape[0] == 36 and curves.shape[0] == 3600
    assert not history.duplicated(['run_id', 'round']).any()
    assert history.groupby('run_id')['round'].apply(lambda s: list(s) == list(range(1, 101))).all()
    assert history[['tp', 'fp', 'fn', 'tn']].ge(0).all().all()
    assert ((history.tp+history.fn) == 8).all() and ((history.tn+history.fp) == 132).all()
    assert history.groupby(['scenario', 'model', 'algorithm']).seed.apply(lambda s: set(s) == {42, 123, 456}).all()
    assert history.groupby(['model', 'seed']).initial_state_sha256.nunique().eq(1).all()
    # All thresholded metrics can be independently reconstructed from per-round confusion counts.
    tp, fp, fn, tn = [history[k].to_numpy(np.float64) for k in ['tp', 'fp', 'fn', 'tn']]
    with np.errstate(invalid='ignore', divide='ignore'):
        references = {'monitoring_precision': tp/(tp+fp), 'monitoring_recall': tp/(tp+fn),
            'monitoring_f1': 2*tp/(2*tp+fp+fn), 'monitoring_specificity': tn/(tn+fp),
            'monitoring_mcc': (tp*tn-fp*fn)/np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))}
    for col, ref in references.items():
        np.testing.assert_allclose(history[col], ref, rtol=1e-12, atol=1e-12, equal_nan=True)
    data = module.load_frozen_data()
    target = data['monitoring']['y'].numpy().astype(np.int64)
    by_id = final.set_index('run_id')
    checkpoint_results = []
    for run_spec in module.specifications():
        frame, receipt = module.validate_completed_run(run_spec, lock['experiment_identity'], data)
        cp = torch.load(module.run_paths(run_spec)['checkpoint'], map_location='cpu', weights_only=True)
        model = module.make_model(run_spec[0], run_spec[3])
        model.load_state_dict(cp['state_dict'], strict=True)
        with torch.inference_mode():
            logits = model(data['monitoring']['X']).numpy().astype(np.float64)
        scores = cp['monitoring_scores'].numpy()
        prediction = (scores >= 0.5).astype(np.int64)
        row = by_id.loc[module.run_identifier(run_spec)]
        loss_ref = float(np.mean(np.logaddexp(0, logits)-target*logits))
        np.testing.assert_allclose(row.monitoring_log_loss, loss_ref, rtol=3e-6, atol=1e-7)
        for col, ref in [('monitoring_roc_auc', metrics.roc_auc_score(target, scores)),
                         ('monitoring_average_precision', metrics.average_precision_score(target, scores)),
                         ('monitoring_brier', np.mean((scores-target)**2))]:
            np.testing.assert_allclose(row[col], ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(metrics.confusion_matrix(target, prediction, labels=[0, 1]).ravel(),
                                      [row.tn, row.fp, row.fn, row.tp])
        checkpoint_results.append({'run_id': receipt['run_id'], 'status': 'PASS',
                                   'log_loss_reference': 'NumPy float64 logaddexp(logit)-y*logit',
                                   'score_metrics_reference': 'sklearn ROC-AUC/AP + NumPy Brier'})
    # Independently reconstruct mean and sample SD with explicit denominator n-1.
    for _, row in curves.iterrows():
        subset = history[(history.scenario == row.scenario) & (history.algorithm == row.algorithm) &
                         (history.model == row.model) & (history['round'] == row['round'])]
        assert len(subset) == row.n_seeds == 3 and set(subset.seed) == {42, 123, 456}
        values = subset.monitoring_log_loss.to_numpy()
        mean = sum(values)/3
        sample_sd = math.sqrt(sum((v-mean)**2 for v in values)/2)
        np.testing.assert_allclose([row.mean_monitoring_log_loss, row.sd_monitoring_log_loss], [mean, sample_sd], atol=1e-12, rtol=1e-12)
    for _, row in summary.iterrows():
        subset = final[(final.scenario == row.scenario) & (final.algorithm == row.algorithm) & (final.model == row.model)]
        assert len(subset) == row.n_seeds == 3
        for col in module.METRIC_COLUMNS:
            values = subset[col].dropna().to_numpy()
            mean = np.mean(values) if len(values) else float('nan')
            sd = math.sqrt(sum((v-mean)**2 for v in values)/(len(values)-1)) if len(values) > 1 else float('nan')
            np.testing.assert_allclose([row[col+'_mean'], row[col+'_sd']], [mean, sd], atol=1e-12, rtol=1e-12, equal_nan=True)
            assert row[col+'_n_defined'] == len(values)
    # Demonstrate resume verification accepts intact files and refuses a tampered log.
    original_paths = module.run_paths
    resume_fixture = module.specifications()[0]
    module.validate_completed_run(resume_fixture, lock['experiment_identity'], data)
    with tempfile.TemporaryDirectory(prefix='resume_validation_', dir=OUT/'reports') as directory:
        directory = Path(directory)
        paths = original_paths(resume_fixture)
        fixture_log = directory/'tampered.csv'
        fixture_log.write_bytes(paths['log'].read_bytes()+b'\n')
        fixture_paths = dict(paths, log=fixture_log)
        module.run_paths = lambda _spec: fixture_paths
        try:
            rejected = False
            try: module.validate_completed_run(resume_fixture, lock['experiment_identity'], data)
            except ValueError as exc:
                assert 'log hash mismatch' in str(exc)
                rejected = True
            assert rejected, 'Corrupt result accepted by resume verification'
        finally:
            module.run_paths = original_paths
    # Confirm exact inheritance of the legacy Dirichlet sampler on training-only IDs.
    # Source-only reconstruction avoids imports or writes in the V1 package.
    import ast
    source_tree = ast.parse((ROOT/'src/anemia/data.py').read_text(encoding='utf-8'))
    selected = [n for n in source_tree.body if isinstance(n, ast.FunctionDef) and n.name in ['validate_partition', 'dirichlet_partition']]
    namespace = {'np': np}
    exec(compile(ast.Module(body=selected, type_ignores=[]), '<legacy-dirichlet-read-only>', 'exec'), namespace)
    train = pd.DataFrame({'SEQN': data['training']['SEQN'], 'IDA': data['training']['y'].numpy().astype(np.int64)})
    legacy_clients, legacy_draw = namespace['dirichlet_partition'](train, {'seed': 42, 'clients': 3, 'dirichlet_alpha': 0.1,
                                                    'minimum_client_size': 32, 'maximum_partition_attempts': 100})
    frozen = module.read_json(OUT/'partitions/noniid_alpha_0p1_draw.json')
    assert legacy_clients == frozen['clients'] and legacy_draw['attempts'] == frozen['attempts']
    # Notebook code is self-contained, executed, without errors, and uses only CPU.
    nb = nbformat.read(ROOT/'notebooks/03_Federated_Training_V2.ipynb', as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == 'code']
    assert all(c.execution_count is not None for c in code_cells)
    assert not [o for c in code_cells for o in c.outputs if o.output_type == 'error']
    assert not any('src.anemia' in c.source or 'from anemia' in c.source for c in code_cells)
    assert module.notebook_source_hash() == lock['notebook_source_sha256']
    assert module.file_sha(OUT/'code/training_v2.py') == lock['implementation_sha256']
    sections = [c.source for c in nb.cells if c.cell_type == 'markdown']
    assert all(any(f'## {i}. ' in s for s in sections) for i in range(1, 19))
    # New numerical QA is additive; protected V1 sources remain intact.
    preservation = module.verify_preserved()
    report = {'status': 'PASS', 'completed_runs': 108, 'monitoring_rows': 10800, 'checkpoints': 108,
        'independent_threshold_metric_rows': 10800, 'independent_checkpoint_metric_checks': 108,
        'convergence_mean_sample_sd_checks': 3600, 'round100_summary_checks': 36,
        'resume_intact_checkpoint': 'PASS', 'resume_corrupt_log_rejected': 'PASS',
        'partition_matches_original_generator_alpha_only_change': 'PASS',
        'notebook_code_cells_executed': len(code_cells), 'notebook_source_hash': module.notebook_source_hash(),
        'notebook_file_sha256': module.file_sha(ROOT/'notebooks/03_Federated_Training_V2.ipynb'),
        'v1_preservation': preservation, 'test_payload_accessed': False,
        'undefined_metrics': history[module.METRIC_COLUMNS].isna().sum().to_dict(),
        'scientific_status': 'WARNING historical fixed-test exposure and small monitoring positive count'}
    numerical_path = OUT/'reports/iid_numerical_sensitivity_v2.json'
    if numerical_path.exists():
        report['iid_mlp_ln_numerical_sensitivity'] = module.read_json(numerical_path)
    module.atomic_json(OUT/'reports/independent_delivery_qa_v2.json', report)
    module.atomic_csv(OUT/'reports/independent_checkpoint_metric_checks_v2.csv', pd.DataFrame(checkpoint_results))
    (OUT/'reports/INDEPENDENT_DELIVERY_QA_V2.md').write_text(
        '# Independent Delivery QA V2\n\nPASS: 108 run, 10800 baris, 108 checkpoint; '
        'seluruh thresholded metrics direkonstruksi dari confusion counts. Final log-loss dibandingkan '
        'dengan NumPy float64 logaddexp, AUC/AP dengan scikit-learn, dan Brier dengan NumPy. '
        '3600 rerata/SD kurva serta 36 ringkasan round100 dihitung ulang secara independen dengan denominator n−1. '
        'Resume menerima hasil utuh dan menolak salinan log yang telah dimodifikasi; artefak utama tidak diubah. '
        'Generator α0,1 menghasilkan clients/attempts identik ketika fungsi asli V1 dijalankan ulang pada training saja. '
        f'{len(code_cells)} code cells tereksekusi tanpa error. V1 terverifikasi tetap terlindungi. '
        'Test payload tidak dibuka. WARNING ilmiah tetap berlaku.\n', encoding='utf-8')
    module.refresh_output_manifest()
    # Delivery manifest contains the complete executed notebook and final execution receipt.
    additional = [ROOT/'notebooks/03_Federated_Training_V2.ipynb', OUT/'reports/notebook_execution_v2.json',
                  OUT/'manifests/sha256_manifest_v2.txt', OUT/'manifests/output_inventory_v2.json',
                  OUT/'reports/independent_delivery_qa_v2.json']
    module.atomic_json(OUT/'manifests/delivery_manifest_v2.json', {
        'status': 'PASS', 'files': [{'path': p.relative_to(ROOT).as_posix(), 'sha256': module.file_sha(p)} for p in additional],
        'note': 'Delivery receipt excludes itself to avoid circular hashing; V2 source identity remains experiment lock.'})
    # SHA manifest excludes delivery receipt to avoid a dependency cycle.
    print(json.dumps(module.safe_json(report), indent=2, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
