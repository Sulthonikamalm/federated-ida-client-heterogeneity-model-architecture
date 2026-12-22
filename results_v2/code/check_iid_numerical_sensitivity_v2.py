"""Diagnostic replay only: same-input equality vs accumulated float32 drift.

No primary weights/logs/results are replaced and no hyperparameter is tuned.
"""
import importlib.util
import json
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
import torch

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results_v2'
os.chdir(ROOT)
spec = importlib.util.spec_from_file_location('iid_diagnostic_v2', OUT/'code/training_v2.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def gap(a, b):
    return max(float((a[k].to(torch.float64)-b[k].to(torch.float64)).abs().max()) for k in a)

def main():
    data = m.load_frozen_data()
    _, _ = m.prepare_partitions(data)
    name, seed = 'MLP_LN', 456
    models = {a: m.make_model(name, seed) for a in ['FedAvg', 'FedNova']}
    original = {a: pd.read_csv(m.run_paths((name, a, 'iid', seed))['log']) for a in models}
    rows = []
    for round_number in range(1, 101):
        outputs, same_input_gaps = {}, []
        for algorithm, model in models.items():
            ref = m.clone_state(model.state_dict())
            local = [m.train_client(name, ref, samples, seed, 'iid', client, round_number, algorithm)
                     for client, samples in data['partitions']['iid'].items()]
            states = [c['state'] for c in local]
            sizes = [c['n'] for c in local]
            steps = [c['tau'] for c in local]
            assert steps == [28, 28, 28]
            average = m.fedavg(states, sizes)
            normalized, effective = m.fednova(ref, states, sizes, steps)
            for k in average:
                torch.testing.assert_close(average[k], normalized[k], atol=1e-7, rtol=1e-6)
            same_input_gaps.append(gap(average, normalized))
            state = average if algorithm == 'FedAvg' else normalized
            model.load_state_dict(state)
            assert m.state_hash(state) == original[algorithm].iloc[round_number-1].global_model_state_hash
            met, scores = m.monitoring_metrics(model, data['monitoring'])
            outputs[algorithm] = (state, met, scores)
        a, n = outputs['FedAvg'], outputs['FedNova']
        rows.append({'round': round_number, 'same_input_aggregation_max_abs_gap': max(same_input_gaps),
                     'independent_trajectory_parameter_max_abs_gap': gap(a[0], n[0]),
                     'monitoring_score_max_abs_gap': float(np.abs(a[2]-n[2]).max()),
                     'threshold_decision_disagreements': int(((a[2]>=0.5) != (n[2]>=0.5)).sum()),
                     'fedavg_f1': a[1]['monitoring_f1'], 'fednova_f1': n[1]['monitoring_f1'],
                     'fedavg_log_loss': a[1]['monitoring_log_loss'], 'fednova_log_loss': n[1]['monitoring_log_loss'],
                     'both_original_per_round_state_hashes_reproduced': True})
    frame = pd.DataFrame(rows)
    m.atomic_csv(OUT/'reports/iid_numerical_sensitivity_v2.csv', frame)
    evidence = {'status': 'WARNING_NUMERICAL_SENSITIVITY', 'correctness_test': 'PASS',
        'selection_reason': 'MLP_LN seed456 selected for diagnostic replay because its observed IID FedAvg/FedNova F1 difference was largest; no tuning or primary result replacement',
        'same_input_aggregation_allclose_each_round': True,
        'max_same_input_aggregation_abs_gap': float(frame.same_input_aggregation_max_abs_gap.max()),
        'original_state_hashes_reproduced': 200,
        'first_round_trajectory_max_abs_gap': float(frame.iloc[0].independent_trajectory_parameter_max_abs_gap),
        'final_round_trajectory_max_abs_gap': float(frame.iloc[-1].independent_trajectory_parameter_max_abs_gap),
        'final_threshold_disagreements': int(frame.iloc[-1].threshold_decision_disagreements),
        'final_fedavg_f1': float(frame.iloc[-1].fedavg_f1), 'final_fednova_f1': float(frame.iloc[-1].fednova_f1),
        'interpretation': 'Equal-step algebra holds on identical inputs within floating-point tolerance. Distinct arithmetic paths round to float32 differently and tiny state gaps can be amplified by subsequent nonlinear local optimization. Do not claim bitwise or end-to-end metric equivalence for IID MLP_LN.',
        'primary_results_modified': False, 'hyperparameters_changed': False, 'test_accessed': False}
    m.atomic_json(OUT/'reports/iid_numerical_sensitivity_v2.json', evidence)
    text = '# IID Numerical Sensitivity Audit\n\n'
    text += 'Status: WARNING sensitivitas numerik; sanity test agregasi: PASS.\n\n'
    text += 'FedAvg dan FedNova secara aljabar sama ketika semua actual local steps identik. Namun dua ekspresi yang ekuivalen '
    text += 'dihitung melalui urutan operasi floating point berbeda, kemudian dikembalikan ke float32. Pada MLP_LN, '
    text += 'perbedaan kecil tersebut dapat diperbesar oleh optimisasi nonlinear pada round berikutnya. '
    text += 'Diagnostic replay memakai IID MLP_LN seed456 karena perbedaan F1 yang teramati paling besar, '
    text += 'tanpa perubahan protokol atau pemilihan model baru.\n\n'
    text += f'Pada setiap round, kedua agregator diberi local states yang sama dan lulus torch.testing.assert_close '
    text += f'(atol1e-7, rtol1e-6); gap maksimum satu agregasi={evidence["max_same_input_aggregation_abs_gap"]:.10g}. '
    text += f'200 hash state dari dua lintasan100 round cocok tepat dengan log utama. Gap parameter antar '
    text += f'lintasan round1={evidence["first_round_trajectory_max_abs_gap"]:.10g}, round100={evidence["final_round_trajectory_max_abs_gap"]:.10g}. '
    text += f'Round100 memiliki {evidence["final_threshold_disagreements"]} keputusan threshold berbeda; '
    text += f'F1 FedAvg={evidence["final_fedavg_f1"]:.6f}, FedNova={evidence["final_fednova_f1"]:.6f}.\n\n'
    text += 'Perbedaan ini tidak boleh ditafsirkan sebagai manfaat struktural step normalization pada IID equal-step. '
    text += 'Implementasi V1 dipertahankan, termasuk float64 accumulation dan konversi ke float32, tanpa special-case '
    text += 'untuk memaksa kurva identik. Primary results dan seluruh hyperparameter tetap tidak diubah. '
    text += 'Pernyataan ekuivalensi algoritma pada notebook adalah ekuivalensi matematis pada input identik, '
    text += 'bukan jaminan kesamaan lintasan100 round atau F1.\n'
    (OUT/'reports/IID_NUMERICAL_SENSITIVITY_AUDIT.md').write_text(text, encoding='utf-8')
    for filename in ['FINAL_V2_TRAINING_REPORT.md', 'TRAINING_INTEGRITY_REPORT.md', 'REPRODUCIBILITY_REPORT.md']:
        path = OUT/'reports'/filename
        content = path.read_text(encoding='utf-8')
        heading = '\n## Post-execution IID numerical sensitivity audit\n'
        if heading not in content:
            content += heading+'\nWARNING: replay independen MLP_LN IID seed456 menunjukkan perbedaan float32 pada lintasan FedAvg/FedNova meskipun actual steps sama. '
            content += 'Agregasi pada input identik tetap allclose, dan200 hash state dua lintasan100 round direproduksi tepat. '
            content += 'Jangan mengatribusikan perbedaan IID ini pada manfaat step normalization. Lihat IID_NUMERICAL_SENSITIVITY_AUDIT.md dan CSV/JSON diagnosis. '
            content += 'Tidak ada perubahan primary results atau protokol.\n'
            path.write_text(content, encoding='utf-8')
    qa_path = OUT/'reports/quality_control_v2.csv'
    qa = pd.read_csv(qa_path)
    if not qa['check'].eq('IID MLP_LN numerical sensitivity').any():
        qa = pd.concat([qa, pd.DataFrame([{'check': 'IID MLP_LN numerical sensitivity', 'status': 'WARNING',
            'evidence': 'Identical-input aggregate allclose PASS; 200 exact state-hash replays; nonlinear amplification of float32 rounding documented separately'}])], ignore_index=True)
        m.atomic_csv(qa_path, qa)
    print(json.dumps(evidence, indent=2), flush=True)

if __name__ == '__main__':
    main()
