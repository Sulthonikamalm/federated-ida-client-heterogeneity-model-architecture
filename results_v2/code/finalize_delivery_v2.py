"""Finalize reviewable delivery receipts after all supplemental read-only QA."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results_v2'
os.chdir(ROOT)
spec = importlib.util.spec_from_file_location('v2_delivery_finalizer', OUT/'code/training_v2.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def main():
    qa = m.read_json(OUT/'reports/independent_delivery_qa_v2.json')
    execution = m.read_json(OUT/'reports/notebook_execution_v2.json')
    assert qa['status'] == execution['status'] == 'PASS'
    assert qa['completed_runs'] == 108 and qa['monitoring_rows'] == 10800
    hardware_path = OUT/'reports/hardware_inventory_v2.json'
    if not hardware_path.exists():
        import subprocess
        result = subprocess.run(['powershell', '-NoProfile', '-Command',
            'Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json'],
            capture_output=True, text=True, check=True)
        m.atomic_json(hardware_path, json.loads(result.stdout))
    hardware = json.loads(hardware_path.read_text(encoding='utf-8-sig'))
    cpu = hardware['Name'].strip()
    for relative in ['reports/environment_v2.json', 'reports/experimental_configuration_v2.json']:
        path = OUT/relative
        info = m.read_json(path)
        env = info['environment'] if 'environment' in info else info
        env['verified_cpu_name'] = cpu
        env['verified_cpu_name_receipt'] = 'results_v2/reports/hardware_inventory_v2.json'
        env['hardware_metadata_note'] = 'Added after execution because platform.processor/PROCESSOR_IDENTIFIER returned an empty string; no numerical training configuration changed.'
        m.atomic_json(path, info)
    report_path = OUT/'reports/FINAL_V2_TRAINING_REPORT.md'
    report = report_path.read_text(encoding='utf-8')
    marker = '\n## Verified hardware receipt\n'
    if marker not in report:
        report += marker+'\nNama CPU dari Win32_Processor: '+cpu+'. '
        report += f'{hardware["NumberOfCores"]} physical cores dan {hardware["NumberOfLogicalProcessors"]} logical processors tersedia; '
        report += 'training memakai satu thread. Nama CPU ditambahkan sesudah eksekusi karena platform.processor/PROCESSOR_IDENTIFIER kosong. '
        report += 'Receipt: hardware_inventory_v2.json. Tidak ada perubahan konfigurasi numerik.\n'
        report_path.write_text(report, encoding='utf-8')
    runtime = pd.read_csv(OUT/'metrics/training/training_runtime_v2.csv')
    all_rounds = pd.read_csv(OUT/'metrics/training/all_rounds_v2.csv')
    final = pd.read_csv(OUT/'metrics/training/round100_per_seed_v2.csv')
    summary = pd.read_csv(OUT/'metrics/training/round100_summary_v2.csv')
    result = {'execution_status': 'COMPLETE', 'technical_qa': 'PASS', 'scientific_status': 'WARNING',
        'planned_runs': 108, 'completed_runs': 108, 'failed_runs': 0, 'per_round_records': len(all_rounds),
        'primary_checkpoint_count': 108, 'round100_rows': len(final), 'configuration_summary_rows': len(summary),
        'training_runtime_seconds': float(runtime.run_runtime_seconds.sum()),
        'mean_runtime_per_run_seconds': float(runtime.run_runtime_seconds.mean()),
        'hardware': hardware, 'torch_threads': 1, 'device': 'cpu',
        'undefined_per_round': all_rounds[m.METRIC_COLUMNS].isna().sum().to_dict(),
        'undefined_round100': final[m.METRIC_COLUMNS].isna().sum().to_dict(),
        'warnings': ['Fixed test was opened in V1 before V2 design; not an independent confirmatory validation',
                     'Only eight monitoring positives; one realized partition per scenario; model capacity differs',
                     'IID MLP_LN finite-precision sensitivity documented; do not treat its FedAvg/FedNova difference as a step-normalization benefit'],
        'next_stage': 'Ready for audit and downstream 04_Evaluation_V2/P01 input; neither notebook executed',
        'all_output_paths': 'results_v2/manifests/output_inventory_v2.json',
        'test_inference_executed': False, 'v1_preserved': True}
    m.atomic_json(OUT/'reports/FINAL_DELIVERY_STATUS_V2.json', result)
    m.refresh_output_manifest()
    additional = [ROOT/'notebooks/03_Federated_Training_V2.ipynb', OUT/'reports/notebook_execution_v2.json',
        OUT/'manifests/sha256_manifest_v2.txt', OUT/'manifests/output_inventory_v2.json',
        OUT/'reports/independent_delivery_qa_v2.json', OUT/'reports/iid_numerical_sensitivity_v2.json',
        OUT/'reports/FINAL_V2_TRAINING_REPORT.md', OUT/'reports/FINAL_DELIVERY_STATUS_V2.json']
    delivery = {'status': 'PASS', 'files': [{'path': p.relative_to(ROOT).as_posix(), 'sha256': m.file_sha(p)} for p in additional],
                'note': 'Final post-QA delivery receipt excludes itself to avoid circular hashes; primary experiment identity is unchanged.'}
    m.atomic_json(OUT/'manifests/delivery_manifest_v2.json', delivery)
    # Verify every exported digest against current bytes, including the executed notebook.
    inventory = m.read_json(OUT/'manifests/output_inventory_v2.json')
    for item in inventory+delivery['files']:
        assert m.file_sha(ROOT/item['path']) == item['sha256'], item['path']
    assert not m.DENIED_ACCESSES
    print(json.dumps(m.safe_json(result), indent=2, ensure_ascii=False), flush=True)
    print('All final inventory/delivery hashes verified:', len(inventory), 'inventory entries.', flush=True)

if __name__ == '__main__':
    main()
