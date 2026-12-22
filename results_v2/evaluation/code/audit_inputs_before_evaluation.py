"""Pre-analysis audit, immutable-input snapshot, and selection-policy freeze."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys
import pandas as pd
import torch

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'results_v2/evaluation'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def read(path): return json.loads(path.read_text(encoding='utf-8'))

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')

def main():
    for name in ['reports', 'tables', 'metrics', 'selection', 'handoff', 'manifests', 'configs', 'predictions']:
        (OUT/name).mkdir(parents=True, exist_ok=True)
    evidence = {'status': 'BLOCKED', 'problems': []}
    try:
        delivery = read(ROOT/'results_v2/manifests/delivery_manifest_v2.json')
        inventory = read(ROOT/'results_v2/manifests/output_inventory_v2.json')
        for item in inventory+delivery['files']:
            assert sha(ROOT/item['path']) == item['sha256'], item['path']
        nb = read(ROOT/'notebooks/03_Federated_Training_V2.ipynb')
        assert all(c.get('execution_count') is not None for c in nb['cells'] if c['cell_type'] == 'code')
        run = read(ROOT/'results_v2/manifests/run_manifest_v2.json')
        checkpoint = read(ROOT/'results_v2/manifests/checkpoint_manifest_v2.json')
        cfg = read(ROOT/'results_v2/configs/training_protocol_v2.json')
        h = pd.read_csv(ROOT/'results_v2/metrics/training/all_rounds_v2.csv')
        f = pd.read_csv(ROOT/'results_v2/metrics/training/round100_per_seed_v2.csv')
        s = pd.read_csv(ROOT/'results_v2/metrics/training/round100_summary_v2.csv')
        c = pd.read_csv(ROOT/'results_v2/metrics/training/convergence_aggregated_v2.csv')
        assert run['status'] == 'COMPLETE' and run['completed_runs'] == 108 and run['failed_runs'] == 0
        assert len(h) == 10800 and h.run_id.nunique() == 108 and len(f) == 108 and len(s) == 36 and len(c) == 3600
        assert not h.duplicated(['run_id', 'round']).any()
        assert h.groupby('run_id')['round'].apply(lambda a: list(a) == list(range(1, 101))).all()
        assert h.groupby(['scenario', 'algorithm', 'model']).seed.apply(lambda a: set(a) == {42,123,456}).all()
        assert len(checkpoint['checkpoints']) == len(list((ROOT/'results_v2/checkpoints/training').glob('*.pt'))) == 108
        for item in checkpoint['checkpoints']:
            path = ROOT/item['path']
            assert sha(path) == item['checkpoint_sha256'], item['run_id']
            cp = torch.load(path, map_location='cpu', weights_only=True)
            for key in ['run_id', 'algorithm', 'model', 'scenario', 'seed', 'final_round', 'experiment_identity']:
                assert cp[key] == item[key], (item['run_id'], key)
            assert cp['configuration'] == cfg and cp['final_round'] == 100
        evidence = {'status': 'PASS', 'inventory_hashes_verified': len(inventory), 'delivery_hashes_verified': len(delivery['files']),
            'runs': 108, 'round_records': 10800, 'round100_rows':108, 'configurations':36, 'convergence_rows':3600,
            'checkpoints_hash_and_metadata_verified':108, 'test_payload_opened':False,
            'training_notebook_read':True, 'historical_numerical_warning_read':True, 'problems':[]}
        # Freeze the rule before selection or any test payload reads. No performance-based choice of ordering.
        v1 = read(ROOT/'configs/training_protocol.json')['selection_policy_notebook04']
        assert v1['order'] == ['mean_f1_desc','mean_recall_desc','mean_unweighted_log_loss_asc','predeclared_configuration_order']
        order = [f'{model}_{scenario}_{algorithm}' for model in cfg['models']
                 for scenario in cfg['scenarios'] for algorithm in cfg['algorithms']]
        mapped_v1 = [x.replace('_noniid_', '_noniid_alpha_0p5_') for x in v1['predeclared_configuration_order']]
        assert [x for x in order if x in mapped_v1] == mapped_v1
        protocol = {'schema_version':1, 'round':100, 'threshold':0.5, 'seeds':[42,123,456],
            'selection_keys':['mean_IDA_F1_desc','mean_recall_desc','mean_unweighted_monitoring_log_loss_asc','fixed_configuration_order_asc'],
            'fixed_configuration_order':order, 'numeric_tie_policy':'exact stored float64 means; no rounding before sorting',
            'rule_provenance':'configs/training_protocol.json selection_policy_notebook04; verified V1 implementation sort order',
            'rule_provenance_sha256':sha(ROOT/'configs/training_protocol.json'),
            'v2_order_status':'Editorial V2 extension after monitoring results existed; fixed before selection/test evaluation; not preregistered',
            'order_construction':'models LR,MLP,MLP_LN,ResMLP; scenarios iid,alpha0.5,alpha0.1; algorithms FedAvg,FedProx,FedNova; preserves relative V1 order',
            'test_scope':'Selected configuration only, all three seeds, final round100, no tuning or retraining',
            'test_status':'Historically exposed fixed internal test set; descriptive post-hoc evaluation',
            'test_expected_sha256':read(ROOT/'results/reports/eda/artifact_manifest.json')['data/processed/test_raw.csv']}
        path = OUT/'configs/evaluation_protocol_v2.json'
        if path.exists(): assert read(path) == protocol, 'Evaluation protocol already locked differently'
        else: save(path, protocol)
        snapshot_path = OUT/'manifests/protected_inputs_before_evaluation.json'
        if not snapshot_path.exists():
            files = {}
            for folder in ['notebooks','configs','data','src','scripts','tests','docs','results','research_archive','results_v2']:
                for path in (ROOT/folder).rglob('*'):
                    if not path.is_file() or '__pycache__' in path.parts or OUT in path.parents or path.name == '04_Evaluation_V2.ipynb': continue
                    rel = path.relative_to(ROOT).as_posix()
                    stat = path.stat()
                    item = {'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}
                    if path.suffix.lower() in ['.xpt','.zip'] or 'test_raw' in rel.lower() or '/final_test/' in rel.lower() or 'test_predictions' in rel.lower():
                        item['policy']='metadata-only before selection; sealed payload not opened'
                    else: item['sha256']=sha(path)
                    files[rel]=item
            save(snapshot_path, {'created_utc':datetime.now(timezone.utc).isoformat(), 'files':files})
        save(OUT/'reports/pre_analysis_audit.json', evidence)
        (OUT/'reports/EVALUATION_INPUT_AUDIT.md').write_text(
            '# Evaluation Input Audit\n\nPASS: Notebook03 V2 dibaca, seluruh training inventory dan delivery hashes cocok, '
            '108 run/108 checkpoint dengan metadata sesuai,10800 round records,108 round100 records,36 konfigurasi,3600 convergence records. '
            'Semua seed dan round lengkap; tidak ada duplikasi. Checkpoint dimuat hanya untuk audit state/metadata, tanpa training. '
            'Test payload belum dibuka. Frozen protocol seleksi tersimpan sebelum pemilihan dan test. '
            'V1 menetapkan F1,recall,log-loss,urutan tetap. Perluasan urutan36 konfigurasi adalah keputusan editorial V2 setelah hasil monitoring tersedia, bukan praregistrasi. '
            'Pemeriksaan numerical metrics dan replay inference monitoring dilanjutkan pada notebook. '
            'WARNING sensitivitas numerik MLP_LN IID dipertahankan dari laporan training.\n', encoding='utf-8')
        print(json.dumps(evidence,indent=2))
    except Exception as exc:
        evidence['status']='BLOCKED';evidence['problems'].append(repr(exc))
        save(OUT/'reports/pre_analysis_audit.json',evidence)
        (OUT/'reports/EVALUATION_INPUT_AUDIT.md').write_text('# Evaluation Input Audit\n\nBLOCKED: '+repr(exc)+'\n',encoding='utf-8')
        raise

if __name__ == '__main__': main()
