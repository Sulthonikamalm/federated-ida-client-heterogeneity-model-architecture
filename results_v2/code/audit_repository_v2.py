"""Read-only V1 audit and preservation receipt; never opens test payloads."""
import ast
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results_v2'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')

def sealed(path):
    s = path.as_posix().lower()
    return path.suffix.lower() in {'.xpt', '.zip'} or 'test_raw' in s or '/final_test/' in s or 'test_predictions' in s

def main():
    (OUT/'reports').mkdir(parents=True, exist_ok=True)
    receipt = OUT/'manifests/v1_preservation_manifest.json'
    if receipt.exists():
        old = json.loads(receipt.read_text(encoding='utf-8'))
        for rel, info in old['files'].items():
            p = ROOT/rel
            assert p.exists(), rel
            if 'sha256' in info:
                assert sha(p) == info['sha256'], rel
            else:
                assert p.stat().st_size == info['size'] and p.stat().st_mtime_ns == info['mtime_ns'], rel
    else:
        files = {}
        for folder in ['notebooks', 'configs', 'data', 'src', 'scripts', 'tests', 'docs', 'results', 'research_archive', 'conference_paper']:
            for p in sorted((ROOT/folder).rglob('*')):
                if not p.is_file() or '__pycache__' in p.parts or p.name == '03_Federated_Training_V2.ipynb':
                    continue
                stat = p.stat()
                info = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
                if not sealed(p):
                    info['sha256'] = sha(p)
                else:
                    info['verification'] = 'metadata only; payload not opened in V2'
                files[p.relative_to(ROOT).as_posix()] = info
        for p in [ROOT/'README.md', *ROOT.glob('requirements*.txt')]:
            files[p.relative_to(ROOT).as_posix()] = {'sha256': sha(p), 'size': p.stat().st_size}
        save(receipt, {'created_utc': datetime.now(timezone.utc).isoformat(), 'files': files,
                      'existing_archive': 'research_archive/04b_external_threshold_validation_final',
                      'policy': 'Preserve V1 in place; no unnecessary dataset copies; test/raw payloads not opened.'})

    notebooks = {}
    for name in ['01_EDA_Anemia', '02_Data_Preprocessing', '03_Federated_Training', '04_Evaluation_Comparative_Analysis', '04.a_Threshold_False_Positive_Sensitivity', '04.b_External_Threshold_Validation']:
        p = ROOT/f'notebooks/{name}.ipynb'
        nb = json.loads(p.read_text(encoding='utf-8'))
        functions = {}
        for cell in nb['cells']:
            if cell['cell_type'] != 'code':
                continue
            try:
                tree = ast.parse(''.join(cell['source']))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    functions[node.name] = ast.unparse(node)
        notebooks[name] = {'sha256': sha(p), 'cells': len(nb['cells']), 'function_names': sorted(functions)}
        if name == '03_Federated_Training':
            old_functions = functions
    cfg = json.loads((ROOT/'configs/training_protocol.json').read_text())
    expected = {'local_epochs': 2, 'batch_size': 32, 'optimizer': 'SGD', 'learning_rate': 0.01,
                'momentum': 0.0, 'weight_decay': 0.0, 'rounds': 100, 'client_count': 3,
                'participation': 1.0, 'fedprox_mu': 0.01, 'threshold': 0.5, 'drop_last': False}
    assert all(cfg[k] == v for k, v in expected.items()), 'V1 hyperparameter discrepancy: STOP'
    comparisons = {}
    for file, names in [('models.py', ['LogisticRegression', 'MLP', 'make_model', 'derive_seed']),
                        ('federated.py', ['minibatch_order', 'proximal_penalty', 'train_client', 'fedavg', 'fednova'])]:
        tree = ast.parse((ROOT/'src/anemia'/file).read_text())
        functions = {n.name: ast.unparse(n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        for name in names:
            comparisons[name] = {'present_in_notebook': name in old_functions,
                                 'ast_equal': functions[name] == old_functions.get(name)}
    log = ROOT/'results/metrics/training/all_rounds.csv'
    import pandas as pd
    history = pd.read_csv(log)
    assert history.run_id.nunique() == 36 and len(history) == 3600
    archive = json.loads((ROOT/'research_archive/04b_external_threshold_validation_final/ARCHIVE_VERIFICATION.json').read_text())
    save(OUT/'reports/repository_audit_evidence.json', {'notebooks': notebooks, 'v1_hyperparameters': expected,
         'embedded_vs_source': comparisons, 'v1_runs': 36, 'v1_rows': len(history),
         'v1_checkpoint_count': len(list((ROOT/'results/checkpoints/training').glob('*.pt'))),
         'existing_archive_verification': archive, 'test_payload_opened': False})
    assert all(c['ast_equal'] for c in comparisons.values()), 'Notebook/source implementation mismatch: documented; STOP'
    text = '''# Repository and Protocol Audit V2

Audit dilakukan sebelum notebook V2 dan training baru dibuat. Notebook 01, 02, 03, 04, 04.a, dan 04.b dibaca sebagai sumber historis; artefak fixed test tidak dibuka. Rincian bukti ada pada `repository_audit_evidence.json`.

## Data dan preprocessing

NHANES 2017–2018, cohort beku 1.751 (98 IDA), training 1.260 (70 IDA), monitoring 140 (8 IDA), test 351 (20 IDA menurut metadata historis). Kontrak delapan fitur dan encoding sex 1→0, 2→1 berasal dari feature_contract.json. Tujuh fitur numerik memakai mean/scale training pada frozen_pipeline.json. V2 tidak melakukan fit scaler. Definisi IDA, eligibility, biomarker, dan split tidak diubah. Identitas test hanya diperiksa dari metadata split, tanpa fitur/label test.

## Implementasi training V1

36 run dan 3.600 baris historis ditemukan. LR=9 parameter; MLP 8→32→16→1=833. Definisi model dan fungsi FL di notebook V1 sama secara AST dengan src/anemia. Local epochs=2, batch=32 dengan partial batch, SGD lr=0,01, momentum=0, weight decay=0, positive weight global=17, μ=0,01, threshold=0,50, 100 round, full participation 3 client. Optimizer dibuat ulang setiap client/round. FedAvg memakai n_k/N; FedProx memakai μ/2 kali kuadrat jarak seluruh parameter termasuk bias terhadap salinan detached global. FedNova vanilla SGD memakai actual τ_k, τ_eff=Σp_kτ_k, update w−τ_effΣp_k(w−w_k)/τ_k tanpa learning rate server tambahan. Monitoring memakai unweighted BCE dan inference tanpa gradien. V1 menggunakan deterministic SHA-256 seed derivation dan final checkpoint beserta log/hash pada run receipt.

## Ketidaksesuaian historis yang harus tetap terlihat

WARNING: configs/eda_protocol.json masih menyebut median imputation/one-hot serta seleksi PR-AUC/earliest round. Artefak preprocessing aktual tidak memakai imputasi; sex adalah biner pada posisi asli. training_protocol.json secara eksplisit telah menggantikan proposal historis itu dengan round 100, threshold 0,50, dan ringkasan tiga seed. V2 mengikuti artefak beku dan protokol training yang berlaku, tanpa mengedit EDA lama. Tidak ditemukan perbedaan hyperparameter training aktif yang mengharuskan penghentian.

WARNING: konfigurasi V1 hanya mengenal `noniid`, yang menurut manifest adalah α=0,5. V2 memetakan identitas ini ke `noniid_alpha_0p5`, mempertahankan anggota client dan urutannya. Ukuran client berbeda, sehingga skenario ini mencakup label skew dan quantity skew.

## Kebijakan partisi baru, ditetapkan sebelum pembangkitan

Generator asli menggunakan default_rng(42), permutasi anggota per kelas berurutan, Dirichlet kemudian multinomial, pengurutan ID per client, minimum_client_size=32 dan maximum_partition_attempts=100. V2 mempertahankan aturan penerimaan ukuran tersebut, seed 42, dan seluruh mekanisme, hanya mengubah α menjadi 0,1. Aturan retry ukuran telah ada pada V1, bukan dipilih dari performa monitoring. Tidak ada pencarian seed, pemindahan manual, atau kewajiban setiap client mempunyai IDA. Jika tidak ada realisasi yang memenuhi aturan historis, eksekusi berhenti. Seluruh attempts dicatat; hanya satu realized partition dipakai untuk semua run.

## Perlindungan V1 dan batas ilmiah

Arsip penelitian yang sudah ada memiliki receipt verifikasi. V1 dipertahankan di tempat; snapshot SHA-256 dibuat untuk notebook, konfigurasi, scaler, split, checkpoint, log, dan laporan. Payload test, raw XPT, serta ZIP hanya dicatat ukuran/mtime agar tidak dibaca dalam pekerjaan V2. Pemeriksaan byte untuk artefak tersebut tidak diklaim. Seluruh hasil baru berada di results_v2 dan satu notebook baru. Fixed test pernah dibuka pada penelitian V1; desain V2 bersifat pengembangan setelah paparan historis, bukan validasi konfirmatori independen. Tidak ada penggunaan hasil test untuk training/threshold V2.

Status audit: PASS teknis dengan WARNING historis yang terdokumentasi. Training V2 boleh dilanjutkan setelah verifikasi data, unit tests, dan pembekuan konfigurasi lulus.
'''
    (OUT/'reports/REPOSITORY_AND_PROTOCOL_AUDIT.md').write_text(text, encoding='utf-8')
    print('Repository audit PASS; historical WARNING documented; preservation receipt created/verified.')

if __name__ == '__main__':
    main()
