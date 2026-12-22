"""Build the self-contained, academically narrated V2 notebook, without touching V1."""
from pathlib import Path
import ast
import json
import re
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
source = (ROOT/'results_v2/code/training_v2.py').read_text(encoding='utf-8')
parts = re.split(r'^# %% (\w+)\n', source, flags=re.M)
sections = dict(zip(parts[1::2], parts[2::2]))
cells = []

def md(text):
    text = text.replace('round 100_', 'round100_')
    for old, new in [('Notebook01', 'Notebook 01'), ('Notebook03', 'Notebook 03'), ('Notebook04', 'Notebook 04'),
                     ('Training1260', 'Training 1260'), ('usia20', 'usia 20'), ('Label1', 'Label 1'),
                     ('Sex1', 'Sex 1'), ('dan2', 'dan 2'), ('default_rng42', 'default_rng(42)'),
                     ('minimum32', 'minimum 32'), ('maksimum100', 'maksimum 100'), ('konfigurasi12', 'konfigurasi 12'),
                     ('masing-masing12', 'masing-masing 12'), ('TableI', 'Table I'), ('TableII', 'Table II'),
                     ('TableIII', 'Table III'), ('TableIV', 'Table IV'), ('TableVI', 'Table VI'),
                     ('round1', 'round 1'), ('berisi1', 'berisi 1'), ('berisi70', 'berisi 70'),
                     ('100 round,10', '100 round, 10'), ('108 run,10', '108 run, 10'), ('records,108', 'records, 108')]:
        text = text.replace(old, new)
    text = re.sub(r'\$\$([\s\S]*?)\$\$', lambda m: '\n$$\n'+m.group(1).strip()+'\n$$\n', text)
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))

def implementation(section):
    """Keep top-level functions intact, split long sections into readable cells."""
    text = sections[section].strip()
    lines = text.splitlines(keepends=True)
    nodes = ast.parse(text).body
    blocks, previous = [], 0
    for node in nodes:
        end = node.end_lineno
        blocks.append(''.join(lines[previous:end]))
        previous = end
    chunk = ''
    for block in blocks:
        if len(chunk)+len(block) > 6500 and chunk:
            code(chunk)
            chunk = ''
        chunk += block
    if chunk.strip(): code(chunk)

md(r'''# 03 — Federated Learning Training V2: FedAvg, FedProx, and FedNova Across Four Classifier Architectures and Three Data Distributions

## 1. Notebook Title and Research Objective

Penelitian ini menguji perubahan perilaku optimisasi dan performa monitoring untuk skrining *laboratory-defined iron-deficiency anemia* (IDA) pada simulasi Federated Learning (FL) tabular. Semua model V1 dan model tambahan dilatih kembali dari initialization dalam satu pipeline V2. Tidak ada penggabungan checkpoint atau hasil training lama ke hasil baru.

LR memberikan baseline linear. MLP mempertahankan struktur V1. MLP dengan Layer Normalization menguji normalisasi hidden activations; ResMLP menguji arsitektur ringan dengan residual connection dan kapasitas yang lebih besar. Tiga skenario distribusi menguji satu realisasi IID serta dua tingkat konsentrasi Dirichlet. Tiga training seed memberikan gambaran variasi initialization dan minibatch pada partisi tetap, bukan confidence interval populasi.

**Batas tahap ini:** training, monitoring, checkpoint, integritas, dan ekspor data. Tidak ada inferensi fixed test, threshold optimization, LLM, paper, atau figure publikasi. Test asli pernah dibuka dalam V1 sebelum rancangan V2; pengembangan ini tidak merupakan validasi konfirmatori independen.

**Cara menjalankan:** Run All dari root proyek atau folder notebooks. Seluruh implementasi model, FL, metrics, dan QA tertulis langsung di notebook. Artefak input beku serta laporan audit repository wajib tersedia. Resume pada tingkat run memeriksa hasil selesai dan mengulang hanya run tidak selesai/invalid dari initialization identik.''')
md(r'''## 2. Research Design

Faktor eksperimen ditetapkan sebelum training: 3 algoritma (FedAvg, FedProx, FedNova), 4 model (LR, MLP, MLP_LN, ResMLP), 3 distribusi (IID, α=0,5, α=0,1), dan seed 42/123/456. Dengan demikian, $3\times4\times3\times3=108$ run, masing-masing 100 communication rounds. Hasil lengkap memuat 10.800 monitoring records dan 108 final checkpoints. Ada 36 konfigurasi sebelum agregasi tiga seed.

Kondisi training disamakan: tiga client berpartisipasi penuh, dua local epochs, batch 32 dengan partial batch terakhir, SGD lr 0,01, momentum 0, weight decay 0, positive weight 17, dan threshold 0,50. Tidak ada scheduler atau early stopping. Sel environment menetapkan CPU satu thread, helper penulisan atomik, serta guard pembacaan test dan penulisan artefak V1.''')
implementation('environment')
code("display(pd.DataFrame({'factor': ['Algorithms', 'Architectures', 'Scenarios', 'Training seeds', 'Rounds per run'], 'values': [str(ALGORITHMS), str(MODELS), str(list(SCENARIOS)), str(SEEDS), '100']}))")
md(r'''## 3. Data and Preprocessing Contract

Cohort NHANES 2017–2018 yang telah dibekukan berisi 1.751 peserta (98 IDA), usia20–44, dengan eligibility dan aturan biomarker Notebook01. Label1 adalah definisi laboratorium penelitian, bukan diagnosis dokter. Training1260/70 dan monitoring 140/8 dimuat dari NPZ asli. Test 351/20 hanya diketahui melalui protokol/metadata historis; payload test tidak dibuka.

Urutan input adalah RIDAGEYR, RIAGENDR, LBXRBCSI, LBXMCVSI, LBXRDW, LBXWBCSI, LBXPLTSI, LBXMPSI. Sex1→0 dan2→1. Tujuh fitur numerik menggunakan mean dan scale training beku. Verifikasi membandingkan transformasi aritmetika beku terhadap NPZ, tanpa fit ulang atau feature engineering. Participant IDs hanya untuk audit dan tidak dimasukkan sebagai prediktor.

Audit repository telah disimpan di results_v2/reports/REPOSITORY_AND_PROTOCOL_AUDIT.md. Konfigurasi EDA historis memuat proposal yang telah digantikan; V2 mengikuti preprocessing aktual dan training protocol yang berlaku. Setiap ketidaksesuaian shape, dtype, hash, label, atau overlap menghentikan eksekusi.''')
implementation('data')
code("data = load_frozen_data()\ndisplay(pd.DataFrame([{'split': k, 'n': len(data[k]['y']), 'IDA': int(data[k]['y'].sum()), 'input_dtype': str(data[k]['X'].dtype)} for k in ['training', 'monitoring']]))")
md(r'''## 4. Federated Data Partitioning

IID dan Non-IID α=0,5 dimuat dari frozen client indices V1 tanpa pembangkitan ulang. α=0,1 mengikuti generator yang sama: default_rng42, permutasi per kelas, Dirichlet, alokasi multinomial, lalu pengurutan ID. Aturan penerimaan minimum32 dan maksimum100 attempts diwarisi dari V1 dan telah dicatat sebelum realisasi diperiksa. Tidak ada seed retry, pemilihan berdasarkan performa, atau perpindahan peserta manual. Semua attempts dicatat dan satu realized partition dibekukan untuk semua algoritma, arsitektur, dan training seed.

Jumlah optimizer steps client $k$ adalah $\tau_k=E\lceil n_k/B\rceil$, dengan $E=2$ local epochs, ukuran batch $B=32$, dan $n_k$ peserta. Client dengan nol IDA tetap diperbolehkan apabila tidak kosong. Ukuran client yang berbeda berarti heterogenitas mencakup label skew sekaligus quantity skew. Local ROC-AUC tidak dihitung.''')
implementation('partitions')
code("partition_table, partition_manifest = prepare_partitions(data)\ndisplay(partition_table)\nprint('α=0.1 accepted attempt:', partition_manifest['noniid_alpha_0p1']['accepted_attempt'])")
md(r'''## 5. Local Model Architectures

Semua classifier menerima float32 tensor $(b,8)$ dan menghasilkan raw logit $(b,)$, termasuk ketika $b=1$. Fungsi sigmoid hanya digunakan pada evaluasi. LR memakai Linear(8,1). MLP memakai Linear(8,32)→ReLU→Linear(32,16)→ReLU→Linear(16,1), sama secara struktural dengan V1. MLP_LN menyisipkan LayerNorm 32 dan LayerNorm 16 pada kedua hidden activations, tanpa mengubah standardisasi input.

ResMLP memakai proyeksi8→32, ReLU, residual block 32→32→32 dengan ReLU di antara dua linear, addition terhadap input block, ReLU, kemudian32→16→1. Penjumlahan residual berada pada dimensi 32. Perubahan performa ResMLP tidak dapat diatribusikan semata-mata pada residual connection karena jumlah parameter berbeda. Parameter count dihitung dari objek aktual dan diekspor sebagai sumber TableII.''')
implementation('models')
code("model_specs = export_model_specs()\ndisplay(model_specs[['model', 'parameter_count', 'normalization', 'residual_connection', 'output']])")
md(r'''## 6. Federated Learning Algorithms

Setiap round dimulai dari global state yang sama untuk tiga client; masing-masing melakukan local SGD dan mengembalikan state baru. Misalkan $w^t$ adalah parameter global sebelum round $t$, $w_k^{t+1}$ hasil training client $k$, $n_k$ ukuran client, $N=\sum_kn_k=1260$, serta $p_k=n_k/N$.

FedAvg memperbarui global model melalui rerata parameter lokal berbobot jumlah peserta, sebagaimana Persamaan(1).

$$w^{t+1}=\sum_{k=1}^{3}p_k w_k^{t+1}.\tag{1}$$

FedProx memakai agregasi Persamaan(1), tetapi menambahkan proximal term pada objective lokal. Untuk parameter lokal $w$, BCE berbobot $F_k(w)$, dan $\mu=0{,}01$, objective dinyatakan pada Persamaan(2).

$$F_k(w)+\frac{\mu}{2}\lVert w-w^t\rVert_2^2.\tag{2}$$

Reference $w^t$ disalin dan detached; semua weights dan bias masuk penalty. Tidak ada gradient pada reference. Formulasi mengikuti [Li et al., Federated Optimization in Heterogeneous Networks](https://arxiv.org/abs/1812.06127), dengan implementasi vanilla SGD V1.

Untuk FedNova vanilla SGD tanpa momentum, actual optimizer steps $\tau_k$ menormalkan selisih global dan local state. Definisikan $\tau_{\mathrm{eff}}=\sum_kp_k\tau_k$ dan $d_k=(w^t-w_k^{t+1})/\tau_k$. Update mengikuti Persamaan(3).

$$w^{t+1}=w^t-\tau_{\mathrm{eff}}\sum_{k=1}^{3}p_k d_k.\tag{3}$$

Learning rate sudah terkandung dalam local delta sehingga tidak dikalikan kembali pada server. Jika semua $\tau_k$ sama, Persamaan(3) ekuivalen dengan FedAvg dalam toleransi floating point. Implementasi mengikuti varian V1 dan kerangka normalized updates pada [Wang et al., Tackling the Objective Inconsistency Problem in Heterogeneous Federated Optimization](https://papers.nips.cc/paper/2020/file/564127c03caab942e503ee6f810f54fd-Paper.pdf). Kesamaan atau perbedaan performa tidak membuktikan keunggulan universal algoritma.''')
implementation('algorithms')
code("algorithm_specs = export_algorithm_specs()\ndisplay(algorithm_specs)")
md(r'''## 7. Experimental Hyperparameters

Weighted training BCE menggunakan positive weight global $q=N_-/N_+=1190/70=17$ untuk semua client. Jika $a_i$ logit, $y_i\in\{0,1\}$ label, dan $b$ ukuran minibatch, loss training pada Persamaan(4) memakai mean atas jumlah contoh, bukan normalisasi jumlah bobot.

$$\mathcal{L}_{\mathrm{train}}=-\frac1b\sum_{i=1}^{b}\left[17y_i\log\sigma(a_i)+(1-y_i)\log(1-\sigma(a_i))\right].\tag{4}$$

Monitoring log-loss adalah BCE **tanpa class weighting** pada140 peserta, tanpa proximal penalty. Precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2TP/(2TP+FP+FN), specificity=TN/(TN+FP), serta MCC memakai pembilang TP×TN−FP×FN dan akar produk keempat marginal pada denominator. ROC-AUC dan Average Precision memakai skor, bukan label threshold. Brier adalah mean kuadrat selisih skor dan label. Prediksi positif memakai skor≥0,50. Denominator nol menghasilkan NaN dengan alasan eksplisit; ringkasan menyimpan n_defined. Ini berbeda dari konvensi zero_division=0 V1 dan dicatat secara terbuka, tanpa mengubah training.

Semua metrik monitoring dihitung sesudah server update, dalam evaluation mode dan inference_mode. Tidak ada threshold search, kalibrasi, resampling, atau pemilihan checkpoint terbaik selama training.''')
implementation('metrics')
code("display(pd.DataFrame([{'parameter': k, 'value': str(CFG[k])} for k in ['local_epochs', 'batch_size', 'optimizer', 'learning_rate', 'momentum', 'weight_decay', 'rounds', 'pos_weight', 'fedprox_mu', 'threshold', 'device']]))")
md(r'''## 8. Unit Testing and Numerical Validation

Training utama hanya boleh berjalan setelah critical gate PASS. Uji setiap model mencakup forward batch 1/32/partial aktual dari semua client, backward, finite gradients seluruh parameter, optimizer step, save/load, dan inference identik sesudah reload. Pemeriksaan khusus menguji dimensi LayerNorm/residual serta kompatibilitas state pada FedAvg/FedNova.

Toy fixtures hanya menguji matematika perangkat lunak dan tidak menjadi synthetic patient records. Untuk global10, local8/7, bobot1/4 dan3/4, serta langkah1/3, FedAvg=7,25 sedangkan FedNova=6,875. Equal-step equivalence, zero-step rejection, proximal weights/biases, detached reference, μ0 equivalence, dan weighted BCE manual diuji. Hasil aktual disimpan pada unit_test_results_v2.csv.''')
implementation('tests')
code('unit_results = unit_tests(data)')
md(r'''## 9. Random Seed and Reproducibility Protocol

Partition seed 42 dipisahkan dari training seed 42/123/456. Initialization menggunakan SHA-256 dari domain, model, dan training seed, tanpa algorithm atau scenario. Minibatch order menggunakan domain, training seed, scenario, client, round, dan epoch, tanpa algorithm atau model. Model allocation memulihkan global RNG, sehingga perubahan urutan run tidak mengubah initialization run lain.

Konfigurasi dibekukan sesudah gate, sebelum training 108 run. Experiment identity mengikat input hashes, realized partitions, source notebook tanpa outputs, implementation, dan versi software. Resume menolak percampuran kode/data/config yang berbeda. CPU satu thread dan deterministic algorithms membantu pengulangan pada lingkungan yang sama; kesamaan bitwise lintas hardware atau versi pustaka tidak dijamin.''')
implementation('freeze')
code("experiment_identity, environment = freeze_experiment(data, partition_manifest, model_specs)\nprint('Frozen experiment identity:', experiment_identity)\ndisplay(pd.Series(environment))")
md(r'''## 10. Full Federated Training

Loop berikut benar-benar menjalankan 108 run baru, masing-masing 100 round, dengan tiga client sequential berpartisipasi penuh. Setiap local optimizer dibuat ulang. Per-round log di-flush ke berkas partial; final log dan checkpoint disimpan atomik, lalu receipt menandai transaksi lengkap. Jika terjadi interupsi, run yang belum lengkap diulang dari round 0. Hasil run valid tetap dipertahankan.

Run dianggap selesai hanya bila100 round, final checkpoint, hash berkas/state, metadata, dan prediksi monitoring sesudah reload sesuai. Artefak invalid diarsipkan dalam results_v2 sebelum training ulang. Progres ditampilkan satu baris per run; tidak ada pembanjiran output per round.''')
implementation('training')
code('run_records, run_failures, orchestration_seconds = execute_all_runs(experiment_identity, data)')
md(r'''## 11. Monitoring History Validation

Validasi mencocokkan seluruh 108 identitas deterministik, urutan round integer1–100, keunikan(run_id,round), pairing initialization, serta confusion support140=8 positif+132 negatif. Tidak dibuat baris sintetis untuk melengkapi hasil parsial. Setiap metric non-finite yang tidak terdefinisi harus memiliki alasan eksplisit; log-loss wajib finite.

Ekspor per-round dan round 100 berasal dari log terverifikasi. Pengelompokan memakai dropna=False karena alpha IID disimpan sebagai missing, bukan angka buatan. Rerata dan sample SD(ddof=1) dihitung dari tiga seed setelah inferensi masing-masing run.''')
implementation('exports')
code("all_rounds, round100, summary, convergence, runtime, complete = export_and_validate(experiment_identity, data, run_records, run_failures)\ndisplay(pd.DataFrame({'artifact': ['unique_runs', 'all_rounds', 'round100_per_seed', 'round100_summary', 'convergence_aggregated'], 'actual': [all_rounds.run_id.nunique(), len(all_rounds), len(round100), len(summary), len(convergence)], 'expected': [108, 10800, 108, 36, 3600]}))")
md(r'''## 12. Round-100 Performance Summary

Tiga tabel berikut menampilkan seluruh 12 konfigurasi per skenario, masing-masing mean dan sample SD tiga seed. Metrik adalah hasil monitoring, bukan final test. Tidak ada pemilihan hanya konfigurasi terbaik. Recall berubah dalam kelipatan 1/8 per run, sehingga perbedaan kecil perlu dibaca bersama TP/FN dan variasi seed. File CSV menyimpan mean/SD sebagai kolom numerik terpisah beserta n_defined.''')
code("for scenario in SCENARIOS:\n    display(Markdown('### '+scenario))\n    columns = ['model', 'algorithm', 'n_seeds'] + [m+s for m in METRIC_COLUMNS for s in ['_mean', '_sd']]\n    display(summary.loc[summary.scenario.eq(scenario), columns].reset_index(drop=True))")
md(r'''## 13. Computational Efficiency

Runtime per run menggunakan perf_counter dan CPU process_time; per-round runtime memuat local training, agregasi, serta evaluasi monitoring. Biaya startup kernel dan pengujian tidak termasuk runtime run. Seluruh client dijalankan sequential pada CPU satu thread. Hasil ini mengukur biaya komputasi simulasi dan tidak merepresentasikan latency komunikasi rumah sakit atau jaringan terdistribusi. Nilai per konfigurasi merupakan ringkasan tiga seed.''')
code("display(runtime[['run_id', 'run_runtime_seconds', 'run_cpu_seconds']])\ndisplay(runtime.groupby(['model', 'algorithm', 'scenario']).run_runtime_seconds.agg(['mean', 'std', 'sum']))\nprint('Total recorded training runtime (seconds):', runtime.run_runtime_seconds.sum())")
md(r'''## 14. Model and Checkpoint Integrity

Setiap checkpoint mengikat run identity, architecture identifier, round 100, state_dict, feature order, referensi input/configuration, parameter count, final monitoring metrics, dan provenance. Verifikasi reload seluruh checkpoint telah dilakukan pada ekspor. Skor monitoring harus identik dengan tensor skor tersimpan, sedangkan pembandingan CSV memakai toleransi 1e-12.

checkpoint_hash di dalam checkpoint adalah canonical state hash. File SHA-256 tersimpan pada receipt dan manifest eksternal untuk menghindari self-reference. Replay independen dua round pada setiap arsitektur/α0,1/FedNova/seed 42 menguji bahwa trajectory tidak berubah ketika dieksekusi ulang.''')
# Final report helper definitions are placed here, prior to the audit/report calls.
implementation('final_reports')
code("if complete:\n    replay_results = independent_reproducibility_check(data, experiment_identity)\n    display(pd.DataFrame(replay_results))\nelse:\n    print('Independent full-set replay postponed: execution is partial.')\nprint('Verified final checkpoints:', len(read_json(OUT/'manifests/checkpoint_manifest_v2.json')['checkpoints']))")
md(r'''## 15. Data Export for Evaluation and Visualization

Artefak TableI (algoritma), TableII (arsitektur), dan TableIII (konfigurasi) terpisah dari performa. round 100_summary_v2.csv mendukung TableIV–VI, masing-masing12 konfigurasi. all_rounds_v2.csv memuat 10.800 records; convergence_aggregated_v2.csv memuat 3.600 baris jika lengkap. Setiap titik kurva mempunyai n_seeds 3 dan sample SD. P01 dapat membuat tiga panel dengan 12 kurva per panel tanpa training ulang.

Sel berikut memeriksa file aktual. Notebook04 V2 dan notebook visualisasi tidak dibuat pada tahap ini. Tidak ada figure publikasi final dalam Notebook03.''')
code("export_paths = [OUT/'metrics/training'/f for f in ['all_rounds_v2.csv', 'round100_per_seed_v2.csv', 'round100_summary_v2.csv', 'convergence_aggregated_v2.csv', 'training_runtime_v2.csv']]\ndisplay(pd.DataFrame([{'path': str(p.relative_to(ROOT)), 'exists': p.is_file(), 'bytes': p.stat().st_size} for p in export_paths]))")
md(r'''## 16. Scientific Discussion

Pembahasan awal dibatasi pada distribusi hasil monitoring round 100. Rentang F1 dan loss antar konfigurasi diperoleh dari data aktual pada sel berikut. Tiga seed mengukur variasi training pada partisi tetap. Mean loss terendah tidak harus menghasilkan F1 tertinggi karena loss menggunakan skor kontinu sedangkan F1 bergantung pada threshold 0,50 dan sedikit kasus positif.

Tidak ditetapkan bahwa FedNova, FedProx, LayerNorm, atau residual connection unggul universal. Relasi matematis FedAvg dan FedNova pada IID dengan langkah sama harus dibaca bersama toleransi numerik. Perbedaan pada Non-IID dapat melibatkan ukuran client, jumlah langkah lokal, label skew, dan arsitektur.''')
code("display(summary.groupby('scenario')[['monitoring_f1_mean', 'monitoring_log_loss_mean']].agg(['min', 'max']))\ndisplay(all_rounds[METRIC_COLUMNS].isna().sum().rename('undefined_records'))")
md(r'''## 17. Limitations

Simulasi menggunakan satu cohort NHANES, tiga client, satu realized partition per skenario, dan 70 kasus IDA training. Delapan kasus positif monitoring membatasi ketelitian estimasi sensitivitas; pengulangan training seed tidak menambah peserta independen. Realisasi α0,1 dapat memiliki client tanpa IDA dan tidak selalu merugikan semua classifier. Besaran alpha bukan ukuran empiris tunggal seluruh heterogenitas.

Kapasitas empat arsitektur berbeda, khususnya ResMLP. Waktu CPU tidak mengukur latency jaringan. Pembagian data secara simulasi tidak memberikan jaminan privasi formal, dan model belum merupakan sistem klinis yang diterapkan. Weighted BCE dapat mengubah interpretasi skor sigmoid sebagai probabilitas yang terkalibrasi. Definisi IDA berbasis aturan laboratorium tetap mengikuti Notebook01.

Test asli pernah dibuka pada V1 sebelum keputusan rancangan V2. Tahap ini melarang akses test dan tuning threshold, namun riwayat tersebut tetap membatasi klaim konfirmatori. Evaluasi lanjutan harus mempertahankan keterbatasan ini dan menjalani audit sebelum akses test baru.''')
md(r'''## 18. Final Execution Report

Laporan akhir dibentuk dari artefak aktual dan verifikasi ulang perlindungan V1. Status COMPLETE memerlukan108 run,10.800 records,108 checkpoint, dan seluruh keluaran turunan. QA menggunakan PASS, WARNING, atau BLOCKED. WARNING metodologis tetap ditampilkan meskipun seluruh pemeriksaan teknis lulus. Inventaris dan SHA-256 manifest mencatat file yang benar-benar dibuat; payload test tidak dibuka atau di-hash ulang.''')
code("qa_results = write_final_reports(experiment_identity, data, partition_table, summary, all_rounds, runtime, complete, run_failures, environment, orchestration_seconds)\nartifact_count = refresh_output_manifest()\nprint('Execution:', 'COMPLETE' if complete else 'PARTIAL')\nprint('Completed:', len(runtime), '/108; failed:', len(run_failures), '; records:', len(all_rounds), '; checkpoints:', len(runtime))\nprint('Manifested V2 artifacts:', artifact_count)\ndisplay(Markdown((OUT/'reports/FINAL_V2_TRAINING_REPORT.md').read_text(encoding='utf-8')))\nrequire(complete, 'Training is PARTIAL. Successful runs are preserved; inspect manifest and failure reports.')")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}, 'language_info': {'name': 'python', 'version': '3.11'}})
for cell in nb.cells:
    if cell.cell_type == 'code': compile(cell.source, '<notebook-cell>', 'exec')
nbf.validate(nb)
for cell in nb.cells:
    if cell.cell_type == 'markdown':
        assert not any(ord(ch)<32 and ch != chr(10) for ch in cell.source), 'Invalid control character in Markdown'
path = ROOT/'notebooks/03_Federated_Training_V2.ipynb'
lock = ROOT/'results_v2/manifests/experiment_lock_v2.json'
if lock.exists() and path.exists():
    old = nbf.read(path, as_version=4)
    old_source = [(c.cell_type, c.source) for c in old.cells]
    new_source = [(c.cell_type, c.source) for c in nb.cells]
    if old_source != new_source:
        raise RuntimeError('Frozen experiment notebook source cannot be changed in place.')
    print('Notebook unchanged; preserved execution outputs.')
else:
    nbf.write(nb, path)
    print('Created', path, 'cells=', len(cells))
