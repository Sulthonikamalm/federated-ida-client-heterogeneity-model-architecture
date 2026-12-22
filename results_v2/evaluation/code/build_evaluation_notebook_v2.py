"""Self-contained academic evaluation notebook, with no training functions."""
from pathlib import Path
import ast
import re
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'results_v2/evaluation'
source=(OUT/'code/evaluation_v2.py').read_text(encoding='utf-8')
parts=re.split(r'^# %% (\w+)\n',source,flags=re.M)
sections=dict(zip(parts[1::2],parts[2::2]));cells=[]

def md(text):
    assert not any(ord(c)<32 and c!='\n' for c in text)
    assert '—' not in text,'Use prose without em dash'
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text): cells.append(nbf.v4.new_code_cell(text.strip()))

def implementation(name):
    text=sections[name].strip();lines=text.splitlines(keepends=True);tree=ast.parse(text)
    last=0;chunk=''
    for node in tree.body:
        end=node.end_lineno;block=''.join(lines[last:end]);last=end
        if len(chunk)+len(block)>6500 and chunk:code(chunk);chunk=''
        chunk+=block
    if chunk.strip():code(chunk)

md(r'''# 04: Comprehensive Evaluation V2 of Federated Learning for Iron-Deficiency Anemia Screening

## 1. Title and Evaluation Objectives

Notebook ini mengevaluasi 108 run training V2 yang telah selesai, yaitu 36 konfigurasi algoritma, arsitektur, dan skenario dengan tiga training seed. Tujuannya adalah menjelaskan karakteristik performa monitoring, perubahan antarkondisi, efisiensi komputasi, serta prosedur seleksi konfigurasi yang dapat ditelusuri. Seluruh analisis memakai final checkpoint round 100, bukan checkpoint yang dipilih dari round terbaik.

Evaluasi tidak menjalankan training, fine-tuning, pemilihan arsitektur baru, threshold optimization, atau calibration fitting. Implementasi model di bawah hanya untuk memuat bobot dan melakukan inference. Hasil training, scaler, split, dan partisi tetap dilindungi dari penulisan. Semua keluaran baru berada di results_v2/evaluation.

Fixed internal test telah dibuka pada V1 sebelum rancangan V2. Karena itu, bila test dievaluasi, statusnya adalah **historically exposed fixed internal test set**, dengan interpretasi **deskriptif pasca-hoc**. Konfigurasi harus dipilih dan manifest seleksinya disimpan hanya dari monitoring sebelum payload test dibaca. Hanya konfigurasi tersebut dan ketiga seed yang dapat dievaluasi pada test.

Run All dapat dilakukan dari root repository atau folder notebooks. Audit awal dan evaluation protocol wajib tersedia. Rerun memverifikasi seleksi yang sama, input yang sama, dan test cache yang sama; tidak melakukan training ulang.''')
md(r'''## 2. Training V2 Recap

Rancangan training adalah 3 algoritma (FedAvg, FedProx, FedNova), 4 model (LR, MLP, MLP_LN, ResMLP), 3 distribusi (IID, Dirichlet α=0,5, α=0,1), dan seed 42/123/456. Masing-masing run memuat 100 communication rounds. Hasil lengkap adalah 108 checkpoint, 10.800 monitoring records, 108 final per-seed records, 36 ringkasan konfigurasi, dan 3.600 titik konvergensi.

Training menggunakan CPU satu thread, tiga client sequential dengan full participation, dua local epochs, SGD lr 0,01, batch 32 termasuk partial batch, serta global positive weight 17. Monitoring menggunakan 140 peserta yang sama dengan 8 IDA. Frozen test memuat 351 peserta dengan 20 IDA menurut metadata historis; data test belum dibaca pada tahap ini. Setup berikut memasang pengaman penulisan artefak lama dan gerbang pembacaan test.''')
implementation('setup')
code("display(pd.DataFrame({'component':['Algorithms','Models','Scenarios','Seeds','Round','Threshold'], 'setting':[str(ALGORITHMS),str(MODELS),str(SCENARIOS),str(SEEDS),'100','0.50']}))")
md(r'''## 3. Data Sources and Reproducibility Audit

Audit sebelum analisis telah memeriksa inventory dan delivery manifests training V2. Tahap ini mengulang pemeriksaan hash sumber aktual, kelengkapan grid eksperimen, identitas monitoring, urutan fitur, serta metadata checkpoint. Seluruh 108 checkpoint dimuat menggunakan weights_only=True dan state_dict secara strict, lalu prediksi monitoring dihitung ulang tanpa gradien. Hasil harus cocok tepat dengan skor tersimpan dan cocok dengan metrik round 100 dalam toleransi numerik.

Tidak ada impor pipeline training. Empat definisi arsitektur ditulis eksplisit di notebook untuk memastikan format state dapat ditelusuri. Penjelasan arsitektur dan parameter count dibahas pada Bagian 7; di sini definisi tersebut dipakai sebagai loader inference. Jika checkpoint, hash, atau sumber metrik tidak cocok, analisis yang bergantung padanya berhenti.''')
implementation('models')
implementation('metrics')
implementation('inputs')
code("data=load_inputs()\ncheckpoint_qa=verify_checkpoints(data)\ndisplay(pd.DataFrame({'artifact':['round-level history','round100 per seed','configuration summary','convergence aggregate','verified checkpoints'], 'records':[len(data['history']),len(data['final']),len(data['summary']),len(data['convergence']),len(checkpoint_qa)]}))\nprint('Checkpoint audit:',checkpoint_qa.status.value_counts().to_dict())")
md(r'''## 4. Metric Definitions and Validation

Kelas positif 1 adalah IDA menurut definisi laboratorium penelitian. Precision, recall, dan F1 merupakan positive-class metrics; specificity mengukur kelas negatif. ROC-AUC dan Average Precision memakai continuous sigmoid scores. MCC dihitung dari seluruh confusion counts. Decision threshold tetap 0,50 dengan aturan skor lebih besar atau sama dengan threshold.

Monitoring log-loss adalah unweighted BCE pada seluruh 140 peserta, tanpa class weighting atau proximal term. Loss ini berbeda dari weighted training BCE dan objective FedProx. Implementasi log-loss float32 Notebook 03 dipertahankan dan dibandingkan dengan perhitungan NumPy float64 yang stabil.

Precision tidak terdefinisi bila tidak ada prediksi positif. MCC tidak terdefinisi ketika denominator marginal bernilai nol. Nilai demikian tetap NaN dengan alasan yang tercatat, tanpa penggantian menjadi nol. Agregasi memakai mean nilai valid, sample SD dengan ddof=1 bila sedikitnya dua nilai valid, serta n_defined per metrik. n_seeds tetap menyatakan jumlah seed eksperimen dan tidak boleh disamakan dengan jumlah nilai metrik valid. Tabel berikut menampilkan bukti fixture dan ringkasan lokasi undefined metrics sebelum interpretasi.''')
implementation('numerical_audit')
code("display(metric_fixture_tests())\nsummary,undefined_summary,per_round_metrics=audit_metrics(data)\ndisplay(undefined_summary)\ndisplay(data['final'][['monitoring_'+m for m in METRICS]].isna().sum().rename('undefined_at_round100'))")
md(r'''## 5. Client Distribution Analysis

Jumlah peserta dan IDA diverifikasi langsung dari frozen client indices dan label training, bukan dari angka pada instruksi. Pemeriksaan mengharuskan seluruh training rows muncul tepat sekali pada setiap skenario. Tidak ada partition generator yang dipanggil.

Tabel mencakup ukuran client, dukungan dua kelas, proporsi IDA, actual local steps, class diversity, entropy label, serta quantity imbalance. Pada α=0,1 terdapat client hanya positif dan client hanya negatif, sehingga objective lokal berada pada kondisi ekstrem. Interpretasi tidak dapat memisahkan label skew dari quantity skew dan perubahan local steps hanya berdasarkan tiga skenario ini.''')
implementation('partitions')
code("client_table=client_analysis(data)\ndisplay(client_table)")
md(r'''## 6. Federated Learning Algorithm Specifications

Table I diturunkan dari spesifikasi implementasi yang telah dibekukan. FedAvg menggunakan rerata state berbobot jumlah peserta. FedProx mempertahankan agregasi itu dan menambahkan μ/2 kali kuadrat jarak seluruh parameter termasuk bias terhadap global reference detached, dengan μ=0,01. FedNova vanilla SGD menormalkan delta lokal menggunakan actual optimizer steps dan memakai effective steps berbobot ukuran client; learning rate tidak dikalikan kembali pada server.

Variasi jumlah langkah berasal dari dua local epochs dan partial batch yang dipertahankan. Pada IID langkah setiap client sama, sedangkan pada Non-IID langkah berbeda. Detail ini menjadi konteks perbandingan algoritma, bukan alasan untuk mengasumsikan pemenang sebelum melihat hasil.''')
implementation('method_tables')
code("method_tables=methodology_tables(data)\ndisplay(method_tables[0])")
md(r'''## 7. Local Model Architecture Specifications

Table II membandingkan LR linear 8→1, MLP 8→32→16→1, MLP_LN dengan normalisasi pada dua hidden activations, dan ResMLP dengan residual block berdimensi 32 sebelum hidden 16. Semua model menerima delapan fitur yang sama dan mengeluarkan satu raw logit per peserta. Parameter count diverifikasi dari objek aktual dan dicocokkan dengan artefak training.

LayerNorm menambah parameter affine, sedangkan ResMLP menambah dua layer 32→32. Karena kapasitas berubah, perbandingan ini merupakan evaluasi empat arsitektur di bawah protokol yang sama, bukan ablasi yang mengisolasi efek normalisasi atau residual connection.''')
code('display(method_tables[1])')
md(r'''## 8. Experimental Configuration

Table III memisahkan konfigurasi metode dari hasil performa. Cohort, split, fitur, optimizer, class weight, threshold, seed, dan jumlah run merupakan setting yang dipertahankan dari training. Tidak ada setting yang diperbarui berdasarkan hasil monitoring atau test dalam notebook evaluasi ini.''')
code('display(method_tables[2])')
md(r'''## 9. Monitoring Performance: IID

Table IV menampilkan seluruh 12 konfigurasi IID pada round 100, masing-masing mean dan sample SD tiga seed. Nilai ini merepresentasikan 140 peserta monitoring yang sama. Tidak ada pemilihan individual seed, penggantian dengan weighted F1, atau penghilangan konfigurasi berperforma rendah. Kolom numerik lengkap dan n_defined tersedia pada CSV; format mean ± SD hanya untuk presentasi.''')
code("iid_numeric,iid_pretty=monitoring_table(summary,'iid')\ndisplay(iid_pretty)")
md(r'''## 10. Monitoring Performance: Non-IID α=0.5

Table V memakai frozen partition V1 dengan ukuran client berbeda. Performa dibaca bersama variasi seed dan kelas positif yang sedikit, bukan hanya peringkat satu angka. Perubahan dibanding IID dapat mencakup label composition, quantity skew, dan actual local steps. Seluruh 12 konfigurasi tetap ditampilkan.''')
code("alpha05_numeric,alpha05_pretty=monitoring_table(summary,'noniid_alpha_0p5')\ndisplay(alpha05_pretty)")
md(r'''## 11. Monitoring Performance: Non-IID α=0.1

Table VI mengevaluasi satu realized partition dengan heterogenitas ekstrem, termasuk dua client satu kelas. Alpha yang lebih kecil tidak harus menurunkan setiap model dan setiap metrik. Hasil hanya mendeskripsikan realisasi ini; tiga training seed tidak mengukur variasi akibat pembangkitan partisi lain. Seluruh 12 konfigurasi ditampilkan dengan definisi metrik yang sama.''')
code("alpha01_numeric,alpha01_pretty=monitoring_table(summary,'noniid_alpha_0p1')\ndisplay(alpha01_pretty)")
md(r'''## 12. Cross-Scenario Comparative Analysis

Perbandingan antarskenario menggunakan pasangan algorithm, model, dan seed yang sama. Selisih α=0,5 terhadap IID, α=0,1 terhadap IID, serta α=0,1 terhadap α=0,5 dihitung pada tingkat seed sebelum mean dan sample SD. File per-seed mempertahankan nilai kedua kondisi beserta selisihnya agar perhitungan dapat direkonstruksi.

Perubahan F1, recall, MCC, log-loss, dan metrik lain bersifat deskriptif. Tidak digunakan istilah signifikan secara statistik. Satu realized partition setiap skenario menghalangi pemisahan pengaruh konsentrasi Dirichlet dari variasi partisi individual.''')
implementation('comparisons')
code("scenario_pairs,scenario_deltas=paired_comparisons(data['final'],'scenario')\ndisplay(scenario_deltas[['algorithm','model','contrast','delta_monitoring_f1_mean','delta_monitoring_f1_sd','delta_monitoring_recall_mean','delta_monitoring_mcc_mean','delta_monitoring_log_loss_mean']])")
md(r'''## 13. Algorithm-Level Analysis

FedProx dan FedNova dibandingkan dengan FedAvg pada model, skenario, dan seed yang sama; FedNova juga dibandingkan langsung dengan FedProx. Selisih seed disajikan sebelum ringkasan untuk mencegah perlakuan 108 run sebagai observasi pasien independen.

Audit training menunjukkan sensitivitas float32 MLP_LN pada IID. Walaupun FedAvg dan FedNova ekuivalen secara aljabar untuk equal local steps pada input yang sama, urutan operasi pembulatan dapat memicu perbedaan lintasan optimisasi nonlinear. Perbedaan IID tersebut tidak otomatis menjadi bukti manfaat normalisasi FedNova. Rincian diagnosis tetap tersedia pada laporan training asli, tanpa menjalankan ulang training di sini.''')
code("algorithm_pairs,algorithm_deltas=paired_comparisons(data['final'],'algorithm')\ndisplay(algorithm_deltas[['scenario','model','contrast','delta_monitoring_f1_mean','delta_monitoring_f1_sd','delta_monitoring_recall_mean','delta_monitoring_roc_auc_mean','delta_monitoring_mcc_mean','delta_monitoring_log_loss_mean']])")
md(r'''## 14. Architecture-Level Analysis

Perbandingan LR versus MLP memeriksa baseline linear terhadap arsitektur nonlinear. MLP_LN dan ResMLP masing-masing dibandingkan dengan MLP pada algoritma, skenario, dan seed yang sama. Ringkasan menyimpan perubahan per-seed serta n_defined.

Pengaruh arsitektur dapat berinteraksi dengan algoritma dan heterogenitas. Perbaikan satu metrik tidak harus diikuti penurunan log-loss. Perbedaan parameter count dan runtime dilaporkan bersama performa, sehingga efek residual atau LayerNorm tidak diklaim terisolasi.''')
code("architecture_pairs,architecture_deltas=paired_comparisons(data['final'],'architecture')\ndisplay(architecture_deltas[['scenario','algorithm','contrast','delta_monitoring_f1_mean','delta_monitoring_f1_sd','delta_monitoring_recall_mean','delta_monitoring_mcc_mean','delta_monitoring_log_loss_mean']])")
md(r'''## 15. Computational Efficiency

Runtime berasal dari log training V2 yang asli. Mean, sample SD, dan jumlah run ditampilkan untuk algoritma, model, skenario, serta konfigurasi. Measured per-round runtime dipisahkan dari pembagian runtime total run dengan 100, karena total run juga dapat memuat overhead serialization dan verifikasi.

Simulasi memakai CPU satu thread dan client sequential. Angka runtime bukan network latency, bandwidth, atau biaya transmisi rumah sakit. Ukuran payload teoretis memakai asumsi float32, tiga client, satu downlink dan satu uplink bobot per client setiap round, tanpa metadata atau transport overhead. Nilai teoretis tersebut bukan trafik terukur.''')
implementation('efficiency')
code("runtime_groups,efficiency=computational_efficiency(data)\ndisplay(runtime_groups)\ndisplay(efficiency)")
md(r'''## 16. Monitoring-Based Configuration Selection

Aturan seleksi V1 yang aktif telah diaudit: mean positive-class F1 monitoring tertinggi, lalu mean recall tertinggi bila seri, mean unweighted log-loss terendah bila masih seri, dan urutan konfigurasi tetap sebagai tie-breaker terakhir. Urutan V2 dibentuk secara deterministik dari model, skenario, dan algoritma, mempertahankan urutan relatif konfigurasi V1. Urutan lengkap disimpan sebelum seleksi pada evaluation_protocol_v2.json.

Perluasan urutan ke 36 konfigurasi dilakukan setelah hasil monitoring V2 sudah tersedia. Karena itu, bagian editorial V2 ini tidak disebut praregistrasi. Sorting memakai nilai float64 tersimpan tanpa pembulatan sebelum perbandingan. Semua 36 konfigurasi diperingkat pada round 100; ketiga seed dari konfigurasi terpilih dipertahankan. Payload test masih tertutup sampai manifest seleksi dan evaluation lock berhasil disimpan.''')
implementation('selection')
code("selection,ranked=select_configuration(data,summary)\ndisplay(ranked[['rank','configuration','monitoring_f1_mean','monitoring_recall_mean','monitoring_log_loss_mean','fixed_configuration_order']])\ndisplay(selection['tie_break_calculations'])\nprint('Selected:',selection['selected_model'],selection['selected_algorithm'],selection['selected_scenario'])\nprint('Test payload reads before persisted selection:',len(GUARD.test_reads))")
md(r'''## 17. Historically Exposed Internal Test Evaluation

Gerbang test hanya dapat dibuka setelah manifest seleksi monitoring dan evaluation lock tersimpan. Test asli diverifikasi terhadap fingerprint SHA-256 dari manifest EDA sebelum diparsing, lalu peserta, urutan ID, kelas, dan disjointness diperiksa terhadap split beku. Transformasi memakai mean dan scale asli tanpa fitting ulang. Label IDA yang sudah dibekukan dipertahankan.

Hanya tiga final checkpoints dari satu konfigurasi terpilih yang dievaluasi, dengan threshold 0,50. Hasil per-seed mencakup confusion counts, precision, recall, F1, specificity, ROC-AUC, AP, MCC, log-loss, dan Brier. Ketiga seed memprediksi 351 peserta yang sama, sehingga counts tidak boleh dijumlahkan sebagai jumlah pasien unik. Ringkasan seed adalah mean dan sample SD, bukan confidence interval populasi.

Status historis tetap deskriptif pasca-hoc. Jika test asli tidak tersedia, analisis monitoring diselesaikan dan status test dinyatakan NOT EXECUTED. Tidak dibuat metrik test pengganti. Rerun memverifikasi provenance dan skor cache yang sama tanpa memilih ulang menggunakan test.''')
implementation('test_evaluation')
code("test_metrics,test_summary,test_predictions,test_status=internal_test(data,selection)\ndisplay(test_status)\nif test_metrics is not None:\n    display(test_metrics)\n    display(test_summary)")
md(r'''## 18. Monitoring Versus Internal Test

Perbandingan berikut memakai konfigurasi dan seed yang sama pada dua subset. Selisih test minus monitoring dihitung per seed, kemudian diringkas. Dukungan kelas berbeda, yaitu 8 IDA monitoring dan 20 IDA test, sehingga recall berubah dalam langkah diskret yang berbeda.

Perubahan dapat berkaitan dengan variasi sampel, sedikitnya kelas positif, seleksi dari banyak konfigurasi, serta perbedaan thresholded decisions. Ranking metrics dan decision metrics juga dapat bergerak berbeda. Penurunan satu metrik tidak langsung membuktikan penyebab overfitting tertentu. Kedua subset berasal dari siklus NHANES yang sama dan test memiliki paparan historis.''')
implementation('monitoring_vs_test')
code("monitor_test_pairs,monitor_test_summary=compare_monitoring_test(data,selection,test_metrics)\nif monitor_test_pairs is not None:\n    display(monitor_test_pairs)\n    display(monitor_test_summary)")
md(r'''## 19. Statistical Interpretation Boundaries

Analisis utama bersifat deskriptif: nilai tiap seed, mean, sample SD, dan paired differences. Tiga seed bukan tiga populasi pasien independen. Seratus communication rounds merupakan urutan training yang saling bergantung; 108 run juga berbagi data dan banyak setting yang sama.

Dengan tiga training seed dan satu partisi tetap per skenario, notebook tidak memaksakan p-value atau confidence interval populasi dari SD antar-seed. Banyaknya konfigurasi yang dibandingkan dan hanya delapan kasus monitoring membatasi interpretasi peringkat. Hasil tidak digunakan untuk menyatakan superioritas klinis, generalisasi universal algoritma, atau isolasi efek komponen arsitektur.''')
code("display(summary.groupby('scenario')[['monitoring_f1_sd','monitoring_recall_sd','monitoring_log_loss_sd']].agg(['min','max']))")
md(r'''## 20. Publication Table Export

Tables I sampai III memuat metode. Tables IV sampai VI mempertahankan seluruh 36 konfigurasi monitoring. Table VII menyajikan efisiensi komputasi, sedangkan Table VIII hanya dibuat jika evaluasi test konfigurasi terpilih benar-benar dijalankan.

CSV numerik merupakan sumber utama; formatted CSV dan LaTeX menyajikan mean ± sample SD secara konsisten. Caption menjelaskan positive-class metrics, dukungan seed, dan status historis test. Snippet LaTeX memakai table* dengan booktabs dan graphicx untuk integrasi IEEE; tata letak paper enam halaman belum dibuat.''')
implementation('publication')
code("captions=publication_exports(method_tables,summary,efficiency,test_summary,selection)\ndisplay(pd.DataFrame([{'table':name,'caption':caption} for name,caption in captions.items() if name!='table_viii_internal_test' or test_summary is not None]))")
md(r'''## 21. Visualization Handoff

P01 akan memakai sumber konvergensi asli yang telah diverifikasi. Pemeriksaan mengharuskan 3.600 baris, 36 kurva, 100 round per kurva, tiga seed per titik, tanpa duplikasi dan tanpa loss non-finite. Tidak ada figure publikasi dibuat pada tahap ini.

Standar visual disimpan sebagai kontrak: FedAvg biru, FedProx oranye, FedNova hijau; LR solid, MLP dashed, MLP-LN dash-dot, ResMLP dotted. Tiga panel mengikuti IID, α=0,5, dan α=0,1. Garis menunjukkan mean unweighted monitoring log-loss, area menunjukkan mean ± sample SD tiga seed.''')
implementation('handoff')
code("visualization_styles=visualization_handoff(data)\ndisplay(visualization_styles)")
md(r'''## 22. Scientific Discussion

Pembahasan berikut dibentuk setelah seluruh tabel dan paired comparisons tersedia. Angka setiap model dan algoritma dikaitkan dengan skenario, variasi seed, recall, dan loss. Jumlah selisih positif atau negatif bersifat deskriptif pada strata yang dianalisis, bukan ukuran signifikansi atau frekuensi keberhasilan pada populasi lain.

Konfigurasi terpilih merupakan hasil aturan monitoring, bukan klaim bahwa konfigurasi itu terbaik untuk semua kondisi. Interpretasi test ditempatkan terpisah dalam laporan ilmiah karena test memiliki riwayat paparan sebelum rancangan V2.''')
code("comparative_text=observed_comparative_text(data,summary,scenario_deltas,algorithm_deltas,architecture_deltas)\ndisplay(Markdown(comparative_text))")
md(r'''## 23. Limitations

Cohort berasal dari satu siklus NHANES dengan 70 IDA training, 8 IDA monitoring, dan 20 IDA test. Definisi target adalah aturan laboratorium penelitian, bukan diagnosis klinis terkonfirmasi. Seleksi di antara 36 konfigurasi pada monitoring yang kecil dapat menghasilkan optimism. Fixed test telah dibuka pada V1 sebelum keputusan desain V2, sehingga evaluasi ini bukan konfirmasi independen historis.

Satu partisi setiap skenario membatasi generalisasi efek α. Label composition, ukuran client, dan local steps berubah bersama. Arsitektur berbeda kapasitas, dan sensitivitas float32 pada MLP-LN IID tetap dipertahankan sebagai warning. Simulasi CPU tidak mengukur network latency atau deployment rumah sakit. Tidak ada jaminan privasi formal, threshold optimization, atau fitting kalibrasi yang diuji dalam notebook ini.''')
md(r'''## 24. Final Evaluation Audit

Audit akhir memeriksa kelengkapan eksperimen, integritas metrik, partisi, perbandingan berpasangan, seleksi monitoring, gerbang test, tabel publikasi, kesiapan visualisasi, dan perlindungan artefak lama. PASS teknis tidak menghapus WARNING ilmiah. Manifest akhir mencatat file yang benar-benar dihasilkan; tidak ada placeholder hasil sukses.

Notebook berhenti pada evaluasi dan penyerahan artefak untuk ditinjau. P01 dan paper konferensi tidak dibuat pada tahap ini.''')
implementation('final_audit')
code("final_qa=final_reports(data,summary,selection,test_metrics,test_summary,test_status,comparative_text,visualization_styles)\ndisplay(final_qa)\nprint('Evaluation artifact entries:',refresh_manifests())\ndisplay(read_json(OUT/'reports/FINAL_EVALUATION_STATUS.json'))")

nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python','version':'3.11'}})
for c in cells:
    if c.cell_type=='code':
        compile(c.source,'<evaluation-cell>','exec')
        tree=ast.parse(c.source)
        forbidden=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ['backward','fit','step','train']]
        assert not forbidden,'Training/fitting operation in evaluation notebook'
nbf.validate(nb)
path=ROOT/'notebooks/04_Evaluation_V2.ipynb'
if (OUT/'manifests/evaluation_lock.json').exists() and path.exists():
    old=nbf.read(path,as_version=4)
    if [(c.cell_type,c.source) for c in old.cells] != [(c.cell_type,c.source) for c in cells]:
        raise RuntimeError('Locked evaluation source cannot be changed after test exposure.')
    print('Source unchanged; preserved notebook outputs.')
else:
    nbf.write(nb,path);print('Created',path,'cells',len(cells))
