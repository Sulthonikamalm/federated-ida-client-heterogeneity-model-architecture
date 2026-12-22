# Repository and Protocol Audit V2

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

## Catatan eksekusi dan definisi metric V2

V1 menggunakan zero_division=0 untuk precision/F1 dan belum mencatat MCC dalam training log. V2 menyimpan nilai undefined sebagai NaN disertai alasan dan n_defined, serta menghitung MCC; definisi training objective tidak berubah. Nilai precision/MCC tanpa predicted-positive denominator tidak diganti angka rekaan.

Realisasi α=0,1: attempt1 berukuran1/1194/65 ditolak oleh minimum32 historis; attempt2 berukuran68/996/196 dengan IDA68/2/0 diterima. Tidak ada penggantian seed atau pencarian performa. Snapshot V2 awal (33 run selesai) sengaja dihentikan dan diarsipkan pada results_v2/archive/documentation_format_revision_20261104 untuk memperbaiki dua escape LaTeX dalam Markdown. Kode numerik tidak terdampak. Seluruh108 primary runs diulang pada satu source identity yang telah melewati pemeriksaan32 ekspresi KaTeX. Arsip parsial tidak dihitung sebagai hasil primary V2.

## Identitas skenario dan minibatch V2

Seed derivation menggunakan nama skenario sebagai salah satu key. V2 mengganti key noniid historis menjadi noniid_alpha_0p5 agar konsisten dengan skenario alpha0.1. Oleh sebab itu, membership dan urutan client alpha0.5 identik dengan V1, tetapi stream shuffle minibatch alpha0.5 V2 tidak diklaim identik dengan V1. Seluruh algoritma dan model pada skenario/seed yang sama memakai stream V2 yang dipasangkan. Initialization LR/MLP tetap menggunakan domain dan nama arsitektur V1. Perbandingan utama dilakukan di dalam V2; tidak mencampur hasil V1/V2.
