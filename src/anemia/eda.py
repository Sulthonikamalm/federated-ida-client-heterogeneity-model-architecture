"""Auditable training-only EDA, tables, figures, and Indonesian interpretation."""
from __future__ import annotations

import json
import math
import hashlib
from itertools import combinations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter
from IPython.display import Markdown, display
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.decomposition import PCA

from .data import (EXPECTED, FILES, UNITS, digest, dirichlet_partition,
                   iid_partition, label_components, load_experiment_bundle, partition_summary,
                   save_json, stable_hash, validate_partition, write_manifest)
from .i18n import localize

COLORS = {0: '#3574a6', 1: '#c65145'}
CONTEXT = {
    'RIDAGEYR': 'Rentang usia dibatasi desain cohort; bentuk distribusi bukan representasi semua usia dewasa.',
    'LBXRBCSI': 'Jumlah eritrosit adalah informasi biologis yang sah; tidak memasukkan Hb, MCH, atau MCHC untuk merekonstruksi Hb.',
    'LBXMCVSI': 'Volume eritrosit memberi konteks mikrositosis, yang tidak spesifik untuk defisiensi besi.',
    'LBXRDW': 'Variasi ukuran eritrosit dapat menyertai gangguan eritropoiesis; RDW tidak menentukan etiologi secara tunggal.',
    'LBXPLTSI': 'Jumlah trombosit dapat bervariasi bersama banyak kondisi hematologis maupun reaktif.',
    'LBXWBCSI': 'Jumlah leukosit memberi konteks hematologi umum; tidak menggantikan pemeriksaan inflamasi.',
    'LBXMPSI': 'Volume trombosit merupakan parameter CBC tambahan dan dapat sensitif terhadap proses pemeriksaan.',
    'LBXHGB': 'Hb membentuk komponen anemia pada label; pemisahan menurut label sebagian terjadi secara definisional.',
    'LBXFER': 'Ferritin merefleksikan cadangan besi sekaligus protein fase akut; inflamasi dapat meninggikannya.',
    'LBXHSCRP': 'CRP merupakan indikator inflamasi yang tidak spesifik; CRP rendah tidak memastikan ketiadaan inflamasi tanpa AGP.',
}


class EDA:
    def __init__(self, context):
        self.c = context
        self.root, self.out = context['root'], context['reports']
        self.train, self.cfg = context['training'], context['config']
        self.features = self.cfg['features']
        self.scope = context['scope']
        self.numeric = [f for f in self.features if f != 'RIAGENDR']
        self.audit_vars = ['LBXHGB', 'LBXFER', 'LBXHSCRP']
        self.notes, self.figures, self.visual_texts = [], [], []
        sns.set_theme(style='whitegrid', context='notebook', font_scale=1.05)
        matplotlib.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 300, 'axes.spines.top': False, 'axes.spines.right': False})

    def table(self, data, name, limit=30):
        data.to_csv(self.out/f'{name}.csv', index=False)
        display(data.head(limit))
        if len(data) > limit:
            display(Markdown(f'Tabel lengkap: `{name}.csv` ({len(data):,} baris); pratinjau {limit} baris.'))
        return data

    def note(self, section, goal, observed, interpretation, implication, limitation):
        text = (f'### {section}\n\n**Tujuan Analisis:** {goal}\n\n**Hasil Observasi:** {observed}\n\n'
                f'**Interpretasi:** {interpretation}\n\n**Implikasi Penelitian:** {implication}\n\n**Keterbatasan:** {limitation}')
        self.notes.append(text)
        display(Markdown(text))

    def fig(self, fig, name, interpretation):
        fig.canvas.draw()
        texts=[(artist,artist.get_text()) for artist in fig.findobj(match=Text)]
        original_formatters=[(axis,axis.get_major_formatter()) for ax in fig.axes for axis in [ax.xaxis,ax.yaxis]]
        def signature():
            h=hashlib.sha256()
            for ax in fig.axes:
                for line in ax.lines:
                    h.update(repr(np.asarray(line.get_xdata()).tolist()).encode())
                    h.update(repr(np.asarray(line.get_ydata()).tolist()).encode())
                for collection in ax.collections:
                    h.update(repr(np.asarray(collection.get_offsets()).tolist()).encode())
                for patch in ax.patches:
                    if hasattr(patch,'get_xy'): h.update(repr(np.asarray(patch.get_xy()).tolist()).encode())
                    if hasattr(patch,'get_height'): h.update(repr((patch.get_width(),patch.get_height())).encode())
            return h.hexdigest()
        data_hash=signature()
        for language in self.scope['figure_languages']:
            localized=[]
            for axis,formatter in original_formatters:
                axis.set_major_formatter(formatter)
                tick_labels=[formatter(value,position) for position,value in enumerate(axis.get_majorticklocs())]
                if any(localize(label,language)!=label for label in tick_labels):
                    axis.set_major_formatter(FuncFormatter(lambda value,position,f=formatter,lang=language:localize(f(value,position),lang)))
            for artist,original in texts:
                label=localize(original,language)
                artist.set_text(label)
                if original.strip(): localized.append({'original':original,'localized':label})
            fig.tight_layout()
            path=self.root/'results/figures/eda'/language/f'{name}.png'
            path.parent.mkdir(parents=True,exist_ok=True)
            assert signature()==data_hash, 'Localization changed plotted observations.'
            fig.savefig(path,dpi=self.scope['figure_dpi'],bbox_inches='tight',metadata={'Language':language,'LogicalFigure':name,'DataFingerprint':data_hash})
            localized=[{'localized':artist.get_text()} for artist in fig.findobj(match=Text) if artist.get_text().strip()]
            display(Markdown(f'**{name} — '+('Bahasa Indonesia' if language=='id' else 'English')+'**'))
            display(fig)
            self.figures.append({'logical_figure':name,'language':language,'file':str(path.relative_to(self.root)).replace('\\','/'),
                                 'plotted_data_sha256':data_hash,'interpretation':interpretation,'dpi':self.scope['figure_dpi']})
            self.visual_texts.append({'figure':name,'language':language,'texts':localized})
        plt.close(fig)
        caption = f'**Interpretasi gambar `{name}`:** {interpretation}'
        display(Markdown(caption))

    def env(self):
        p = self.c['provenance']
        display(pd.DataFrame(p['files']).drop(columns=['official_download_url', 'documentation_url']))
        display(pd.Series(p['libraries'], name='version').to_frame())
        display(Markdown(f"Python `{p['python'].split()[0]}`, OS `{p['os']}`, seed **{self.cfg['seed']}**, diproses `{p['processed_at_utc']}`.\n\nSHA-256 konfigurasi: `{p['config_sha256']}`."))
        self.note('B. Provenance', 'Memastikan asal, integritas, dan lingkungan dapat ditelusuri.',
                  f"Keempat XPT terbaca; total record sumber (bukan orang unik gabungan) {sum(f['rows'] for f in p['files']):,}. Ukuran dan SHA-256 dicatat per file.",
                  'SAS Transport/XPT adalah format distribusi resmi CDC. File dipasok pengguna; tanggal unduhan aslinya tidak diketahui.',
                  'Gunakan hash data, konfigurasi, kode, dan snapshot codebook untuk mengaudit pengulangan.',
                  'Hash lokal memastikan identitas byte pada pengulangan, bukan autentikasi independen terhadap checksum CDC. HEAD Git milik repository induk bisa belum merekam proyek ini.')

    def dictionary(self):
        codebook = json.loads((self.root/'docs/sources/cdc_codebook.json').read_text(encoding='utf-8'))
        mapping = {(x['source_file'], x['variable']): x for x in codebook}
        rows = []
        for source, raw in self.c['raw_training'].items():
            for var in raw.columns:
                meta = mapping.get((source+'.xpt', var))
                if meta is None: raise ValueError(f'Nama variabel belum diverifikasi CDC: {source}/{var}')
                role, status, risk, reason = 'Excluded feature', 'excluded', 'not assessed for prediction', 'Di luar himpunan prediktor utama yang ditetapkan; tidak dipilih dari hasil korelasi.'
                if var in self.features:
                    role, status, risk, reason = 'Safe predictor', 'feature', 'biological association; no direct label formula', CONTEXT.get(var, 'Jenis kelamin diperlukan untuk konteks fisiologi; subgroup audit tetap diperlukan.')
                elif var in ['LBXHGB', 'LBXFER', 'LBDFERSI', 'LBXHSCRP']:
                    role, status, risk, reason = 'Label component', 'label component', 'direct label leakage', 'Digunakan untuk definisi/audit target; tidak masuk matriks fitur. LBDFERSI ekuivalen satuan LBXFER.'
                elif var in ['LBXMCHSI', 'LBXMC']:
                    role, status, risk, reason = 'Derived-from-label component', 'excluded', 'mathematical dependence on Hb', 'MCH ≈10×Hb/RBC; MCHC ≈100×Hb/Hct. Dikeluarkan secara apriori.'
                elif var == 'LBXHCT':
                    role, status, risk, reason = 'Potential proxy leakage', 'excluded', 'indirect Hb proxy / mathematical CBC redundancy', 'Hct ≈RBC×MCV/10; dikeluarkan konservatif. Bukan bukti bahwa seluruh korelasi CBC adalah leakage.'
                elif var in ['SEQN', 'WTMEC2YR', 'WTINT2YR', 'SDMVSTRA', 'SDMVPSU', 'SDDSRVYR']:
                    role, status, risk, reason = 'Metadata only', 'metadata', 'identifier/design leakage if used as predictor', 'Linkage, siklus, provenance, atau desain survei; analisis ini tidak mengestimasi prevalensi nasional.'
                elif var in ['RIDEXPRG', 'RIDSTATR', 'RIDRETH3']:
                    role, status, risk, reason = 'Metadata only', 'audit-only', 'selection/demographic proxy', 'Audit eligibility atau subgroup; tidak digunakan sebagai prediktor.'
                codes = meta['official_codes_or_released_range']
                unit = UNITS.get(var)
                if unit is None:
                    label = meta['label']
                    unit = label.rsplit('(', 1)[-1].rstrip(')') if '(' in label else 'tidak dinyatakan terpisah; lihat kode CDC'
                categorical = var in ['RIAGENDR', 'RIDEXPRG', 'RIDSTATR', 'RIDRETH1', 'RIDRETH3', 'LBDHRPLC', 'SDDSRVYR'] or (codes and not any('Range of Values' == x['description'] for x in codes) and var != 'SEQN')
                rows.append({'variable': var, 'readable_name': meta['label'], 'source_file': source+'.xpt', 'clinical_description': meta['description'],
                             'unit': unit, 'dtype': str(raw[var].dtype), 'variable_kind': 'categorical' if categorical else 'numeric',
                             'official_codes_or_released_range': json.dumps(codes, ensure_ascii=False),
                             'range_interpretation': 'CDC released values/codes; NOT biological reference interval or instrument analytic range',
                             'official_target': ' '.join(meta['target'].split()), 'research_role': role, 'usage_status': status,
                             'leakage_risk': risk, 'inclusion_exclusion_reason': reason, 'documentation': meta['documentation']})
                rows[-1]['variable_group'] = ('Predictor candidate' if var in self.features and var not in ['RIDAGEYR','RIAGENDR'] else
                                               'Demographic variable' if var in ['RIDAGEYR','RIAGENDR','RIDRETH3'] else
                                               'Label component' if status=='label component' else
                                               'Clinical audit variable' if status=='audit-only' else 'Metadata' if status=='metadata' else 'Excluded variable')
        self.dictionary_df = self.table(pd.DataFrame(rows), 'data_dictionary', limit=25)
        self.rationale = self.dictionary_df.drop_duplicates('variable')[['variable', 'research_role', 'usage_status', 'leakage_risk', 'inclusion_exclusion_reason']]
        self.table(self.rationale, 'feature_selection_rationale', limit=25)
        self.note('C. Kamus data dan konteks klinis', 'Memverifikasi setiap kolom terhadap codebook CDC.',
                  f"Seluruh {len(rows)} pasangan sumber–variabel memiliki dokumentasi; {len(self.features)} prediktor mentah dipertahankan.",
                  'LBXFER ng/mL dan LBDFERSI µg/L secara numerik ekuivalen. Unit CRP adalah mg/L, bukan mg/dL. Rentang codebook merupakan rentang rilis, bukan rentang normal klinis.',
                  'Hb/ferritin/CRP hanya untuk label/audit; MCH, MCHC, dan hematokrit dikeluarkan sebelum melihat hubungan dengan target.',
                  'RIDEXPRG publik hanya perempuan 20–44; variabel ini tidak dapat memastikan nonkehamilan semua umur. Sex sesuai pengodean sumber, bukan inferensi identitas gender.')

    def raw_audit(self):
        self.table(self.c['source_audit'], 'raw_source_audit')
        rows = []
        for source, d in self.c['raw_training'].items():
            schema = self.dictionary_df.loc[self.dictionary_df.source_file.eq(source+'.xpt')].set_index('variable')
            summary = d.describe().T.reset_index(names='variable')
            summary['source'] = source
            summary['missing_n'] = summary.variable.map(d.isna().sum())
            summary['missing_pct'] = summary.variable.map(d.isna().mean()*100)
            summary['constant_training'] = summary.variable.map(d.nunique(dropna=True).le(1))
            summary['dtype'] = summary.variable.map(d.dtypes.astype(str))
            summary['used_primary'] = summary.variable.isin(self.features+self.audit_vars)
            summary['validity'] = 'Inspect official codes; no empirical extreme automatically discarded'
            rows.append(summary)
            self.table(summary, f'raw_training_profile_{source}', limit=24)
            self.note(f'D. Inspeksi {source}', 'Memeriksa struktur sumber dan profil numerik yang diizinkan.',
                      f"Sumber memiliki {int(self.c['source_audit'].set_index('source').loc[source,'rows']):,} record; {len(d):,} terhubung ke training. Pada record training terdapat {int(d.isna().sum().sum()):,} sel missing dan {int(d.nunique().le(1).sum())} kolom konstan.",
                      'ID unik diverifikasi sebelum merge. Kolom konstan seperti siklus dalam satu rilis wajar sebagai metadata.',
                      'Statistik minimum–maksimum, mean, kuartil, dan kolom tidak dipakai tersimpan per sumber untuk training saja.',
                      'Audit awal seluruh file dibatasi integritas/availability. Statistik nilai mentah seluruh sumber sengaja tidak ditampilkan karena akan membuka test sebelum waktunya; statistik lengkap di sini hanya peserta training.')
        pd.concat(rows).to_csv(self.out/'raw_training_profiles.csv', index=False)

    def integration(self):
        self.table(self.c['matching'], 'participant_matching')
        counts = self.c['source_audit'].set_index('source').rows.reindex(FILES)
        availability=[]
        schema=pd.read_csv(self.out/'raw_schema_availability.csv')
        for source,result in [('CBC_J','LBXHGB'),('FERTIN_J','LBXFER'),('HSCRP_J','LBXHSCRP')]:
            missing_in_source=int(schema.loc[schema.source.eq(source)&schema.variable.eq(result),'missing_n'].iloc[0])
            availability.append({'source':source,'DEMO_n':int(counts.DEMO_J),'source_IDs':int(counts[source]),
                                 'participants_without_source_ID':int(counts.DEMO_J-counts[source]),
                                 'result_variable':result,'missing_result_within_source':missing_in_source,
                                 'participants_without_result_total':int(counts.DEMO_J-counts[source])+missing_in_source})
        self.table(pd.DataFrame(availability),'source_availability_report')
        both = int(self.c['matching'].iloc[-1].participants)
        fig, ax = plt.subplots(figsize=(9, 4))
        counts.plot.bar(ax=ax, color=['#556b7b', '#3574a6', '#b7803c', '#7d6c9c'])
        ax.set(title='Peserta unik pada sumber NHANES 2017–2018', xlabel='Sumber pemeriksaan', ylabel='Jumlah peserta')
        for i, v in enumerate(counts): ax.text(i, v+60, f'{v:,}', ha='center')
        self.fig(fig, 'source_participant_counts', f'Jumlah sumber berbeda; irisan keempat sumber {both:,} ID. Kehadiran ID tidak menjamin biomarker terukur.')
        fig, ax = plt.subplots(figsize=(12, 3.5)); ax.axis('off')
        boxes = [(0.10, 'DEMO\n'+f'{counts.DEMO_J:,} ID'), (.35, 'CBC + Ferritin + CRP\nleft join pada SEQN'), (.62, f'Irisan 4 sumber\n{both:,} ID'), (.87, f'Cohort eligible\n{self.c["attrition"].iloc[-1].remaining:,} ID')]
        for x, text in boxes: ax.text(x,.5,text,ha='center',va='center',bbox={'boxstyle':'round,pad=.65','fc':'#eef3f7','ec':'#69869d'},transform=ax.transAxes)
        for x1,x2 in [(.18,.24),(.47,.52),(.72,.78)]: ax.annotate('',xy=(x2,.5),xytext=(x1,.5),xycoords='axes fraction',arrowprops={'arrowstyle':'->'})
        ax.set_title('Alur integrasi sumber dan seleksi cohort (bukan diagram kausal)')
        self.fig(fig, 'participant_merge_flow', 'Left join mempertahankan denominator DEMO untuk menghitung kehilangan; eligibility biomarker diterapkan setelah pencocokan satu-ke-satu.')
        self.note('E. Integrasi peserta', 'Membedakan kecocokan ID dari kelengkapan pemeriksaan.',
                  f"Left join mempertahankan {counts.DEMO_J:,} peserta; inner join empat sumber akan mempertahankan {both:,} ID sebelum pemeriksaan nilai biomarker.",
                  'Left join dipilih untuk audit kehilangan dengan denominator jelas, bukan untuk memperbesar cohort analitis.',
                  'validate="one_to_one", ID integer unik, dan pemeriksaan jumlah record mencegah penggandaan peserta.',
                  'Pola ketidaktersediaan dapat berasal dari desain usia, ketidakhadiran MEC, volume spesimen, atau sebab yang tidak direkam.')

    def cohort(self):
        a = self.table(self.c['attrition'], 'cohort_attrition')
        self.table(self.c['availability_audit'], 'eligibility_missingness_audit', limit=40)
        self.table(self.c['pregnancy_audit'], 'pregnancy_status_audit')
        self.table(self.c['cohort_class_audit'], 'cohort_label_distribution')
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        y = np.arange(len(a))
        axes[0].barh(y, a.remaining, color='#3574a6'); axes[0].set_yticks(y, a.stage); axes[0].invert_yaxis()
        axes[0].set(xlabel='Peserta tersisa', title='Attrition berurutan: denominator tahap sebelumnya')
        for i,v in enumerate(a.remaining): axes[0].text(v+35, i, f'{v:,}', va='center', fontsize=9)
        axes[0].set_xlim(0, a.remaining.max()*1.16)
        axes[1].barh(y, a.excluded, color='#b7803c'); axes[1].set_yticks(y, a.stage); axes[1].invert_yaxis()
        axes[1].set(xlabel='Peserta dikeluarkan pada tahap ini', title='Kehilangan peserta: alasan saling eksklusif')
        for i,v in enumerate(a.excluded): axes[1].text(v+35,i,f'{v:,}',va='center',fontsize=9)
        axes[1].set_xlim(0,max(a.excluded)*1.15)
        self.fig(fig, 'cohort_attrition', f'Dari {a.iloc[0].remaining:,} peserta DEMO tersisa {a.iloc[-1].remaining:,}; persentase per tahap tersedia pada tabel. Alasan berurutan tidak sama dengan total missing tiap biomarker.')
        train, exc = self.train, self.c['excluded']
        comparison = []
        for name,d in [('included_training_only',train), ('excluded_ineligible',exc)]:
            comparison.append({'group':name,'n':len(d),'age_mean':d.RIDAGEYR.mean(),'age_median':d.RIDAGEYR.median(),
                               'female_pct':d.RIAGENDR.eq(2).mean()*100,'Hb_missing_pct':d.LBXHGB.isna().mean()*100,
                               'ferritin_missing_pct':d.LBXFER.isna().mean()*100,'CRP_missing_pct':d.LBXHSCRP.isna().mean()*100})
        self.table(pd.DataFrame(comparison),'selection_bias_comparison')
        # Same-age excluded comparator helps separate intentional age restriction.
        same_age = exc.loc[exc.RIDAGEYR.between(self.cfg['age_min'], self.cfg['age_max'])]
        self.table(pd.DataFrame([{'group':'included_training','n':len(train),'age_mean':train.RIDAGEYR.mean(),'female_pct':train.RIAGENDR.eq(2).mean()*100},
                                 {'group':'excluded_same_age','n':len(same_age),'age_mean':same_age.RIDAGEYR.mean(),'female_pct':same_age.RIAGENDR.eq(2).mean()*100}]), 'selection_bias_same_age')
        self.note('F. Audit Cohort A sebagai dataset utama', 'Memeriksa kriteria yang telah diotorisasi tanpa mengoptimalkan keseimbangan kelas.',
                  f"Cohort A {a.iloc[-1].remaining:,}/{a.iloc[0].remaining:,} ({a.iloc[-1].remaining/a.iloc[0].remaining:.2%}). Distribusi kelas agregat Cohort A dan missingness mentah ditampilkan terpisah dari attrition berurutan. Laki-laki included training {int(train.RIAGENDR.eq(1).sum()):,}; RIDEXPRG kosong pada laki-laki tidak menjadi alasan eksklusi.",
                  'Pembatasan simetris usia 20–44 menjaga kesempatan observasi status kehamilan pada perempuan dan membatasi generalisasi ke usia lain. Eksklusi biomarker lengkap dapat menyeleksi peserta yang lebih mudah diperiksa.',
                  'Kandidat split dan client dibuat untuk audit kelayakan. Persetujuan protokol final masih menunggu tinjauan hasil ini; tidak ada pelatihan FL.',
                  'Komparator included menggunakan training saja agar held-out tetap tersegel; perbedaan deskriptif bukan estimasi kausal bias. Bobot survei tidak menghapus bias seleksi ini secara otomatis.')

    def label(self):
        examples = pd.DataFrame([
            [30,1,np.nan,12.9,14.9,5.,1], [30,1,np.nan,13.,14.,1.,0], [30,2,2,11.9,15.,5.,0],
            [30,2,2,11.9,69.9,5.1,1], [30,2,2,11.9,70.,5.1,0], [30,2,2,12.,14.,1.,0],
            [30,2,2,11.,np.nan,1.,None], [30,2,2,11.,10.,np.nan,None], [30,2,np.nan,11.,10.,1.,None],
            [30,2,1,10.,10.,1.,None], [30,1,np.nan,np.nan,10.,1.,None], [30,1,np.nan,14.,np.nan,1.,None],
        ], columns=['RIDAGEYR','RIAGENDR','RIDEXPRG','LBXHGB','LBXFER','LBXHSCRP','expected_IDA'])
        result = label_components(examples, self.cfg)
        expected = pd.Series(examples.expected_IDA, dtype='Int64')
        assert result.IDA.equals(expected)
        self.table(result, 'label_truth_table')
        d = self.train
        audit = d[['SEQN','RIDAGEYR','RIAGENDR','RIDEXPRG','LBXHGB','LBXFER','LBXHSCRP','hb_cutoff','ferritin_cutoff','inflamed','anemia','iron_deficient','IDA']].copy()
        assert d.loc[d.IDA.eq(1),'anemia'].all() and d.loc[d.IDA.eq(1),'iron_deficient'].all()
        audit.to_csv(self.out/'clinical_label_audit.csv',index=False)
        self.note('G. Definisi operasional target', 'Membentuk laboratory-defined IDA yang dapat diaudit.',
                  f"Pada training terdapat {int(d.anemia.sum())} peserta dengan komponen anemia, {int(d.iron_deficient.sum())} dengan ferritin di bawah ambang kondisional, dan {int(d.IDA.sum())} dengan keduanya. Semua {len(examples)} contoh logika batas lulus assertions; contoh tersebut bukan record NHANES.",
                  'Label 1 memerlukan anemia DAN defisiensi besi; label 0 berarti tidak memenuhi gabungan pada biomarker lengkap. Label 0 dapat mencakup anemia non-IDA dan defisiensi besi tanpa anemia.',
                  'Hb <13 g/dL pada laki-laki, <12 g/dL pada perempuan; ferritin <15 µg/L bila CRP ≤5 mg/L, <70 µg/L bila CRP >5 mg/L. Ketidaksamaan strict < dan > dipertahankan pada batas.',
                  'WHO 2020 ambang ferritin inflamasi bersifat rekomendasi kondisional dengan kepastian bukti rendah. CRP tanpa AGP dapat melewatkan inflamasi; tidak ada koreksi Hb untuk merokok/ketinggian karena empat file tidak memuat informasi memadai. Label ini bukan diagnosis etiologis definitif atau penerapan lengkap seluruh penyesuaian WHO.')

    def split(self):
        doc = self.c['splits']; groups = doc['splits']
        all_ids = set.union(*(set(x['SEQN']) for x in groups.values()))
        assert len(all_ids) == sum(len(x['SEQN']) for x in groups.values())
        rows = [{'split':name,'n':len(info['SEQN']),'pct':len(info['SEQN'])/len(all_ids)*100,
                 'ID_sha256':stable_hash(info['SEQN']), 'value_exploration':'training only' if name=='training' else 'sealed'} for name,info in groups.items()]
        self.table(pd.DataFrame(rows),'split_integrity')
        self.note('H. Split kandidat dan segel test', 'Menjaga independensi evaluasi saat protokol diuji kelayakannya.',
                  ' / '.join(f"{name}: {len(info['SEQN']):,}" for name,info in groups.items())+'; overlap ID=0 dan seluruh posisi cohort tercakup.',
                  'Split dua tahap menggunakan stratifikasi dan seed yang sama; pembulatan ukuran bilangan bulat membuat persentase mendekati 72/8/20.',
                  'Seluruh EDA nilai, uji statistik, korelasi, dan pemilihan preprocessing memakai training. Kandidat split disimpan dengan lock reproducibility dan tidak dibuat ulang oleh Notebook 02.',
                  'Segel adalah disiplin prosedural, bukan enkripsi. Distribusi kelas agregat cohort hanya dilaporkan untuk audit kelayakan sebelum finalisasi; ukuran kelas test tidak ditampilkan. Test tidak ditransformasi atau dianalisis nilainya. Cohort A telah disetujui; protokol eksperimen lanjutan belum disetujui.')

    def missing(self):
        d = self.train; cols = self.features+self.audit_vars
        m = d[cols].isna()
        report = pd.DataFrame({'feature':cols,'missing_n':m.sum().to_numpy(),'missing_pct':m.mean().to_numpy()*100,'observed_n':(~m).sum().to_numpy()})
        self.table(report,'missing_values_report')
        patterns = m.astype(int).astype(str).agg(''.join,axis=1).value_counts().rename_axis('missing_pattern_in_feature_order').reset_index(name='n')
        patterns['column_order'] = ','.join(cols)
        self.table(patterns,'missingness_patterns')
        grouped=[]
        for key, values in [('sex',d.RIAGENDR.map({1:'male',2:'female'})),('label',d.IDA.astype(str)),('age_group',pd.cut(d.RIDAGEYR,[19,29,39,44],labels=['20–29','30–39','40–44']))]:
            for group, idx in values.groupby(values,observed=True).groups.items():
                for col in cols: grouped.append({'grouping':key,'group':str(group),'feature':col,'n':len(idx),'missing_pct':d.loc[idx,col].isna().mean()*100})
        bygroup = self.table(pd.DataFrame(grouped),'missingness_by_subgroup',limit=15)
        fig, axes=plt.subplots(2,2,figsize=(14,9))
        sns.barplot(data=report,x='feature',y='missing_pct',ax=axes[0,0],color='#3574a6'); axes[0,0].tick_params(axis='x',rotation=60)
        axes[0,0].set(title=f'Missing per variabel — training n={len(d):,}',xlabel='Variabel',ylabel='Missing (%)',ylim=(0,max(1,report.missing_pct.max()*1.1)))
        sns.heatmap(m.astype(int),ax=axes[0,1],cmap=['#eef3f7','#c65145'],cbar=False,yticklabels=False)
        axes[0,1].set(title='Matriks missingness training (1=missing)',xlabel='Variabel',ylabel='Record training (urutan disimpan)')
        pivot=bygroup.query("grouping=='sex'").pivot(index='feature',columns='group',values='missing_pct')
        pivot.plot.bar(ax=axes[1,0],color=['#3574a6','#b7803c']); axes[1,0].set(title='Missingness menurut sex — training',xlabel='Variabel',ylabel='Missing (%)',ylim=(0,max(1,pivot.max().max()*1.1))); axes[1,0].tick_params(axis='x',rotation=60)
        complete=int((~m.any(axis=1)).sum()); axes[1,1].bar(['Complete case','Ada missing'],[complete,len(d)-complete],color=['#3574a6','#c65145'])
        axes[1,1].set(title='Kelengkapan training: prediktor + biomarker label',xlabel='Status kelengkapan',ylabel='Jumlah peserta')
        self.fig(fig,'missingness_training',f'Terdapat {int(m.sum().sum()):,} sel missing pada {len(cols)} variabel; {complete:,}/{len(d):,} peserta complete-case. Kelengkapan setelah seleksi tidak menunjukkan data mentah bebas missingness.')
        avail=self.c['eligibility_availability'].copy()
        avail['age_group']=pd.cut(avail.RIDAGEYR,[-1,0,5,11,19,44,65,80],labels=['<1','1–5','6–11','12–19','20–44','45–65','66+'])
        structural=avail.groupby('age_group',observed=True).agg(n=('LBXFER','size'),ferritin_observed=('LBXFER','count'),pregnancy_observed=('RIDEXPRG','count'))
        structural['ferritin_available_pct']=structural.ferritin_observed/structural.n*100
        self.table(structural.reset_index(),'structural_availability_by_age')
        fig,ax=plt.subplots(figsize=(9,4)); structural.ferritin_available_pct.plot.bar(ax=ax,color='#b7803c')
        ax.set(title='Ketersediaan ferritin per cakupan usia — audit desain sumber',xlabel='Kelompok usia (tahun)',ylabel='Hasil ferritin tersedia (%)',ylim=(0,100))
        self.fig(fig,'structural_ferritin_availability','Usia 6–11 tidak eligible pemeriksaan ferritin menurut CDC; kekosongan pada kelompok ini merupakan structural missingness. Pada usia eligible, sebab missing individual tidak dapat dipastikan dari empat file.')
        self.note('I. Mekanisme missingness', 'Memisahkan missing struktural dari kehilangan pada usia eligible.',
                  f"Training: {m.any(axis=1).sum():,} peserta dengan missing; {complete:,} complete-case. Tabel sumber dan subgroup disimpan.",
                  'Ketiadaan karena desain (ferritin usia 6–11; RIDEXPRG laki-laki/di luar 20–44) teridentifikasi. RIDSTATR dapat mengidentifikasi tidak ikut MEC. Kekurangan spesimen, kualitas pengukuran, dan sebab lain tidak bisa dibedakan per orang tanpa data tambahan.',
                  'Tidak ada imputasi label maupun fitur dalam EDA. Strategi untuk Notebook02 hanya direkomendasikan, tidak di-fit; monitoring/test tidak menentukan pilihan. Ketiadaan missing fitur setelah seleksi tidak membenarkan asumsi MCAR.',
                  'Analisis complete-case biomarker dapat menimbulkan selection bias; pattern descriptif tidak membuktikan MAR/MNAR/MCAR.')

    def describe(self):
        rows=[]
        for f in self.numeric+self.audit_vars:
            x=self.train[f].dropna(); q=x.quantile([.05,.25,.5,.75,.95])
            rows.append({'feature':f,'unit':UNITS.get(f,''),'count':len(x),'mean':x.mean(),'median':x.median(),'std':x.std(),'variance':x.var(),
                         'min':x.min(),'max':x.max(),'Q1':q.loc[.25],'Q3':q.loc[.75],'IQR':q.loc[.75]-q.loc[.25],'P5':q.loc[.05],'P95':q.loc[.95],
                         'skewness':x.skew(),'excess_kurtosis':x.kurt(),'zeros':int(x.eq(0).sum()),'missing_pct':self.train[f].isna().mean()*100,
                         'role':'label/audit only' if f in self.audit_vars else 'predictor'})
        self.summary=self.table(pd.DataFrame(rows),'feature_summary')
        for _,r in self.summary.iterrows():
            shape='miring ke kanan' if r.skewness>1 else ('miring ke kiri' if r.skewness < -1 else 'skewness relatif kecil (|skew| ≤1; bukan bukti normalitas)')
            self.note(f'J. Ringkasan {r.feature}', 'Mengukur pusat, sebaran, dan ekor distribusi.',
                      f"n={r['count']:,}, mean={r['mean']:.3f}, median={r['median']:.3f}, SD={r['std']:.3f}, IQR={r['IQR']:.3f} {r.unit}; skewness={r.skewness:.3f}, excess kurtosis={r.excess_kurtosis:.3f}.",
                      f'{shape}. '+CONTEXT[r.feature],
                  'Scaling dan imputasi hanya dibahas sebagai opsi Notebook 02; tidak ada fitting atau imputasi dalam EDA. Bentuk distribusi dicatat tanpa mengganti protokol diam-diam.',
                      'Statistik tidak berbobot dari training; histogram/kemencengan tidak cukup untuk membuktikan normalitas atau rentang klinis normal.')

    def distributions(self):
        for f in self.numeric+self.audit_vars:
            x=self.train[f].dropna(); unit=UNITS.get(f,''); r=self.summary.set_index('feature').loc[f]
            fig,axes=plt.subplots(2,3,figsize=(15,7.7))
            sns.histplot(x,kde=x.nunique()>2,ax=axes[0,0],color='#3574a6'); axes[0,0].set(xlabel=f'{f} ({unit})',ylabel='Jumlah peserta',title=f'Histogram + KDE (n={len(x):,})')
            sns.boxplot(x=x,ax=axes[0,1],color='#a9c3d6'); axes[0,1].set(xlabel=f'{f} ({unit})',ylabel='Training',title='Boxplot; titik ekstrem dipertahankan')
            sns.violinplot(x=x,ax=axes[0,2],color='#c7d9e5',cut=0); axes[0,2].set(xlabel=f'{f} ({unit})',ylabel='Training',title='Violin: estimasi kepadatan')
            sns.ecdfplot(x=x,ax=axes[1,0],color='#3574a6'); axes[1,0].set(xlabel=f'{f} ({unit})',ylabel='Proporsi kumulatif',title='ECDF empiris')
            if len(x)>2 and x.std()>0:
                stats.probplot(x,dist='norm',plot=axes[1,1]); axes[1,1].set(title='Q–Q normal: pemeriksaan visual',xlabel='Kuantil teoretis normal',ylabel=f'Nilai terurut ({unit})')
            else: axes[1,1].text(.1,.5,'Q–Q tidak terdefinisi: variasi tidak cukup',transform=axes[1,1].transAxes)
            if r.skewness>1 and x.gt(0).all():
                sns.histplot(np.log10(x),ax=axes[1,2],color='#b7803c'); axes[1,2].set(xlabel=f'log10({f} / 1 {unit})',ylabel='Jumlah peserta',title='Tampilan log10; bukan transformasi model')
            else:
                sns.histplot(x,bins='fd',ax=axes[1,2],color='#b7803c'); axes[1,2].set(xlabel=f'{f} ({unit})',ylabel='Jumlah peserta',title='Sensitivitas tampilan: bins Freedman–Diaconis')
            fig.suptitle(f'Distribusi {f} — '+('audit label' if f in self.audit_vars else 'prediktor')+' — training',y=1.02)
            self.fig(fig,f'distribution_{f}',f'Median {x.median():.3f}, P5–P95 {r.P5:.3f}–{r.P95:.3f} {unit}; skewness {r.skewness:.3f}. {CONTEXT[f]} Scaling tidak memaksa normalitas; tampilan log hanya membantu melihat ekor. Pola deskriptif ini tidak menetapkan diagnosis atau kausalitas.')

    def target(self):
        counts=self.train.IDA.value_counts().reindex([0,1],fill_value=0)
        table=counts.rename_axis('IDA').reset_index(name='n'); table['pct']=table.n/len(self.train)*100
        self.target_table=self.table(table,'training_class_distribution')
        minority,majority=int(counts.min()),int(counts.max())
        self.imbalance={'positive_n':int(counts[1]),'negative_n':int(counts[0]),'positive_ratio':counts[1]/counts.sum(),
                        'minority_to_majority':minority/majority if majority else None, 'majority_to_minority':majority/minority if minority else None}
        save_json(self.out/'class_imbalance.json',self.imbalance)
        fig,axes=plt.subplots(1,2,figsize=(11,4)); labels=['non-IDA','IDA']
        axes[0].bar(labels,counts,color=list(COLORS.values())); axes[0].set(title=f'Jumlah kelas — training n={len(self.train):,}',xlabel='Label operasional',ylabel='Jumlah peserta')
        axes[1].bar(labels,counts/counts.sum()*100,color=list(COLORS.values())); axes[1].set(title='Proporsi sampel analitis training',xlabel='Label operasional',ylabel='Proporsi (%)',ylim=(0,100))
        self.fig(fig,'training_class_imbalance',f'IDA {counts[1]:,}/{len(self.train):,} ({counts[1]/len(self.train):.2%}); rasio mayoritas/minoritas {majority/minority:.2f} bila minoritas ada. Ini bukan prevalensi nasional.')
        self.note('L. Ketidakseimbangan kelas', 'Mengukur ketidakseimbangan sebelum eksperimen.',
                  f"Non-IDA={counts[0]:,}; IDA={counts[1]:,}; minoritas/mayoritas={minority/majority:.4f}; mayoritas/minoritas={majority/minority:.2f}.",
                  'Accuracy dapat tinggi hanya dengan kelas mayoritas. Precision bergantung pada false positive dan proporsi positif; Recall menilai kasus positif terdeteksi; F1 menyeimbangkan Precision/Recall pada threshold tertentu. ROC-AUC tidak memerlukan threshold tetapi dapat menyamarkan banyak false positive pada kondisi jarang.',
                  'Laporkan confusion matrix, PR-AUC, Recall, Precision, F1, ROC-AUC, balanced accuracy, dan dukungan kelas. Oversampling/class weight tidak diterapkan dalam EDA; aturan eksperimen harus konsisten antarmetode.',
                  'Sedikit positif dapat membuat metrik client dan monitoring tidak stabil; tanpa kedua kelas ROC-AUC tidak terdefinisi. Tidak ada klaim performa model sebelum pelatihan.')

    def scarcity(self):
        d=self.train; trace=self.c['target_trace']
        self.table(trace,'cohort_target_trace')
        counts=d.groupby('RIAGENDR').IDA.agg(n='size',IDA='sum').reindex([1,2])
        counts['non_IDA']=counts.n-counts.IDA
        counts['positive_pct']=counts.IDA/counts.n*100
        self.table(counts.reset_index(),'minority_support_by_sex')
        fig,axes=plt.subplots(1,3,figsize=(17,5))
        axes[0].bar(['Laki-laki','Perempuan'],counts.IDA,color='#c65145')
        axes[0].set(title='IDA per jenis kelamin — training',xlabel='Sex',ylabel='Kasus positif asli')
        for i,v in enumerate(counts.IDA): axes[0].text(i,v+.4,str(int(v)),ha='center')
        x=np.arange(len(trace)); axes[1].plot(x,trace.known_IDA_remaining,marker='o',color='#c65145')
        axes[1].set_xticks(x,range(len(trace)))
        axes[1].set(title='Kasus IDA diketahui per tahap',xlabel='Tahap seleksi (nomor baris tabel)',ylabel='Jumlah peserta',ylim=(0,max(trace.known_IDA_remaining)*1.2))
        axes[2].bar(x,trace.unresolved_within_label_scope,color='#b7803c')
        axes[2].set(title='Status IDA belum dapat ditentukan',xlabel='Tahap seleksi (nomor baris tabel)',ylabel='Peserta dengan biomarker tidak lengkap')
        self.fig(fig,'minority_sample_scarcity',f'Training memiliki {int(d.IDA.sum())} IDA: laki-laki {int(counts.loc[1,"IDA"])}, perempuan {int(counts.loc[2,"IDA"])}. Garis kasus diketahui hanya memakai definisi cohort kandidat, bukan estimasi kasus pada kelompok yang tidak terklasifikasi. Banyaknya IDA pada peserta dengan biomarker hilang tetap tidak diketahui; tidak boleh dihitung nol.')
        self.note('L2. Minority sample scarcity dan jejak seleksi', 'Membedakan ketimpangan proporsi dari sedikitnya pasien positif asli.',
                  f"Training mempunyai {int(d.IDA.sum())} positif dari {len(d)}; laki-laki {int(counts.loc[1,'IDA'])}/{int(counts.loc[1,'n'])}, perempuan {int(counts.loc[2,'IDA'])}/{int(counts.loc[2,'n'])}. Audit sumber awal memiliki {int(trace.iloc[0].unresolved_within_label_scope)} peserta dalam cakupan usia/sex/nonkehamilan yang labelnya tidak dapat ditentukan.",
                  'Class imbalance adalah ketimpangan proporsi. Minority scarcity adalah keterbatasan jumlah observasi positif independen; sampling ulang/weighting tidak menambah pasien asli. Jejak known-IDAs tidak mengidentifikasi IDA yang mungkin tersembunyi di antara pemeriksaan tidak lengkap.',
                  'Usia20–44, nonkehamilan terdokumentasi, kelengkapan biomarker, dan definisi Hb+ferritin membatasi jumlah yang dapat dilabeli. Tabel menunjukkan dampak seleksi secara transparan tanpa melabeli peserta di luar cakupan atau mengubah cut-off.',
                  'Tidak dapat menghitung berapa kasus IDA sebenarnya hilang akibat missing Hb/ferritin/CRP atau eksklusi kehamilan/usia tanpa data dan kriteria tambahan. Perluasan cohort/siklus hanya opsi studi terpisah yang memerlukan harmonisasi dan persetujuan, bukan perubahan EDA ini.')

    def demographic(self):
        d=self.train.copy(); d['sex']=d.RIAGENDR.map({1:'Laki-laki',2:'Perempuan'})
        d['age_group']=pd.cut(d.RIDAGEYR,[19,29,39,44],labels=['20–29','30–39','40–44'])
        results=[]
        for col in ['sex','age_group','RIDRETH3']:
            if col not in d: continue
            t=d.groupby(col,observed=True).IDA.agg(n='size',IDA='sum').reset_index(); t['non_IDA']=t.n-t.IDA; t['positive_pct']=t.IDA/t.n*100
            t['small_group_warning']=t.n.lt(30)|t.IDA.lt(5)
            self.table(t,f'subgroup_{col}'); results.append((col,t))
        fig,axes=plt.subplots(2,3,figsize=(16,8))
        sns.histplot(data=d,x='RIDAGEYR',hue='IDA',palette=COLORS,multiple='stack',bins=25,ax=axes[0,0]); axes[0,0].set(title='Usia menurut label — training',xlabel='Usia (tahun)',ylabel='Jumlah peserta')
        sns.countplot(data=d,x='age_group',hue='IDA',palette=COLORS,ax=axes[0,1]); axes[0,1].set(title='Dukungan kelas menurut usia',xlabel='Kelompok usia (tahun)',ylabel='Jumlah peserta')
        sns.boxplot(data=d,x='IDA',y='RIDAGEYR',hue='IDA',palette=COLORS,legend=False,ax=axes[0,2]); axes[0,2].set(title='Usia menurut label',xlabel='Label (0=non-IDA; 1=IDA)',ylabel='Usia (tahun)')
        for ax,(col,t) in zip(axes[1,:2],results[:2]):
            ax.bar(t[col].astype(str),t.positive_pct,color='#c65145'); ax.set(title=f'Proporsi IDA menurut {col}',xlabel='Subgroup',ylabel='IDA dalam subgroup (%)',ylim=(0,max(10,t.positive_pct.max()*1.2)))
            for i,row in t.iterrows(): ax.text(i,row.positive_pct+.3,f'n={int(row.n)}; +={int(row.IDA)}',ha='center',fontsize=9)
        d.groupby('sex').size().plot.bar(ax=axes[1,2],color=['#3574a6','#b7803c'],rot=0); axes[1,2].set(title='Komposisi sex — training',xlabel='Sex sumber',ylabel='Jumlah peserta')
        self.fig(fig,'demographic_subgroups',f'Usia training median {d.RIDAGEYR.median():.1f} tahun; perempuan {d.RIAGENDR.eq(2).sum():,}/{len(d):,}. Grafik proporsi menyertakan denominator dan jumlah positif; subgroup kecil ditandai pada tabel.')
        self.note('M. Demografi dan subgroup', 'Menilai komposisi analitis dan dukungan data tiap subgroup.',
                  f"Rentang usia training {d.RIDAGEYR.min():.0f}–{d.RIDAGEYR.max():.0f}; laki-laki {d.RIAGENDR.eq(1).sum():,}, perempuan {d.RIAGENDR.eq(2).sum():,}.",
                  'Perbedaan proporsi label dapat berhubungan dengan fisiologi, kriteria Hb berbeda, dan seleksi pemeriksaan; belum merupakan perbedaan kesalahan prediksi.',
                  'Seluruh proporsi adalah sampel analitis tanpa bobot. WTMEC2YR, SDMVSTRA, dan SDMVPSU tersedia sebagai metadata untuk rancangan analisis populasi terpisah yang sesuai.',
                  'EDA tidak mengukur diskriminasi model. NHANES merepresentasikan populasi noninstitusional AS melalui desain kompleks; cohort terbatas ini tidak langsung menggeneralisasi ke populasi Indonesia.')

    def feature_target(self):
        d=self.train
        grouped=d.groupby('IDA')[self.numeric].agg(['count','mean','median','std','min','max'])
        grouped.columns=['__'.join(map(str,c)) for c in grouped.columns]
        self.table(grouped.reset_index(),'feature_target_grouped_summary')
        tests=[]
        for f in self.numeric:
            x=d.loc[d.IDA.eq(1),f].dropna(); y=d.loc[d.IDA.eq(0),f].dropna()
            if len(x) and len(y):
                result=stats.mannwhitneyu(x,y,alternative='two-sided',method='asymptotic')
                effect=2*result.statistic/(len(x)*len(y))-1
                tests.append({'feature':f,'n_IDA':len(x),'n_non_IDA':len(y),'U':result.statistic,'p_value':result.pvalue,
                              'rank_biserial_IDA_minus_non_IDA':effect,'median_IDA':x.median(),'median_non_IDA':y.median()})
            fig,axes=plt.subplots(1,3,figsize=(14,3.8)); unit=UNITS[f]
            sns.boxplot(data=d,x='IDA',y=f,hue='IDA',palette=COLORS,legend=False,ax=axes[0]); axes[0].set(title='Boxplot',xlabel='Label (0=non-IDA; 1=IDA)',ylabel=f'{f} ({unit})')
            sns.violinplot(data=d,x='IDA',y=f,hue='IDA',palette=COLORS,legend=False,cut=0,ax=axes[1]); axes[1].set(title='Violin',xlabel='Label (0=non-IDA; 1=IDA)',ylabel=f'{f} ({unit})')
            if x.nunique()>2 and y.nunique()>2:
                sns.kdeplot(data=d,x=f,hue='IDA',palette=COLORS,common_norm=False,cut=0,ax=axes[2])
            else:
                sns.ecdfplot(data=d,x=f,hue='IDA',palette=COLORS,ax=axes[2])
            axes[2].set(title='Distribusi bersyarat label',xlabel=f'{f} ({unit})',ylabel='Kepadatan / ECDF')
            fig.suptitle(f'{f}: hubungan dengan label — training n={len(d):,}',y=1.04)
            self.fig(fig,f'target_relationship_{f}',f'Median IDA {x.median():.3f} (n={len(x)}), non-IDA {y.median():.3f} {unit} (n={len(y)}). {CONTEXT[f]} Distribusi dapat tumpang tindih; uji perbedaan tidak mengukur kemampuan generalisasi model.')
        tests=pd.DataFrame(tests)
        if len(tests): tests['p_BH_FDR']=stats.false_discovery_control(tests.p_value.to_numpy(),method='bh')
        self.tests=self.table(tests,'feature_target_tests')
        fig,axes=plt.subplots(1,3,figsize=(16,4))
        for ax,(a,b) in zip(axes,[('LBXMCVSI','LBXRDW'),('LBXRBCSI','LBXMCVSI'),('LBXWBCSI','LBXPLTSI')]):
            sns.scatterplot(data=d,x=a,y=b,hue='IDA',palette=COLORS,alpha=.5,s=20,ax=ax)
            ax.set(title=f'{a} vs {b} — training',xlabel=f'{a} ({UNITS[a]})',ylabel=f'{b} ({UNITS[b]})')
        self.fig(fig,'clinical_feature_scatter',f'Titik mewakili {len(d):,} peserta training, warna konsisten untuk label. Hubungan multivariat dapat muncul tanpa pemisahan sempurna atau hubungan kausal.')
        sex_data=d.assign(sex=d.RIAGENDR.map({1:'Laki-laki',2:'Perempuan'}))
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        for ax,f in zip(axes,['LBXRBCSI','LBXMCVSI','LBXRDW']):
            sns.boxplot(data=sex_data,x='sex',y=f,hue='sex',palette={'Laki-laki':'#3574a6','Perempuan':'#b7803c'},legend=False,ax=ax)
            ax.set(title=f'Distribusi CBC menurut sex — {f}',xlabel='Sex',ylabel=f'{f} ({UNITS[f]})')
        self.fig(fig,'cbc_by_sex',f'Perbedaan CBC menurut sex dapat menjadi konteks perbedaan label karena ambang Hb dan komposisi IDA berbeda. Laki-laki n={int(d.RIAGENDR.eq(1).sum())}, perempuan n={int(d.RIAGENDR.eq(2).sum())}; hanya training. Perbandingan tidak membuktikan kausalitas atau fairness prediksi.')
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        for ax,f in zip(axes,['LBXRBCSI','LBXMCVSI','LBXRDW']):
            sns.scatterplot(data=d,x='RIDAGEYR',y=f,hue='IDA',palette=COLORS,alpha=.35,s=16,ax=ax)
            ax.set(title=f'Usia dan parameter hematologi — {f}',xlabel='Usia (tahun)',ylabel=f'{f} ({UNITS[f]})')
        self.fig(fig,'age_hematology_scatter',f'Hubungan usia–CBC diamati pada rentang yang dibatasi20–44 tahun (training n={len(d)}). Variasi dalam rentang ini tidak bisa digeneralisasi ke anak atau usia lanjut dan tidak digunakan untuk memilih fitur.')
        self.note('N. Hubungan fitur–target', 'Mengukur perbedaan distribusi tanpa melatih model.',
                  f"{len(tests)} uji Mann–Whitney dua sisi dihitung dengan n per kelas, rank-biserial effect size (positif=nilai IDA lebih tinggi), dan BH-FDR.",
                  'Mann–Whitney menilai kecenderungan ranking/distribusi; interpretasi sebagai beda median memerlukan bentuk distribusi sebanding. Besaran efek membantu memisahkan signifikansi statistik dari besar perbedaan.',
                  'Hasil bersifat eksploratif, tidak digunakan untuk memilih fitur atau mengganti protokol. Fitur label tidak diuji sebagai calon prediktor.',
                  'Pengujian tidak berbobot dan tidak mengoreksi desain PSU/strata, sehingga p-value bukan inferensi populasi nasional. FDR hanya untuk keluarga uji fitur yang ditampilkan; tidak mencakup seluruh eksplorasi visual.')

    def correlation(self):
        d=self.train
        pearson=d[self.numeric].corr('pearson'); spearman=d[self.numeric].corr('spearman')
        pearson.to_csv(self.out/'pearson_correlation.csv'); spearman.to_csv(self.out/'spearman_correlation.csv')
        fig,axes=plt.subplots(1,2,figsize=(15,6))
        for ax,m,title in [(axes[0],pearson,'Pearson: hubungan linier'),(axes[1],spearman,'Spearman: hubungan monotonic')]:
            sns.heatmap(m,annot=True,fmt='.2f',vmin=-1,vmax=1,cmap='vlag',square=True,ax=ax)
            ax.set(title=f'{title} — training',xlabel='Prediktor numerik',ylabel='Prediktor numerik')
        self.fig(fig,'correlation_predictors','Kedua matriks hanya memuat prediktor numerik; Hb, ferritin, CRP, MCH, MCHC, Hct, dan ID tidak dimasukkan. Korelasi besar menandai redundansi potensial, bukan alasan otomatis menghapus fitur.')
        pairs=[{'feature_1':a,'feature_2':b,'pearson':pearson.loc[a,b],'spearman':spearman.loc[a,b],'abs_spearman':abs(spearman.loc[a,b])} for a,b in combinations(self.numeric,2)]
        self.correlations=self.table(pd.DataFrame(pairs).sort_values('abs_spearman',ascending=False),'ranked_correlations')
        target=[]
        for f in self.numeric:
            sub=d[[f,'IDA']].dropna()
            if sub[f].nunique()>1 and sub.IDA.nunique()==2:
                r=stats.pointbiserialr(sub.IDA,sub[f]); target.append({'feature':f,'point_biserial_r':r.statistic,'n':len(sub),'scope':'exploratory, no feature selection'})
        self.table(pd.DataFrame(target),'point_biserial_target')
        complete=d[self.numeric].dropna(); x=(complete-complete.mean())/complete.std(ddof=0)
        vif=[]
        for f in self.numeric:
            if len(x)<=len(self.numeric) or not np.isfinite(x.to_numpy()).all():
                vif.append({'feature':f,'VIF':np.nan,'reason':'insufficient complete varying observations'}); continue
            z=np.column_stack([np.ones(len(x)),x.drop(columns=f).to_numpy()]); y=x[f].to_numpy()
            residual=y-z@np.linalg.lstsq(z,y,rcond=None)[0]; denom=np.sum((y-y.mean())**2)
            r2=1-np.sum(residual**2)/denom if denom else 1
            vif.append({'feature':f,'VIF':1/(1-r2) if 1-r2>1e-12 else np.inf,'n_complete':len(x),'reason':'complete-case training only'})
        self.table(pd.DataFrame(vif),'variance_inflation_factors')
        g=sns.pairplot(d[['LBXRBCSI','LBXMCVSI','LBXRDW','IDA']],hue='IDA',palette=COLORS,diag_kind='hist',plot_kws={'s':12,'alpha':.35},corner=True)
        for ax in g.axes.flat:
            if ax is not None:
                if ax.get_xlabel() in UNITS: ax.set_xlabel(f'{ax.get_xlabel()} ({UNITS[ax.get_xlabel()]})')
                if ax.get_ylabel() in UNITS: ax.set_ylabel(f'{ax.get_ylabel()} ({UNITS[ax.get_ylabel()]})')
        g.fig.suptitle(f'Pairplot CBC terpilih — training n={len(d):,}',y=1.02)
        self.fig(g.fig,'pairplot_selected_predictors','Pairplot RBC, MCV, RDW memperlihatkan hubungan bersama tanpa memasukkan komponen langsung label; kesan pemisahan kelas tidak dinilai sebagai performa prediksi.')
        top=self.correlations.iloc[0]
        self.note('O. Korelasi dan multikolinearitas', 'Menilai redundansi serta ketergantungan prediktor.',
                  f"Pasangan |Spearman| terbesar: {top.feature_1}–{top.feature_2}, rho={top.spearman:.3f}; VIF dihitung pada {len(complete):,} complete-case training.",
                  'Pearson sensitif terhadap ekor ekstrem dan hubungan linier; Spearman menilai urutan. VIF mengukur prediktabilitas linier suatu fitur oleh fitur lain.',
                  'Pertahankan himpunan fitur apriori yang sama untuk seluruh 12 eksperimen; jika studi sensitivitas redundansi diperlukan, tetapkan sebagai analisis sekunder sebelum test dibuka.',
                  'Korelasi dengan target biner tidak menjamin manfaat klinis. Hct yang dikeluarkan tetap dapat berkaitan dengan RBC dan MCV; dikeluarkannya satu variabel tidak menghilangkan semua informasi biologis tentang Hb.')

    def outliers(self):
        d=self.train; rows=[]; subgroup=[]
        # Include excluded CBC measures for quality audit; exclusion from the
        # predictor matrix is not an excuse to omit measurement-quality checks.
        clinical_numeric=list(dict.fromkeys(self.numeric+self.audit_vars+
                                [f for f in self.c['raw_training']['CBC_J'].columns if f!='SEQN']+['LBDFERSI']))
        for f in clinical_numeric:
            x=d[f]; q1,q3=x.quantile([.25,.75]); iqr=q3-q1; lower,upper=q1-1.5*iqr,q3+1.5*iqr
            flagged=x.lt(lower)|x.gt(upper); z=(x-x.mean())/x.std(ddof=0) if x.std(ddof=0)>0 else pd.Series(0,index=x.index)
            rows.append({'feature':f,'n_observed':x.count(),'IQR_lower':lower,'IQR_upper':upper,'IQR_outliers':int(flagged.sum()),
                         'IQR_outliers_pct':flagged.sum()/x.count()*100 if x.count() else np.nan,'abs_z_over_3':int(z.abs().gt(3).sum()),
                         'min':x.min(),'max':x.max(),'P1':x.quantile(.01),'P99':x.quantile(.99),
                         'biological_plausibility':'not individually adjudicated; no sourced biological upper bound applied',
                         'measurement_error':'not established by IQR/z score', 'action':'audit only; no automatic deletion or value replacement',
                         'role':'predictor candidate' if f in self.features else 'label/clinical audit; excluded from prediction',
                         'zero_n':int(x.eq(0).sum()),'negative_n':int(x.lt(0).sum()),
                         'nonfinite_n':int((x.notna()&~np.isfinite(x)).sum())})
            for label in [0,1]:
                mask=d.IDA.eq(label); subgroup.append({'feature':f,'IDA':label,'n':int(mask.sum()),'IQR_outliers':int((mask&flagged).sum()),'pct':flagged.loc[mask].mean()*100})
        self.outlier_table=self.table(pd.DataFrame(rows),'outlier_audit')
        self.table(pd.DataFrame(subgroup),'outliers_by_label')
        fig,ax=plt.subplots(figsize=(11,9)); sns.barplot(data=self.outlier_table,x='IQR_outliers_pct',y='feature',ax=ax,color='#b7803c')
        ax.set(title='Nilai ekstrem berbasis IQR — training',ylabel='Variabel (satuan asli pada tabel)',xlabel='Di luar Q1−1.5IQR / Q3+1.5IQR (%)')
        self.fig(fig,'outlier_rates',f'Total penandaan feature–record {int(self.outlier_table.IQR_outliers.sum()):,}, bukan orang unik. Penandaan mencakup biomarker label untuk audit dan tidak berarti kesalahan pengukuran.')
        self.note('P. Nilai ekstrem dan kualitas', 'Memisahkan ekstrem statistik dari bukti ketidakvalidan.',
                  f"{len(rows)} variabel klinis numerik/usia diaudit dengan IQR, |z|>3, P1/P99, minimum/maksimum, nol/negatif/nonfinite, serta dukungan label. Seluruh CBC termasuk MCH/MCHC/Hct yang dikeluarkan dari prediktor tetap diaudit; ID, kode nominal dan bobot survei tidak diberi interpretasi outlier biologis.",
                  'Ekor ferritin/CRP dapat mencerminkan kondisi klinis nyata. Z-score bergantung pada mean/SD dan kurang stabil pada skewness tinggi.',
                  'Tidak ada IQR trimming, winsorization, atau penggantian nilai prediktor. Biomarker label tidak valid mengeksklusi peserta sesuai aturan apriori; invaliditas prediktor dilaporkan sebagai audit.',
                  'Tanpa rekam klinis dan flag QC individual, kemungkinan biologis tiap ekstrem tidak bisa dipastikan. Rentang rilis CDC tidak dipakai sebagai referensi biologis normal.')

    def consistency(self):
        d=self.train
        t=pd.crosstab(d.anemia,d.iron_deficient,dropna=False).reindex(index=[False,True],columns=[False,True],fill_value=0)
        t.index.name='anemia'; t.columns.name='iron_deficient'
        t.to_csv(self.out/'clinical_component_contingency.csv'); display(t)
        assert d.IDA.eq((d.anemia&d.iron_deficient).astype(int)).all()
        fig,axes=plt.subplots(1,2,figsize=(14,5))
        for ax,sex,name,threshold in [(axes[0],1,'Laki-laki',13),(axes[1],2,'Perempuan tidak hamil',12)]:
            sub=d.loc[d.RIAGENDR.eq(sex)]
            sns.scatterplot(data=sub,x='LBXHGB',y='LBXFER',hue='IDA',style='inflamed',palette=COLORS,s=25,alpha=.6,ax=ax)
            ax.axvline(threshold,color='#444',linestyle='--',label=f'Hb <{threshold} g/dL')
            ax.axhline(15,color='#b7803c',linestyle='--',label='Ferritin <15; CRP ≤5')
            ax.axhline(70,color='#8a659e',linestyle=':',label='Ferritin <70; CRP >5')
            ax.set(yscale='log',title=f'{name} — training n={len(sub)}',xlabel='Hb (g/dL)',ylabel='Ferritin (µg/L; skala log)'); ax.legend(fontsize=8)
        self.fig(fig,'label_components_hb_ferritin',f'Sel anemia+defisiensi besi berisi {int(t.loc[True,True])} peserta; seluruhnya label IDA. Batas ferritin yang berlaku berbeda menurut CRP, sehingga bukan satu garis pemisah universal.')
        sensitivity=(d.LBXHGB.lt(d.hb_cutoff)&d.LBXFER.lt(15)).astype(int)
        changed=int(sensitivity.ne(d.IDA).sum())
        self.table(pd.DataFrame([{'comparison':'primary inflammation-aware vs ferritin<15 for all; audit only','n_changed_training':changed,
                                  'inflamed_training_n':int(d.inflamed.sum()),'primary_IDA':int(d.IDA.sum()),'unadjusted_ferritin_IDA':int(sensitivity.sum()),
                                  'protocol_changed':False}]),'inflammation_label_sensitivity_audit')
        self.note('Q. Konsistensi label dan pengaruh inflamasi', 'Memverifikasi label sebagai irisan dua komponen.',
                  f"Ferritin rendah tanpa anemia={int(t.loc[False,True])}; anemia tanpa ferritin rendah={int(t.loc[True,False])}; CRP>5={int(d.inflamed.sum())}; berbeda dari aturan ferritin<15 untuk semua={changed}; uncertain dalam training=0 karena dikeluarkan sebelum split.",
                  'Perubahan label saat mempertimbangkan CRP menunjukkan ketergantungan definisi terhadap indikator inflamasi, bukan pembuktian bahwa salah satu label adalah diagnosis benar.',
                  'Aturan utama tetap sesuai protokol awal yang disetujui; pembanding hanya audit keterbatasan, tidak digunakan untuk memilih cut-off dari distribusi kelas.',
                  'Tabel komponen bukan confusion matrix model. Tidak ada AGP, TSAT, sTfR, atau gold standard sumsum tulang; inflamasi residual serta anemia campuran tetap mungkin.')

    def leakage(self):
        violations=sorted(set(self.features)&set(self.cfg['forbidden_predictors']))
        assert not violations
        assert len(self.features)==len(set(self.features))
        report={'status':'PASS','forbidden_overlap':violations,'raw_feature_order':self.features,
                'excluded_label_components':['LBXHGB','LBXFER','LBDFERSI','LBXHSCRP'],
                'excluded_math_or_proxy':['LBXMCHSI','LBXMC','LBXHCT'],'identifier_excluded':True,
                'training_only_eda':True,'test_inspection':'ID/hash verification only; no transforms, empirical statistics, or plots in EDA',
                'final_preprocessing_fitted':False,'imputation_performed':False,
                'limitations':'No claim that remaining biological CBC associations are absent; not a privacy guarantee.'}
        save_json(self.out/'leakage_audit.json',report)
        counts=self.rationale.usage_status.value_counts().to_dict()
        self.note('R. Audit leakage menyeluruh', 'Memastikan input tidak memuat definisi atau transformasi langsung label.',
                  f"{len(self.features)} prediktor; overlap daftar terlarang=0. Status variabel unik: {counts}.",
                  'Korelasi biologis RBC/MCV/RDW dengan anemia dapat sah bila tersedia saat prediksi. Memasukkan Hb/ferritin yang langsung menentukan label akan membuat tugas menyerupai pengulangan aturan label.',
                  'Nama/urutan input diperiksa otomatis; dictionary dan justifikasi memasukkan seluruh variabel asli, termasuk yang dikeluarkan.',
                  'Hct dikeluarkan konservatif walau tidak identik dengan Hb; informasi biologis yang terkait Hb tetap ada pada CBC. Audit ini tidak menjamin hilangnya semua proxy atau validitas klinis model.')

    def preprocessing(self):
        d=self.train[self.features]
        rows=[
            {'topic':'Missing values','observation':f'{int(d.isna().sum().sum())} missing predictor cells in training',
             'recommendation':'No imputation in EDA. If needed in Notebook02, consider training-only median or local aggregation with a documented deployment assumption.'},
            {'topic':'Scaling','observation':'CBC variables have different units and ranges',
             'recommendation':'Consider StandardScaler in Notebook02, fit on permitted training only; decide global simulation vs aggregated local statistics before training.'},
            {'topic':'Encoding','observation':'RIAGENDR uses official codes1/2',
             'recommendation':'Consider fixed binary encoding; do not infer ordered sex effects from codes; freeze feature order before model fitting.'},
            {'topic':'Outliers','observation':'IQR/z-score flag statistical extremes, not confirmed errors',
             'recommendation':'Do not delete/winsorize automatically. Any later handling requires justified, versioned, training-only rules.'},
            {'topic':'Class imbalance','observation':f'{int(self.train.IDA.sum())}/{len(d)} training IDA',
             'recommendation':'Do not balance in EDA. Compare options only under a separately approved experiment protocol; reweighting does not create new patients.'},
            {'topic':'Constants','observation':','.join(d.columns[d.nunique().le(1)]) or 'No constant predictor in training',
             'recommendation':'Audit again inside the training pipeline; do not fit/remove automatically in EDA.'},
            {'topic':'Client sizes','observation':'Client sizes and positive support will be reported for saved partitions',
             'recommendation':'Set local steps/epochs and algorithm normalization explicitly; imbalance of local workload can affect fairness.'},
        ]
        self.table(pd.DataFrame(rows),'preprocessing_recommendations')
        save_json(self.root/'data/processed/feature_names.json',{'schema_version':2,'raw_order':self.features,
                  'transformed_order':None,'final_preprocessing_fitted':False,'stage':'EDA_ONLY',
                  'note':'Raw feature order only. Final transformation/encoding to be approved and fit in Notebook02.'})
        assert not (self.root/'data/processed/preprocessing_pipeline.joblib').exists()
        self.note('S. Rekomendasi preprocessing — belum di-fit', 'Menilai kebutuhan preprocessing tanpa melakukan fitting atau imputasi.',
                  f"Training mentah {d.shape}; missing prediktor={int(d.isna().sum().sum())}; fitur konstan={int(d.nunique().le(1).sum())}. Tidak ada pipeline fitted atau tensor hasil transformasi yang diekspor.",
                  'Kelengkapan training setelah seleksi tidak menghapus selection bias sumber. Scaling/encoding adalah kandidat keputusan eksperimen, bukan hasil fitting EDA.',
                  'Daftar/urutan fitur mentah dan rekomendasi disimpan; fit imputer/scaler final ditunda ke Notebook02 setelah persetujuan. Artefak fitted versi awal dipindahkan ke arsip dengan catatan migrasi.',
                  'PCA berikut memakai standardisasi eksploratif sementara hanya pada complete-case training. Transformasi itu tidak disimpan atau digunakan sebagai preprocessing model final.')

    def partitions(self, scenario):
        if scenario=='iid':
            clients=iid_partition(self.train,self.cfg); metadata={'seed':self.cfg['seed'],'algorithm':'class-wise shuffled round robin with rotating remainders'}
        else:
            clients,metadata=dirichlet_partition(self.train,self.cfg)
        validate_partition(clients,self.train.SEQN)
        forbidden_ids=set(self.c['splits']['splits']['test']['SEQN'])|set(self.c['splits']['splits']['monitoring']['SEQN'])
        assert not forbidden_ids&set(i for ids in clients.values() for i in ids)
        document={'schema_version':1,'scenario':scenario,'protocol_version':self.cfg['version'],'clients':clients,'metadata':metadata,
                  'client_ids_sha256':stable_hash(clients), 'training_ids_sha256':stable_hash(self.c['splits']['splits']['training']['SEQN'])}
        path=self.root/f'data/splits/{scenario}_clients.json'
        if path.exists():
            old=json.loads(path.read_text()); assert old==document,'Partition document changed; do not silently overwrite.'
        else:
            save_json(path,document)
        summary=self.table(partition_summary(self.train,clients,self.cfg),f'{scenario}_partition_summary')
        feature_rows=[]; indexed=self.train.set_index('SEQN')
        for client,ids in clients.items():
            for f in self.numeric:
                x=indexed.loc[ids,f]; feature_rows.append({'client':client,'feature':f,'n':x.count(),'mean':x.mean(),'median':x.median(),'std':x.std(),'missing_pct':x.isna().mean()*100})
        self.table(pd.DataFrame(feature_rows),f'{scenario}_client_feature_summary',limit=21)
        setattr(self,scenario,document); setattr(self,scenario+'_summary',summary)
        section='T' if scenario=='iid' else 'U'
        self.note(f'{section}. Partisi {scenario.upper()}', 'Membentuk client hanya dari federated training yang tersimpan.',
                  f"Ukuran client {summary.n.tolist()}, IDA {summary.IDA.tolist()}, rentang positive ratio {summary.positive_ratio.min():.4f}–{summary.positive_ratio.max():.4f}; single-class client={int(summary.single_class.sum())}; semua client >=32={bool(summary.minimum_size_ok.all())}.",
                  'IID menggunakan pembagian per kelas deterministik; Non-IID menggunakan Dirichlet α=0.5 per kelas, multinomial allocation, dan shuffled disjoint slices. Resampling hanya bila ukuran <32, maksimum 100 percobaan; tidak memaksa kedua kelas.' if scenario=='noniid' else 'Pembagian per kelas dan rotasi remainder membuat ukuran hampir sama dan proporsi kelas mendekati proporsi training.',
                  f"ID/hash disimpan; tidak ada overlap atau sampel hilang. Local batches=ceil(n/32). "+(f"Percobaan diterima={len(metadata['attempts'])}; semua draw dan alokasi aktual disimpan." if scenario=='noniid' else 'Partisi digunakan ulang pada semua algoritma dan model.'),
                  'Tiga client adalah partisi simulasi NHANES, bukan tiga rumah sakit. Label skew aktual diukur pada bagian berikut; α sendiri tidak membuktikan heterogenitas. Banyaknya local batches belum menentukan jumlah local steps tanpa konfigurasi epoch eksperimen.')

    def heterogeneity(self):
        d=self.train; indexed=d.set_index('SEQN'); rows=[]; dashboards=[]
        # Temporary EDA-only complete-case standardization. No imputation/scaler object.
        exploratory=d[self.features].replace([np.inf,-np.inf],np.nan).dropna().copy()
        exploratory['RIAGENDR']=exploratory.RIAGENDR.eq(2).astype(float)
        varying=exploratory.std(ddof=0).gt(0)
        exploratory=exploratory.loc[:,varying]
        if len(exploratory)<3 or exploratory.shape[1]<2:
            raise ValueError('PCA eksploratif memerlukan >=3 complete-case training dan >=2 fitur bervariasi; tidak mengimputasi.')
        temporary_z=(exploratory-exploratory.mean())/exploratory.std(ddof=0)
        pca=PCA(n_components=2,svd_solver='full'); projected=pca.fit_transform(temporary_z)
        save_json(self.out/'pca_visualization_metadata.json',{'explained_variance_ratio':pca.explained_variance_ratio_.tolist(),
                  'fit_scope':'complete-case training only','model_dimensionality_reduction':False,'features':exploratory.columns.tolist(),
                  'n_plotted':len(exploratory),'n_missing_excluded_for_PCA_only':len(d)-len(exploratory),
                  'temporary_standardization_only':True,'imputation':False,'final_pipeline_saved':False})
        global_p=np.array([d.IDA.eq(0).mean(),d.IDA.eq(1).mean()])
        for scenario in ['iid','noniid']:
            doc=getattr(self,scenario); clients=doc['clients']; summary=getattr(self,scenario+'_summary')
            assignment={sample:client for client,ids in clients.items() for sample in ids}
            assigned=d.SEQN.map(assignment).rename('Client')
            source=d.assign(client=assigned)
            fig,axes=plt.subplots(2,3,figsize=(16,9))
            summary.set_index('client')[['non_IDA','IDA']].plot.bar(stacked=True,ax=axes[0,0],color=list(COLORS.values()),rot=0)
            axes[0,0].set(title=f'{scenario.upper()}: distribusi kelas',xlabel='Client',ylabel='Jumlah peserta')
            axes[0,1].bar(summary.client,summary.n,color='#3574a6'); axes[0,1].set(title='Ukuran client',xlabel='Client',ylabel='Jumlah peserta')
            axes[0,2].bar(summary.client,summary.positive_ratio*100,color='#c65145'); axes[0,2].axhline(global_p[1]*100,color='#333',linestyle='--',label='Training global')
            axes[0,2].set(title='Proporsi IDA per client',xlabel='Client',ylabel='IDA (%)'); axes[0,2].legend()
            client_colors={'0':'#4b91a3','1':'#bf8759','2':'#8477ad'}
            sns.ecdfplot(data=source,x='LBXMCVSI',hue='client',hue_order=['0','1','2'],palette=client_colors,ax=axes[1,0]); axes[1,0].set(title='Overlay distribusi MCV',xlabel='MCV (fL)',ylabel='Proporsi kumulatif')
            sns.boxplot(data=source,x='client',y='RIDAGEYR',hue='client',order=['0','1','2'],hue_order=['0','1','2'],palette=client_colors,legend=False,ax=axes[1,1]); axes[1,1].set(title='Usia antarclient',xlabel='Client',ylabel='Usia (tahun)')
            sns.scatterplot(x=projected[:,0],y=projected[:,1],hue=assigned.loc[exploratory.index],hue_order=['0','1','2'],palette=client_colors,alpha=.4,s=13,ax=axes[1,2]); axes[1,2].set(title='PCA untuk visualisasi saja',xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)',ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
            fig.suptitle(f'Dashboard heterogenitas {scenario.upper()} — training n={len(d):,}',y=1.01)
            self.fig(fig,f'heterogeneity_{scenario}',f'Ukuran {summary.n.tolist()}, positive ratio {summary.positive_ratio.round(4).tolist()}, proporsi perempuan {summary.female_ratio.round(4).tolist()}. Semua client memakai scaler dan koordinat PCA yang sama; pemisahan PCA bukan bukti tunggal heterogenitas.')
            for c1,c2 in combinations(clients,2):
                a,b=indexed.loc[clients[c1]],indexed.loc[clients[c2]]
                p=np.array([a.IDA.eq(0).mean(),a.IDA.eq(1).mean()]); q=np.array([b.IDA.eq(0).mean(),b.IDA.eq(1).mean()])
                rows.append({'scenario':scenario,'client_a':c1,'client_b':c2,'domain':'label','feature':'IDA',
                             'JSD_bits':float(jensenshannon(p,q,base=2)**2),'TV_distance':float(np.abs(p-q).sum()/2),
                             'KS_statistic':np.nan,'Wasserstein_original_units':np.nan,'Wasserstein_training_SD':np.nan,
                             'n_a':len(a),'n_b':len(b)})
                for f in self.numeric:
                    x,y=a[f].dropna(),b[f].dropna(); scale=d[f].std(ddof=0)
                    if len(x) and len(y):
                        w=stats.wasserstein_distance(x,y)
                        rows.append({'scenario':scenario,'client_a':c1,'client_b':c2,'domain':'feature','feature':f,
                                     'JSD_bits':np.nan,'TV_distance':np.nan,'KS_statistic':stats.ks_2samp(x,y).statistic,
                                     'Wasserstein_original_units':w,'Wasserstein_training_SD':w/scale if scale>0 else np.nan,'n_a':len(x),'n_b':len(y)})
            size_cv=summary.n.std(ddof=0)/summary.n.mean()
            dashboards.append({'scenario':scenario,'size_CV':size_cv,'size_max_min_ratio':summary.n.max()/summary.n.min(),
                               'positive_ratio_range':summary.positive_ratio.max()-summary.positive_ratio.min(),
                               'female_ratio_range':summary.female_ratio.max()-summary.female_ratio.min(),
                               'mean_age_range_years':summary.age_mean.max()-summary.age_mean.min(),
                               'single_class_clients':int(summary.single_class.sum())})
            fig,axes=plt.subplots(1,3,figsize=(15,4))
            for ax,f in zip(axes,['LBXRBCSI','LBXRDW','LBXPLTSI']):
                sns.boxplot(data=source,x='client',y=f,hue='client',order=['0','1','2'],hue_order=['0','1','2'],palette=client_colors,legend=False,ax=ax)
                ax.set(title=f'{scenario.upper()} — {f}',xlabel='Client',ylabel=f'{f} ({UNITS[f]})')
            self.fig(fig,f'clientwise_features_{scenario}',f'Boxplot menggunakan satuan asli dan semua record training per client. Perbedaan distribusi fitur diukur lagi dengan KS/Wasserstein; label allocation tidak dirancang untuk meniru perbedaan rumah sakit.')
        self.hetero=self.table(pd.DataFrame(rows),'heterogeneity_metrics',limit=48)
        self.hetero_summary=pd.DataFrame(dashboards)
        label=self.hetero.query("domain=='label'")
        for scenario in ['iid','noniid']:
            self.hetero_summary.loc[self.hetero_summary.scenario.eq(scenario),'mean_pairwise_JSD_bits']=label.loc[label.scenario.eq(scenario),'JSD_bits'].mean()
            self.hetero_summary.loc[self.hetero_summary.scenario.eq(scenario),'mean_pairwise_TV']=label.loc[label.scenario.eq(scenario),'TV_distance'].mean()
        self.table(self.hetero_summary,'heterogeneity_scenario_comparison')
        fig,axes=plt.subplots(1,3,figsize=(14,4))
        for ax,metric,label_text in zip(axes,['size_CV','positive_ratio_range','mean_pairwise_JSD_bits'],['CV ukuran client','Rentang proporsi IDA','Rerata JSD label (bits)']):
            ax.bar(self.hetero_summary.scenario,self.hetero_summary[metric],color=['#3574a6','#b7803c']); ax.set(title=label_text,xlabel='Skenario',ylabel=label_text)
        self.fig(fig,'iid_noniid_comparison',self.hetero_summary.to_string(index=False)+'. JSD di sini divergence, yaitu kuadrat Jensen–Shannon distance basis 2; TV berada pada 0–1. Ukuran dissimilarity tidak menyatakan pengaruh terhadap performa FL.')
        comparison=self.hetero_summary.set_index('scenario'); ni=comparison.loc['noniid']; ii=comparison.loc['iid']
        conclusion='Non-IID aktual menunjukkan label skew lebih besar daripada IID' if ni.mean_pairwise_JSD_bits>ii.mean_pairwise_JSD_bits else 'Pada realisasi ini Non-IID tidak menunjukkan JSD label lebih besar daripada IID'
        self.note('V. Heterogenitas federated terukur', 'Membedakan ukuran, label, fitur, dan demografi antarklien.',
                  f"{conclusion}: rerata JSD IID={ii.mean_pairwise_JSD_bits:.6f} bits vs Non-IID={ni.mean_pairwise_JSD_bits:.6f}; rentang positive ratio IID={ii.positive_ratio_range:.4f}, Non-IID={ni.positive_ratio_range:.4f}. CV ukuran IID={ii.size_CV:.4f}, Non-IID={ni.size_CV:.4f}.",
                  'KS membandingkan ECDF; Wasserstein mengukur jarak distribusi dalam satuan fitur dan juga dinormalisasi SD training. JSD/TV diukur pada dua probabilitas label, termasuk bila suatu kelas bernilai nol.',
                  'FedAvg, FedProx, dan FedNova harus memakai ID client identik dalam skenario masing-masing. Heterogenitas ukuran dapat mengubah jumlah langkah lokal jika jumlah epoch disamakan; Notebook 02 wajib menetapkan learning rate/local epochs/steps yang adil.',
                  'Semua ukuran deskriptif untuk satu seed dan satu realisasi. Dirichlet label-based allocation dapat menginduksi perbedaan fitur/demografi; hal ini tidak mengisolasi penyebab klinis atau membuktikan keunggulan algoritma.')

    def readiness(self):
        train_ids=self.c['splits']['splits']['training']['SEQN']
        for scenario in ['iid','noniid']: validate_partition(getattr(self,scenario)['clients'],train_ids)
        candidates=[]
        for model in self.cfg['models']:
            for algorithm in self.cfg['algorithms']:
                for scenario in self.cfg['scenarios']:
                    for training_seed in self.scope['planned_training_seeds']:
                        candidates.append({'model':model,'algorithm':algorithm,'scenario':scenario,'training_seed':training_seed,
                                           'rounds':self.cfg['rounds'],'clients':self.cfg['clients'],'participation':self.cfg['participation_fraction'],
                                           'split_seed':self.scope['split_seed'],'partition_seed':self.scope['partition_seed'],
                                           'same_split_sha256':self.c['splits']['split_ids_sha256'], 'preprocessing':'NOT_FITTED_EDA_ONLY','trained':False})
        self.table(pd.DataFrame(candidates),'experiment_design')
        monitor_n=len(self.c['splits']['splits']['monitoring']['SEQN'])
        risks=[
            'Main Cohort A approved by user after the audit; preprocessing and experiment protocol approval remains pending.',
            f'Monitoring n={monitor_n} is small; rare positive outcomes make candidate selection noisy. No adaptive threshold tuning on test.',
            'Only one split/partition seed; do not claim robust algorithm superiority from a single realization.',
            'Final preprocessing has not been fitted. Notebook02 must approve training-only scaling/encoding/imputation and global-vs-local statistics assumptions.',
            'Hb unadjusted for smoking/elevation; CRP alone without AGP; ferritin inflammation cutoff has conditional low-certainty evidence.',
            'Cohort ages 20–44 and known nonpregnancy restrict generalization; biomarker-complete selection can bias sample.',
            'Notebook 02 must declare optimizer, learning rate, local epochs/steps, FedProx mu, FedNova normalization, and consistent evaluation rules before fitting.'
        ]
        male_positive=int(self.train.loc[self.train.RIAGENDR.eq(1),'IDA'].sum())
        female_positive=int(self.train.loc[self.train.RIAGENDR.eq(2),'IDA'].sum())
        risks.append(f'Training IDA by sex: male={male_positive}, female={female_positive}; male subgroup positive support is too small for precise subgroup performance claims.')
        if self.noniid_summary.IDA.min()<10:
            risks.append(f'Non-IID minimum client IDA={int(self.noniid_summary.IDA.min())}; local positive-class metrics will be unstable. Do not resample merely to improve model results.')
        if self.noniid_summary.single_class.any(): risks.append('At least one Non-IID client is single-class; local ROC-AUC undefined and some solvers require explicit handling.')
        checks=[
            {'check':'dataset_integrity','status':'PASS','reason':'Four original XPT files read; SHA-256 and official variables verified; unique SEQN.'},
            {'check':'label_definition','status':'WARNING','reason':'Operational WHO-based laboratory label; CRP without AGP and unadjusted Hb leave residual uncertainty.'},
            {'check':'class_imbalance','status':'WARNING','reason':f'Training IDA={int(self.train.IDA.sum())}/{len(self.train)}; accuracy alone would be inadequate.'},
            {'check':'minority_scarcity','status':'WARNING','reason':f'Only {male_positive} male IDA and minimum {int(self.noniid_summary.IDA.min())} positives in a Non-IID client.'},
            {'check':'selection_bias','status':'WARNING','reason':'Age/nonpregnancy/biomarker completeness restrict sample; missing label status cannot be treated as negative.'},
            {'check':'feature_leakage','status':'PASS','reason':'Explicit forbidden feature overlap is zero; mathematical Hb derivatives and Hct excluded.'},
            {'check':'split_integrity','status':'PASS','reason':'Saved split IDs/indices reused and verified; zero overlap; test values not opened for EDA.'},
            {'check':'partition_integrity','status':'PASS','reason':'Existing IID/Non-IID documents retained exactly; full training coverage; >=32 per client.'},
            {'check':'non_iid_realization','status':'PASS' if self.hetero_summary.set_index('scenario').loc['noniid','mean_pairwise_JSD_bits']>self.hetero_summary.set_index('scenario').loc['iid','mean_pairwise_JSD_bits'] else 'WARNING',
             'reason':'Actual JSD/TV and feature distances are reported; interpretation is limited to one fixed partition seed.'},
            {'check':'preprocessing_scope','status':'PASS','reason':'EDA performs no imputation or final scaler/imputer fitting; exploratory PCA only uses complete-case training.'},
            {'check':'training_plan','status':'PASS','reason':'12 configurations x3 planned training seeds=36 runs recorded as metadata only.'},
            {'check':'scientific_finalization','status':'BLOCKED','reason':'Main Cohort A is approved. Preprocessing, clinical limitations acknowledgement and complete experiment protocol review remain pending; do not start training.'},
        ]
        report={'status':'WARNING','technical_status':'PASS','scientific_status':'BLOCKED','ready_for_final_experiments':False,
                'final_training_status':'BLOCKED','eda_complete':True,'candidate_artifacts_ready':True,'checks':checks,
                'planned_training_runs':len(candidates),'planned_configurations':12,'configuration':self.cfg,'eda_scope':self.scope,
                'final_preprocessing_fitted':False,'imputation_performed':False,'federated_training_performed':False,
                'split_sizes':{k:len(v['SEQN']) for k,v in self.c['splits']['splits'].items()},
                'training_class_counts':self.train.IDA.value_counts().to_dict(),'risks':risks,
                'test_set_use':'Saved ID/hash checks only; no model transforms or EDA of test values.',
                'model_selection_rule_status':'historical proposal only; final experiment protocol pending review'}
        self.readiness_report=report
        save_json(self.out/'experiment_readiness_report.json',report)
        save_json(self.root/'results/metrics/eda_integrity_checks.json',checks)
        self.table(pd.DataFrame(checks),'experiment_readiness_checks')
        display(Markdown('**Catatan yang harus diselesaikan sebelum eksperimen final:**\n\n'+'\n'.join('- '+r for r in risks)))
        self.note('W. Kesiapan dan fairness eksperimen', 'Memisahkan kelayakan teknis dari persetujuan ilmiah final.',
                  f"Rencana {len(candidates)} run =2 model×3 algoritma×2 distribusi×3 training seed (42,123,456); 100 rounds, 3 client, partisipasi100%. Status EDA WARNING, pengesahan eksperimen BLOCKED; tidak ada training.",
                  'Data cukup untuk split berstratifikasi dan minimum ukuran client yang telah ditentukan. Kecukupan numerik ini bukan analisis power atau jaminan estimasi performa presisi.',
                  'ID, label, feature order, monitoring/test, dan partisi client tetap untuk seluruh seed pelatihan. Preprocessing hanya direkomendasikan. Pemilihan Cohort A telah disetujui; pengesahan eksperimen berikutnya tetap pending. Status BLOCKED eksperimen bukan kegagalan EDA.',
                  'Pilihan optimizer/local training dan parameter khusus algoritma belum diimplementasikan di EDA; kesiapan eksperimen final tetap pending sampai protokol eksperimen lengkap disetujui.')

    def dashboard(self):
        d=self.train; cohort_n=sum(len(v['SEQN']) for v in self.c['splits']['splits'].values())
        excluded_features=int(self.rationale.usage_status.eq('excluded').sum())
        fig,axes=plt.subplots(3,3,figsize=(16,13))
        axes[0,0].axis('off')
        metrics=(f'NHANES 2017–2018\nCohort A: {cohort_n:,}\nTraining: {len(d):,}\nPrediktor mentah: {len(self.features)}\nKolom excluded: {excluded_features}\nMissing prediktor training: {d[self.features].isna().to_numpy().mean():.2%}\nLeakage audit: PASS\nKesiapan: WARNING\nPengesahan eksperimen: BLOCKED\nBelum fit; rekomendasi saja\n36 planned runs; 0 trained')
        axes[0,0].text(.04,.95,metrics,va='top',fontsize=11,linespacing=1.6)
        counts=d.IDA.value_counts().reindex([0,1],fill_value=0)
        axes[0,1].bar(['non-IDA','IDA'],counts,color=list(COLORS.values())); axes[0,1].set(title=f'Training IDA {d.IDA.mean():.2%}',xlabel='Label',ylabel='Jumlah peserta')
        sns.histplot(data=d,x='RIDAGEYR',bins=25,ax=axes[0,2],color='#3574a6'); axes[0,2].set(title='Usia training',xlabel='Usia (tahun)',ylabel='Jumlah peserta')
        sex=d.RIAGENDR.map({1:'Laki-laki',2:'Perempuan'}).value_counts(); axes[1,0].bar(sex.index,sex.values,color=['#3574a6','#b7803c']); axes[1,0].set(title='Komposisi sex training',xlabel='Sex',ylabel='Jumlah peserta')
        for ax,f in [(axes[1,1],'LBXMCVSI'),(axes[1,2],'LBXRDW')]:
            sns.histplot(data=d,x=f,hue='IDA',palette=COLORS,element='step',common_norm=False,ax=ax)
            ax.set(title=f'{f} training',xlabel=f'{f} ({UNITS[f]})',ylabel='Jumlah peserta')
        for ax,scenario in [(axes[2,0],'iid'),(axes[2,1],'noniid')]:
            t=getattr(self,scenario+'_summary'); t.set_index('client')[['non_IDA','IDA']].plot.bar(stacked=True,color=list(COLORS.values()),rot=0,ax=ax)
            ax.set(title=f'{scenario.upper()} — ukuran dan label',xlabel='Client',ylabel='Jumlah peserta')
        axes[2,2].bar(self.hetero_summary.scenario,self.hetero_summary.mean_pairwise_JSD_bits,color=['#3574a6','#b7803c']); axes[2,2].set(title='Heterogenitas label aktual',xlabel='Skenario',ylabel='Rerata JSD (bits)')
        fig.suptitle('EDA executive dashboard — proporsi sampel analitis tanpa bobot; test tetap tersegel',fontsize=16,y=1.01)
        self.fig(fig,'eda_executive_dashboard',f'Cohort {cohort_n:,} berasal dari audit kelayakan; seluruh distribusi nilai/label pada dashboard memakai {len(d):,} training. Fitur lolos={len(self.features)}, leakage=PASS, kesiapan=WARNING dan finalisasi=BLOCKED. Tiga seed hanya rencana36 run; pipeline final tidak di-fit.')
        self.note('X. Dashboard eksekutif', 'Menyajikan hasil yang bisa ditelusuri ke tabel asli.',
                  f"Cohort {cohort_n:,}, fitur {len(self.features)}, IDA training {int(d.IDA.sum()):,}/{len(d):,}; dashboard PNG resolusi tinggi tersimpan.",
                  'Ukuran cohort bersifat agregat audit eligibility; histogram, komposisi demografi, dan target hanya training.',
                  'Dashboard dapat digunakan sebagai peta temuan Bab IV dengan tabel sumber sebagai bukti angka rinci.',
                  'Status PASS teknis tidak setara persetujuan protokol final atau validasi klinis.')

    def summary_report(self):
        d=self.train; a=self.c['attrition']; classes=self.c['cohort_class_audit'].set_index('IDA')
        count_split={k:len(v['SEQN']) for k,v in self.c['splits']['splits'].items()}
        h=self.hetero_summary.set_index('scenario')
        checklist=[
            ('Sumber/integritas',f"Empat SAS Transport CDC siklus 2017–2018 terbaca; SHA-256 data, kode, konfigurasi, dan dokumentasi tercatat."),
            ('Cohort utama A',f"{int(a.iloc[-1].remaining):,} dari {int(a.iloc[0].remaining):,}; usia20–44, MEC, perempuan RIDEXPRG=2, biomarker label lengkap dan valid. Laki-laki dengan RIDEXPRG kosong dipertahankan."),
            ('Definisi target','Laboratory-defined IDA=Hb di bawah batas sex DAN ferritin di bawah ambang kondisional CRP; tidak menggunakan LLM atau diagnosis klinis definitif.'),
            ('Distribusi kelas',f"Audit Cohort A: IDA {int(classes.loc[1,'n']):,} ({classes.loc[1,'pct']:.2f}%), non-IDA {int(classes.loc[0,'n']):,} ({classes.loc[0,'pct']:.2f}%). Training: {int(d.IDA.sum()):,}/{len(d):,} IDA ({d.IDA.mean():.2%})."),
            ('Demografi',f"Training median usia {d.RIDAGEYR.median():.1f} tahun; perempuan {int(d.RIAGENDR.eq(2).sum())}, laki-laki {int(d.RIAGENDR.eq(1).sum())}; proporsi tidak berbobot."),
            ('CBC',f"Training MCV median {d.LBXMCVSI.median():.2f} fL; RDW median {d.LBXRDW.median():.2f}%; RBC median {d.LBXRBCSI.median():.3f} million cells/uL."),
            ('Ferritin dan inflamasi',f"CRP>5 pada {int(d.inflamed.sum())} training; ferritin median {d.LBXFER.median():.2f} µg/L; inflamasi tanpa AGP dan Hb tanpa koreksi smoking/elevasi membatasi label."),
            ('Missingness',f"Training memiliki {int(d[self.features].isna().sum().sum())} sel prediktor missing setelah seleksi; missing biomarker sebelum seleksi dan structural availability dilaporkan terpisah."),
            ('Outlier',f"{int(self.outlier_table.IQR_outliers.sum())} penandaan feature–record IQR; tidak otomatis dihapus; plausibilitas individual belum teradjudikasi."),
            ('Korelasi','Pearson, Spearman, point-biserial, VIF, dan effect size tersedia; fitur tidak dipilih berdasarkan p-value/korelasi.'),
            ('Leakage','Hb, ferritin beserta konversinya, CRP, MCH, MCHC, hematokrit, dan SEQN tidak masuk prediktor; overlap daftar terlarang nol.'),
            ('Fitur dipertahankan',', '.join(self.features)),
            ('Preprocessing','Rekomendasi saja; tidak ada imputasi fitur/label atau fit preprocessing model final. PCA memakai standardisasi sementara complete-case training, tidak diekspor sebagai pipeline.'),
            ('Validitas split',f"Training/monitoring/test={count_split['training']}/{count_split['monitoring']}/{count_split['test']}; overlap nol; ID dan indeks DEMO tersimpan. Segel prosedural test dipertahankan."),
            ('IID vs Non-IID',f"Rerata JSD label IID={h.loc['iid','mean_pairwise_JSD_bits']:.6f}, Non-IID={h.loc['noniid','mean_pairwise_JSD_bits']:.6f} bits; ukuran dan jarak fitur tersedia."),
            ('Risiko ketimpangan client',f"IDA IID={self.iid_summary.IDA.tolist()}, Non-IID={self.noniid_summary.IDA.tolist()}; single-class Non-IID={int(self.noniid_summary.single_class.sum())}. Client sintetis dalam arti pembagian peserta asli, bukan data observasi buatan."),
            ('Kesiapan eksperimen','Rencana12 konfigurasi×3 training seed=36 run, 100 rounds, 3 client. Status EDA WARNING, final training BLOCKED sampai review dan protokol Notebook02 disetujui. Tidak ada model dilatih.'),
            ('Generalisasi','Cohort dewasa muda AS, seleksi biomarker lengkap, dan desain survei kompleks membatasi generalisasi nasional maupun ke populasi Indonesia/rumah sakit.'),
            ('Analisis lanjutan','Tetapkan optimisasi dan parameter khusus algoritma sebelum training; laporkan PR-AUC/Recall/F1 dan ketidakpastian. Validasi eksternal, AGP/TSAT, dan cohort lebih luas memerlukan protokol studi lanjutan yang terpisah.'),
            ('Kesimpulan berbasis bukti','Split berstratifikasi dan partisi tiga client berhasil memenuhi syarat teknis; ketimpangan kelas serta ketidakpastian inflamasi perlu dipertahankan dalam interpretasi. Belum ada bukti performa atau keunggulan algoritma.')
        ]
        overview='# Ringkasan penelitian EDA anemia NHANES\n\nStatus: **EDA WARNING; finalisasi eksperimen BLOCKED menunggu review.** Revisi EDA-only v2: visual Indonesia/Inggris, tanpa fitting preprocessing final atau imputasi.\n\n'
        overview+='\n\n'.join(f'{i}. **{name}:** {text}' for i,(name,text) in enumerate(checklist,1))
        chapter3=(f'## Bahan awal Bab III — Metodologi\n\nPenelitian menggunakan empat file NHANES 2017–2018 dari CDC yang diintegrasikan satu-ke-satu menggunakan SEQN. Cohort utama A dibatasi usia20–44 tahun dengan syarat nonkehamilan terdokumentasi bagi perempuan dan Hb/ferritin/CRP lengkap. Anemia didefinisikan menggunakan ambang Hb WHO 2024 berdasarkan sex; defisiensi besi mengikuti ambang ferritin WHO 2020 dengan CRP>5 mg/L sebagai proksi operasional inflamasi. Tidak dilakukan penyesuaian Hb karena smoking/elevasi tidak tersedia pada empat sumber. Label ini merupakan definisi laboratorium dan tidak menggantikan diagnosis klinis.\n\n'
                    f'Split berstratifikasi dua tahap dengan seed42 yang sudah tersimpan mempertahankan {count_split["training"]} training, {count_split["monitoring"]} monitoring, dan {count_split["test"]} test. Partisi tiga client IID dan Dirichlet α=0.5 dengan seed42 tetap untuk training seed42/123/456. Rencana2 model×3 algoritma×2 skenario×3 seed menghasilkan36 run, masing-masing100 rounds dan partisipasi penuh. EDA tidak melakukan imputasi atau fitting preprocessing final; penetapan dan fitting ditunda ke Notebook02 setelah persetujuan.\n\n')
        chapter4=(f'## Bahan awal Bab IV — Hasil EDA\n\nSeleksi dari {int(a.iloc[0].remaining):,} peserta menghasilkan {int(a.iloc[-1].remaining):,} peserta Cohort A. Pada training, {int(d.IDA.sum())} dari {len(d)} peserta ({d.IDA.mean():.2%}) memenuhi definisi IDA. Seluruh prediktor training lengkap setelah seleksi biomarker, tetapi hal ini tidak meniadakan missingness dan selection bias pada sumber mentah. Perbandingan antarklien menunjukkan rerata JSD label sebesar {h.loc["iid","mean_pairwise_JSD_bits"]:.6f} bits untuk IID dan {h.loc["noniid","mean_pairwise_JSD_bits"]:.6f} bits untuk Non-IID. Angka ini menunjukkan realisasi distribusi data, bukan hasil performa FL. Semua proporsi adalah proporsi sampel analitis tanpa bobot survei.\n\n')
        questions=[
            ('Apakah empat sumber asli dapat dibaca dan ditelusuri?', 'Ya; dataset_provenance.json dan raw_source_audit.csv.'),
            ('Apakah SEQN unik dan merge one-to-one?', 'Ya; assertions serta participant_matching.csv.'),
            ('Berapa kehilangan pada setiap tahap?', 'cohort_attrition.csv memuat n_before, excluded, remaining, dan dua denominator persentase.'),
            ('Apakah missing ferritin struktural terpisah?', 'Ya; structural_availability_by_age.csv, usia6–11 tidak eligible.'),
            ('Apakah nonkehamilan dapat diverifikasi?', 'Hanya perempuan20–44 dengan RIDEXPRG=2 disertakan; laki-laki tidak terkena syarat tersebut.'),
            ('Apakah label konsisten dan bagaimana inflamasi memengaruhinya?', 'clinical_label_audit.csv, clinical_component_contingency.csv, dan inflammation_label_sensitivity_audit.csv.'),
            ('Bagaimana ketimpangan kelas?', f'Training IDA={d.IDA.mean():.2%}; cohort_label_distribution.csv untuk audit agregat Cohort A.'),
            ('Bagaimana distribusi/ekstrem CBC?', 'feature_summary.csv, outlier_audit.csv dan PNG distribusi; tidak ada trimming adaptif.'),
            ('Apakah ada redundansi atau leakage?', 'ranked_correlations.csv, variance_inflation_factors.csv; leakage_audit.json PASS.'),
            ('Apakah split dan preprocessing independen dari test?', 'Split lama dipertahankan; preprocessing final tidak di-fit; tidak ada eksplorasi atau transformasi nilai test.'),
            ('Apakah tiga client layak dan benar-benar heterogen?', 'Keduanya memenuhi minimum32; perbedaan aktual JSD/TV/KS/Wasserstein dalam heterogeneity_metrics.csv.'),
            ('Apakah siap untuk36 training run?', 'Data dan indeks terverifikasi; WARNING untuk scarcity/label, BLOCKED untuk eksperimen final sampai persetujuan. Tiga seed dicatat sebagai metadata saja.'),
            ('Mengapa kasus IDA sedikit dan berapa yang hilang?', 'cohort_target_trace.csv membedakan kasus diketahui dan status tidak dapat ditentukan; IDA tersembunyi pada biomarker hilang tidak bisa dihitung atau dianggap nol.'),
            ('Apakah visual tersedia dalam dua bahasa?', 'Ya; setiap logical figure memiliki pasangan id/en300dpi dengan fingerprint data plot yang sama.')
        ]
        question_text='## Jawaban pertanyaan EDA\n\n'+'\n\n'.join(f'**{q}** {answer}' for q,answer in questions)+'\n\n'
        references='## Referensi primer\n\n'+'\n'.join(f'- [CDC {name}](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{name}.htm)' for name in FILES)
        references+='\n- [WHO Hb 2024](https://www.who.int/publications/i/item/9789240088542)\n- [WHO ferritin 2020](https://www.who.int/publications/i/item/9789240000124)\n- [WHO 2020 executive summary, NCBI Bookshelf](https://www.ncbi.nlm.nih.gov/books/NBK569877/)\n- [WHO 2024 evidence and cutoffs, NCBI Bookshelf](https://www.ncbi.nlm.nih.gov/books/NBK602185/)\n'
        report=overview+'\n\n'+chapter3+chapter4+question_text+references+'\n\n## Interpretasi seluruh bagian\n\n'+'\n\n'.join(self.notes)
        (self.out/'eda_summary.md').write_text(report,encoding='utf-8')
        (self.out/'bab_iii_iv_draft.md').write_text(chapter3+chapter4,encoding='utf-8')
        # A self-contained cohort audit for review BEFORE scientific finalization.
        availability=self.c['availability_audit'].query("scope=='age_20_44' and sex=='all'")
        pregnancy=self.c['pregnancy_audit'].query("scope=='age_20_44'")
        bias=pd.read_csv(self.out/'selection_bias_same_age.csv')
        inflammation=pd.read_csv(self.out/'inflammation_label_sensitivity_audit.csv')
        feasibility=('# Audit lengkap kelayakan Cohort A yang dipilih sebagai dataset utama\n\n'
                     '**Status: protokol awal diotorisasi; pengesahan ilmiah final belum dilakukan.** '
                     'Semua angka dihasilkan dari empat XPT asli. Tabel kelas cohort hanya audit agregat kelayakan sebelum finalisasi; '
                     'eksplorasi fitur dan sensitivitas label hanya training.\n\n'
                     '## Alur seleksi berurutan\n\n'+a.to_markdown(index=False,floatfmt='.2f')+'\n\n'
                     'Persentase `loss_pct_previous` menggunakan jumlah sebelum tahap; `loss_pct_initial` menggunakan seluruh DEMO. '
                     'Alasan eksklusi saling eksklusif karena diterapkan berurutan.\n\n'
                     '## Ketersediaan biomarker/status pada seluruh peserta usia20–44\n\n'+availability.to_markdown(index=False,floatfmt='.2f')+'\n\n'
                     'Jumlah missing di sini dapat beririsan; tidak dijumlahkan sebagai total orang yang dikeluarkan.\n\n'
                     '## Status kehamilan menurut sex pada usia20–44\n\n'+pregnancy.to_markdown(index=False)+'\n\n'
                     'RIDEXPRG kosong pada laki-laki bersifat tidak berlaku dan tidak menghapus peserta laki-laki. '
                     'Perempuan kode3 berarti tidak dapat dipastikan; tidak disamakan dengan kode2.\n\n'
                     '## Distribusi kelas agregat Cohort A\n\n'+self.c['cohort_class_audit'].to_markdown(index=False,floatfmt='.2f')+'\n\n'
                     'Ini proporsi sampel analitis tidak berbobot, bukan prevalensi nasional.\n\n'
                     '## Split kandidat dan partisi client\n\n'+pd.DataFrame([{'split':k,'n':v} for k,v in count_split.items()]).to_markdown(index=False)+'\n\n'
                     'IID:\n\n'+self.iid_summary.to_markdown(index=False,floatfmt='.4f')+'\n\n'
                     'Non-IID Dirichlet α=0.5:\n\n'+self.noniid_summary.to_markdown(index=False,floatfmt='.4f')+'\n\n'
                     'Kedua partisi memenuhi minimum32 per client, tidak overlap, dan mencakup seluruh training. '
                     'Tidak memaksa kedua kelas dengan pemilihan seed. Split/partisi kandidat disimpan untuk reproduksibilitas; '
                     'keberhasilan syarat numerik bukan analisis power atau jaminan presisi evaluasi.\n\n'
                     '## Audit seleksi pada usia sama\n\n'+bias.to_markdown(index=False,floatfmt='.3f')+'\n\n'
                     'Kelompok included menggunakan training saja untuk menjaga segel held-out. Perbedaan komposisi '
                     'mendukung pembahasan potensi seleksi, bukan pembuktian bias kausal.\n\n'
                     '## Keterbatasan definisi akibat inflamasi — training saja\n\n'+inflammation.to_markdown(index=False)+'\n\n'
                     'Ambang ferritin inflamasi dari WHO2020 bersifat kondisional dengan kepastian bukti rendah. '
                     'CRP≤5 tidak memastikan tidak ada inflamasi tanpa AGP; Hb tidak disesuaikan smoking/elevasi. '
                     'Pembanding ferritin<15 untuk semua hanya audit sensitivitas, tidak mengganti label utama.\n\n'
                     '## Risiko dan keputusan sebelum pengesahan\n\n'+'\n'.join('- '+x for x in self.readiness_report['risks'])+'\n\n'
                     'Tidak ditemukan kegagalan minimum ukuran/split. Kelas positif laki-laki training dan client minoritas '
                     'terlalu sedikit untuk klaim subgroup yang presisi. Pertahankan analisis subgroup tersebut sebagai '
                     'eksploratif; jangan mengubah cohort atau sampling diam-diam. Apabila sasaran studi harus diperluas, '
                     'diperlukan protokol baru dan sumber status kehamilan/biomarker tambahan, atau harmonisasi beberapa '
                     'siklus dengan rancangan survei eksplisit, bukan perluasan otomatis di notebook ini.\n\n'+references)
        (self.out/'cohort_feasibility_audit.md').write_text(feasibility,encoding='utf-8')
        self.table(pd.DataFrame(self.figures),'figure_interpretations',limit=8)
        save_json(self.out/'visual_text_inventory.json',self.visual_texts)
        display(Markdown(overview+'\n\n'+chapter3+chapter4+question_text))
        self.manifest=write_manifest(self.root)
        bundle=load_experiment_bundle(self.root)
        assert 'test_raw' not in bundle and 'monitoring_raw' not in bundle and 'pipeline' not in bundle
        assert np.array_equal(bundle['training_raw'].SEQN,self.train.SEQN.to_numpy())
        for scenario in ['iid','noniid']: validate_partition(bundle[scenario]['clients'],bundle['training_raw'].SEQN)
        save_json(self.out/'notebook02_compatibility.json',{'status':'PASS','contract_version':2,'test_loaded':False,'monitoring_loaded':False,
                  'training_raw_shape':list(bundle['training_raw'].shape),'final_preprocessing_fitted':False,
                  'manifest_entries_verified':len(self.manifest),'resplit_or_refit':False})
        display(Markdown(f'**Verifikasi antarmuka Notebook02:** PASS; {len(self.manifest)} hash diverifikasi, training mentah dan partisi dimuat ulang, tanpa membuka monitoring/test atau fitting preprocessing.'))
