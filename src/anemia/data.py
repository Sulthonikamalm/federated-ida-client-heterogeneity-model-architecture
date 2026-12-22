"""Shared, deterministic preparation and verified Notebook 02 interface.

Only training records are exposed for EDA. Sealing is a procedural separation,
not encryption or an access-control/privacy guarantee.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FILES = ['DEMO_J', 'CBC_J', 'FERTIN_J', 'HSCRP_J']
EXPECTED = {
    'DEMO_J': ['SEQN', 'RIDAGEYR', 'RIAGENDR', 'RIDEXPRG', 'RIDSTATR', 'SDDSRVYR', 'WTMEC2YR', 'WTINT2YR', 'SDMVPSU', 'SDMVSTRA'],
    'CBC_J': ['SEQN', 'LBXRBCSI', 'LBXHGB', 'LBXHCT', 'LBXMCVSI', 'LBXMCHSI', 'LBXMC', 'LBXRDW', 'LBXWBCSI', 'LBXPLTSI', 'LBXMPSI'],
    'FERTIN_J': ['SEQN', 'LBXFER', 'LBDFERSI'],
    'HSCRP_J': ['SEQN', 'LBXHSCRP', 'LBDHRPLC'],
}
UNITS = {'SEQN': 'identifier', 'RIDAGEYR': 'tahun', 'RIAGENDR': 'kode', 'RIDEXPRG': 'kode',
         'LBXRBCSI': 'million cells/uL', 'LBXHGB': 'g/dL', 'LBXHCT': '%', 'LBXMCVSI': 'fL',
         'LBXMCHSI': 'pg', 'LBXMC': 'g/dL', 'LBXRDW': '%', 'LBXWBCSI': '1000 cells/uL',
         'LBXPLTSI': '1000 cells/uL', 'LBXMPSI': 'fL', 'LBXFER': 'ng/mL', 'LBDFERSI': 'ug/L', 'LBXHSCRP': 'mg/L'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def read_xpt_source(path, expected_columns):
    """Shared SAS Transport reader with verified columns and participant integrity."""
    path=Path(path)
    if not path.is_file(): raise FileNotFoundError(f'File NHANES asli diperlukan: {path}')
    try:
        d=pd.read_sas(path,format='xport')
    except Exception as exc:
        raise RuntimeError(f'Gagal membaca SAS Transport {path.name}: {exc}') from exc
    absent=sorted(set(expected_columns)-set(d.columns))
    if absent: raise ValueError(f'{path.name}: kolom wajib tidak ditemukan: {absent}')
    if d.SEQN.isna().any() or not np.isfinite(d.SEQN).all() or not d.SEQN.eq(d.SEQN.round()).all():
        raise ValueError(f'{path.name}: SEQN kosong/nonfinite/noninteger.')
    if d.SEQN.duplicated().any(): raise ValueError(f'{path.name}: SEQN berulang; merge one-to-one tidak layak.')
    d['SEQN']=d.SEQN.astype('int64')
    return d


def save_json(path, value):
    def convert(x):
        if isinstance(x, (np.integer, np.bool_)): return x.item()
        if isinstance(x, np.floating): return None if not np.isfinite(x) else x.item()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x).__name__)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=convert, allow_nan=False), encoding='utf-8')


def label_components(frame, config):
    """Complete biomarkers required even if Boolean AND could otherwise be false.

    Missing/invalid biomarkers and unknown female pregnancy remain uncertain.
    Hb is deliberately unadjusted for smoking/elevation: neither is in four files.
    """
    d = frame.copy()
    d['hb_cutoff'] = d.RIAGENDR.map({1: config['hb_male_g_dl'], 2: config['hb_female_g_dl']})
    d['inflamed'] = pd.Series(pd.NA, index=d.index, dtype='boolean')
    crp_valid = d.LBXHSCRP.notna() & np.isfinite(d.LBXHSCRP) & d.LBXHSCRP.ge(0)
    d.loc[crp_valid, 'inflamed'] = d.loc[crp_valid, 'LBXHSCRP'].gt(config['crp_inflammation_mg_l'])
    d['ferritin_cutoff'] = np.where(d.inflamed.fillna(False), config['ferritin_inflammation_ug_l'], config['ferritin_no_inflammation_ug_l'])
    d.loc[~crp_valid, 'ferritin_cutoff'] = np.nan
    valid = d.RIDAGEYR.between(config['age_min'], config['age_max']) & d.RIAGENDR.isin([1, 2])
    valid &= d.RIAGENDR.eq(1) | d.RIDEXPRG.eq(config['female_pregnancy_required_code'])
    for variable in ['LBXHGB', 'LBXFER']:
        valid &= d[variable].notna() & np.isfinite(d[variable]) & d[variable].gt(0)
    valid &= crp_valid
    d['anemia'] = pd.Series(pd.NA, index=d.index, dtype='boolean')
    d['iron_deficient'] = pd.Series(pd.NA, index=d.index, dtype='boolean')
    d.loc[valid, 'anemia'] = d.loc[valid, 'LBXHGB'].lt(d.loc[valid, 'hb_cutoff'])
    d.loc[valid, 'iron_deficient'] = d.loc[valid, 'LBXFER'].lt(d.loc[valid, 'ferritin_cutoff'])
    d['IDA'] = (d.anemia & d.iron_deficient).astype('Int64')
    return d


def make_splits(cohort, config):
    """Unique participants only. Repeated records are rejected rather than leaked."""
    assert cohort.SEQN.is_unique, 'Repeated SEQN: use a separately approved group-aware protocol.'
    counts = cohort.IDA.value_counts()
    if len(counts) != 2 or counts.min() < 3:
        raise ValueError('Dua kelas dan >=3 peserta per kelas diperlukan untuk split stratifikasi tiga bagian. Tidak ada fallback diam-diam.')
    ids = np.arange(len(cohort))
    try:
        dev, test = train_test_split(ids, test_size=config['test_fraction'], random_state=config['seed'], stratify=cohort.IDA.astype(int))
        train, monitor = train_test_split(dev, test_size=config['monitoring_fraction_of_development'], random_state=config['seed'], stratify=cohort.iloc[dev].IDA.astype(int))
    except ValueError as exc:
        raise ValueError('Stratifikasi tidak layak; tinjau protokol sebelum eksperimen.') from exc
    positions = {'training': sorted(train.tolist()), 'monitoring': sorted(monitor.tolist()), 'test': sorted(test.tolist())}
    sets = [set(v) for v in positions.values()]
    assert all(not (a & b) for a, b in combinations(sets, 2))
    assert set.union(*sets) == set(ids)
    return {name: {'cohort_positions': pos, 'SEQN': cohort.iloc[pos].SEQN.astype(int).tolist(),
                   'original_demo_indices': cohort.iloc[pos].original_demo_index.astype(int).tolist()} for name, pos in positions.items()}


def validate_partition(partition, train_ids):
    entries = [int(i) for ids in partition.values() for i in ids]
    assert len(entries) == len(set(entries)), 'Client overlap.'
    assert set(entries) == set(map(int, train_ids)), 'Client coverage mismatch.'
    assert all(len(ids) > 0 for ids in partition.values()), 'Empty client.'


def iid_partition(training, config):
    rng = np.random.default_rng(config['seed'])
    clients = {str(i): [] for i in range(config['clients'])}
    # Rotate remainder allocation across classes to keep sizes within one.
    offset = 0
    for label in sorted(training.IDA.unique()):
        ids = rng.permutation(training.loc[training.IDA.eq(label), 'SEQN'].astype(int))
        for j, sample in enumerate(ids):
            clients[str((offset + j) % config['clients'])].append(int(sample))
        offset = (offset + len(ids)) % config['clients']
    clients = {k: sorted(v) for k, v in clients.items()}
    validate_partition(clients, training.SEQN)
    return clients


def dirichlet_partition(training, config):
    rng = np.random.default_rng(config['seed'])
    k = config['clients']
    if len(training) < k * config['minimum_client_size']:
        raise ValueError('Training terlalu kecil untuk minimum client yang ditetapkan.')
    attempts = []
    for attempt in range(1, config['maximum_partition_attempts'] + 1):
        clients = {str(i): [] for i in range(k)}
        draws = {}
        for label in sorted(training.IDA.unique()):
            ids = rng.permutation(training.loc[training.IDA.eq(label), 'SEQN'].astype(int))
            p = rng.dirichlet(np.repeat(config['dirichlet_alpha'], k))
            # Explicit multinomial rounding: sample allocations, then disjoint slices.
            sizes = rng.multinomial(len(ids), p)
            draws[str(int(label))] = {'sampled_proportions': p.tolist(), 'allocated_counts': sizes.tolist()}
            for i, group in enumerate(np.split(ids, np.cumsum(sizes)[:-1])):
                clients[str(i)].extend(map(int, group))
        sizes = [len(v) for v in clients.values()]
        accepted = min(sizes) >= config['minimum_client_size']
        attempts.append({'attempt': attempt, 'sizes': sizes, 'accepted': accepted, 'class_draws': draws})
        if accepted:
            clients = {k: sorted(v) for k, v in clients.items()}
            validate_partition(clients, training.SEQN)
            return clients, {'seed': config['seed'], 'alpha': config['dirichlet_alpha'], 'attempts': attempts,
                             'single_class_clients_allowed': True, 'rounding': 'multinomial'}
    raise RuntimeError('Batas percobaan Dirichlet tercapai; jangan mengganti seed tanpa revisi protokol.')


def create_pipeline(config):
    numeric = [x for x in config['features'] if x != 'RIAGENDR']
    numeric_pipe = Pipeline([('imputer', SimpleImputer(strategy='median', keep_empty_features=True)), ('scaler', StandardScaler())])
    sex_pipe = Pipeline([('encoder', OneHotEncoder(categories=[[1., 2.]], drop='if_binary', handle_unknown='error', sparse_output=False))])
    return ColumnTransformer([('numeric', numeric_pipe, numeric), ('sex', sex_pipe, ['RIAGENDR'])], verbose_feature_names_out=True)


def partition_summary(training, clients, config):
    indexed = training.set_index('SEQN')
    rows = []
    for name, ids in clients.items():
        d = indexed.loc[ids]
        n, positive = len(d), int(d.IDA.sum())
        rows.append({'client': name, 'n': n, 'IDA': positive, 'non_IDA': n-positive, 'positive_ratio': positive/n,
                     'negative_ratio': 1-positive/n, 'minority_count': min(positive, n-positive),
                     'single_class': d.IDA.nunique() == 1, 'estimated_batches': math.ceil(n/config['batch_size']),
                     'minimum_size_ok': n >= config['minimum_client_size'], 'age_mean': d.RIDAGEYR.mean(),
                     'female_ratio': d.RIAGENDR.eq(2).mean()})
    return pd.DataFrame(rows)


def prepare(root):
    root = Path(root).resolve()
    config = json.loads((root/'configs/eda_protocol.json').read_text())
    paths = {name: root/'data/raw'/f'{name}.xpt' for name in FILES}
    missing = [str(v.relative_to(root)) for v in paths.values() if not v.is_file()]
    if missing:
        raise FileNotFoundError('File NHANES asli diperlukan (tidak memakai substitusi sintetis): '+', '.join(missing))
    for directory in ['data/processed', 'data/splits', 'results/figures/eda', 'results/reports/eda', 'results/metrics']:
        (root/directory).mkdir(parents=True, exist_ok=True)
    reports = root/'results/reports/eda'
    fingerprint = {name: digest(path) for name, path in paths.items()}
    protocol_hash = stable_hash(config)
    lock_path = root/'data/splits/candidate_preparation_lock.json'
    if lock_path.exists():
        lock = json.loads(lock_path.read_text())
        if lock['config_sha256'] != protocol_hash or lock['raw_sha256'] != fingerprint:
            raise RuntimeError('Protokol/data berbeda dari lock. Gunakan versi/checkout penelitian baru; split lama tidak boleh ditimpa.')
    raw, source_audit, provenance_files, schema_rows = {}, [], [], []
    for name, path in paths.items():
        d = read_xpt_source(path, EXPECTED[name])
        absent = sorted(set(EXPECTED[name]) - set(d.columns))
        if absent: raise ValueError(f'{name}: kolom wajib tidak ditemukan: {absent}')
        if d.SEQN.isna().any() or not np.isfinite(d.SEQN).all() or not d.SEQN.eq(d.SEQN.round()).all():
            raise ValueError(f'{name}: SEQN kosong/nonfinite/noninteger.')
        if d.SEQN.duplicated().any(): raise ValueError(f'{name}: SEQN berulang; merge one-to-one tidak layak.')
        d['SEQN'] = d.SEQN.astype('int64')
        raw[name] = d
        for var in d.columns:
            schema_rows.append({'source': name, 'variable': var, 'dtype': str(d[var].dtype),
                                'missing_n': int(d[var].isna().sum()), 'missing_pct': d[var].isna().mean()*100,
                                'expected': var in EXPECTED[name],
                                'note': 'raw availability only; empirical distributions restricted to training'})
        source_audit.append({'source': name, 'rows': len(d), 'columns': len(d.columns), 'unique_SEQN': d.SEQN.nunique(),
                             'duplicate_SEQN': int(d.SEQN.duplicated().sum()), 'duplicate_rows': int(d.duplicated().sum()),
                             'missing_cells': int(d.isna().sum().sum()), 'missing_pct': d.isna().to_numpy().mean()*100,
                             'expected_missing': ', '.join(absent), 'not_used_in_primary_protocol': ', '.join(sorted(set(d.columns)-set(EXPECTED[name])))})
        provenance_files.append({'name': path.name, 'bytes': path.stat().st_size, 'sha256': fingerprint[name], 'rows': len(d),
                                 'columns': len(d.columns), 'read_status': 'success',
                                 'documentation_url': f'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{name}.htm',
                                 'official_download_url': f'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{name}.xpt',
                                 'actual_download_date': 'unknown_user_supplied', 'cycle': '2017-2018'})
    assert raw['DEMO_J'].SDDSRVYR.eq(10).all(), 'Siklus selain NHANES 2017-2018.'
    demo_ids = set(raw['DEMO_J'].SEQN)
    assert all(set(d.SEQN) <= demo_ids for d in raw.values()), 'ID lab di luar DEMO.'
    joined = raw['DEMO_J'].copy().rename_axis('original_demo_index').reset_index()
    joined['present_DEMO_J'] = True
    for name in FILES[1:]:
        d = raw[name].assign(**{f'present_{name}': True})
        joined = joined.merge(d, on='SEQN', how='left', validate='one_to_one')
        joined[f'present_{name}'] = joined[f'present_{name}'].eq(True)
    assert len(joined) == len(raw['DEMO_J']) and joined.SEQN.is_unique
    source_counts = []
    for n in range(1, len(FILES)+1):
        for combo in combinations(FILES, n):
            source_counts.append({'sources': ' ∩ '.join(combo), 'participants': len(set.intersection(*(set(raw[x].SEQN) for x in combo)))})
    pd.DataFrame(source_counts).to_csv(reports/'participant_matching.csv', index=False)
    # EDA observes invalid predictors without replacing or imputing values.
    lab_features = [x for x in config['features'] if x.startswith('LBX')]
    quality_rows = []
    for feature in lab_features:
        invalid = joined[feature].notna() & (~np.isfinite(joined[feature]) | joined[feature].le(0))
        quality_rows.append({'feature': feature, 'invalid_nonpositive_or_nonfinite': int(invalid.sum()), 'action': 'audit_only_no_value_replacement'})
    pd.DataFrame(quality_rows).to_csv(reports/'deterministic_value_validation.csv', index=False)
    ferritin_pairs = joined[['LBXFER', 'LBDFERSI']].dropna()
    assert np.allclose(ferritin_pairs.LBXFER, ferritin_pairs.LBDFERSI, rtol=.005, atol=.01), 'Konversi ferritin CDC tidak konsisten.'
    # Mutually exclusive, ordered exclusion reasons. All counts are eligibility audits.
    remaining = pd.Series(True, index=joined.index)
    history = [('DEMO awal', remaining.copy(), pd.Series(False, index=joined.index))]
    reason = pd.Series('included', index=joined.index)
    attrition = [{'stage': 'DEMO awal', 'n_before': len(joined), 'excluded': 0, 'remaining': len(joined), 'loss_pct_previous': 0., 'loss_pct_initial': 0.}]
    def exclude(stage, fail):
        nonlocal remaining
        before = int(remaining.sum())
        removed = remaining & fail.fillna(True)
        reason.loc[removed] = stage
        remaining &= ~removed
        history.append((stage, remaining.copy(), removed.copy()))
        attrition.append({'stage': stage, 'n_before': before, 'excluded': int(removed.sum()), 'remaining': int(remaining.sum()),
                          'loss_pct_previous': 100*removed.sum()/before if before else 0., 'loss_pct_initial': 100*removed.sum()/len(joined)})
    exclude('Di luar usia 20–44', ~joined.RIDAGEYR.between(config['age_min'], config['age_max']))
    exclude('Tidak diperiksa MEC / sex tidak valid', joined.RIDSTATR.ne(2) | ~joined.RIAGENDR.isin([1, 2]))
    exclude('Hamil', joined.RIAGENDR.eq(2) & joined.RIDEXPRG.eq(1))
    exclude('Status kehamilan tidak pasti/kosong', joined.RIAGENDR.eq(2) & ~joined.RIDEXPRG.isin([1, 2]))
    exclude('Hb tidak tersedia', joined.LBXHGB.isna())
    exclude('Ferritin tidak tersedia', joined.LBXFER.isna())
    exclude('CRP tidak tersedia: label uncertain', joined.LBXHSCRP.isna())
    invalid_label = (~np.isfinite(joined.LBXHGB) | joined.LBXHGB.le(0) | ~np.isfinite(joined.LBXFER) | joined.LBXFER.le(0)
                     | ~np.isfinite(joined.LBXHSCRP) | joined.LBXHSCRP.lt(0))
    exclude('Biomarker label tidak valid', invalid_label)
    cohort = label_components(joined.loc[remaining], config).sort_values('SEQN').reset_index(drop=True)
    if cohort.empty: raise ValueError('Cohort kosong setelah kriteria inklusi; hasil empiris tidak dapat dihitung.')
    assert cohort.IDA.notna().all()
    cohort['IDA'] = cohort.IDA.astype('int64')
    splits = make_splits(cohort, config)
    split_hash = stable_hash(splits)
    if lock_path.exists():
        assert lock['split_ids_sha256'] == split_hash, 'Split berubah dari lock.'
    else:
        save_json(lock_path, {'config_sha256': protocol_hash, 'raw_sha256': fingerprint, 'split_ids_sha256': split_hash,
                              'scientific_approval': config['scientific_approval'], 'final_protocol_frozen': False,
                              'purpose': 'Candidate reproducibility only; scientific finalization awaits complete cohort audit review.'})
    split_doc = {'schema_version': 1, 'protocol_version': config['version'], 'config_sha256': protocol_hash,
                 'seed': config['seed'], 'index_semantics': 'cohort_positions are 0-based; original_demo_indices preserved',
                 'splits': splits, 'split_ids_sha256': split_hash}
    split_path = root/'data/splits/splits.json'
    if split_path.exists():
        assert json.loads(split_path.read_text()) == split_doc, 'Existing split document changed.'
    else:
        save_json(split_path, split_doc)
    pd.DataFrame(attrition).to_csv(reports/'cohort_attrition.csv', index=False)
    audit = joined[['SEQN', 'original_demo_index', 'RIDAGEYR', 'RIAGENDR', 'RIDEXPRG']].copy()
    audit['included'] = remaining
    audit['exclusion_reason'] = reason
    for source in FILES: audit[f'present_{source}'] = joined[f'present_{source}']
    # Participant-level audit is a preparation artifact; do not display held-out rows.
    audit.to_csv(reports/'cohort_audit.csv', index=False)
    components = label_components(joined, config)
    in_label_scope = joined.RIDAGEYR.between(config['age_min'], config['age_max']) & joined.RIAGENDR.isin([1, 2])
    in_label_scope &= joined.RIAGENDR.eq(1) | joined.RIDEXPRG.eq(2)
    known = components.IDA.notna()
    target_trace = []
    for stage, kept, removed in history:
        target_trace.append({'stage': stage, 'remaining_n': int(kept.sum()),
                             'assessable_under_candidate_definition': int((kept & known).sum()),
                             'known_IDA_remaining': int((kept & components.IDA.eq(1).fillna(False)).sum()),
                             'known_non_IDA_remaining': int((kept & components.IDA.eq(0).fillna(False)).sum()),
                             'unresolved_within_label_scope': int((kept & in_label_scope & ~known).sum()),
                             'outside_label_scope': int((kept & ~in_label_scope).sum()),
                             'removed_known_IDA': int((removed & components.IDA.eq(1).fillna(False)).sum()),
                             'removed_unresolved_within_scope': int((removed & in_label_scope & ~known).sum()),
                             'interpretation': 'Known counts only; IDA among missing biomarkers or outside cohort is not identifiable, not zero.'})
    target_trace = pd.DataFrame(target_trace)
    target_trace.to_csv(reports/'cohort_target_trace.csv', index=False)
    # Requested pre-finalization feasibility audit; no held-out class counts displayed separately.
    class_audit = cohort.IDA.value_counts().reindex([0, 1], fill_value=0).rename_axis('IDA').reset_index(name='n')
    class_audit['pct'] = class_audit.n / len(cohort) * 100
    class_audit['scope'] = 'candidate_cohort_pre_finalization_feasibility_only'
    class_audit.to_csv(reports/'cohort_label_distribution.csv', index=False)
    availability_rows = []
    for scope, subset in [('all_DEMO', joined), ('age_20_44', joined.loc[joined.RIDAGEYR.between(config['age_min'], config['age_max'])])]:
        for sex, group in [('all', subset), ('male', subset.loc[subset.RIAGENDR.eq(1)]), ('female', subset.loc[subset.RIAGENDR.eq(2)])]:
            for variable in ['LBXHGB', 'LBXFER', 'LBXHSCRP', 'RIDEXPRG']:
                availability_rows.append({'scope': scope, 'sex': sex, 'variable': variable, 'n': len(group),
                                          'missing': int(group[variable].isna().sum()),
                                          'missing_pct': group[variable].isna().mean()*100 if len(group) else None,
                                          'note': 'RIDEXPRG missing in males is structural; not an exclusion'})
    availability_audit = pd.DataFrame(availability_rows)
    availability_audit.to_csv(reports/'eligibility_missingness_audit.csv', index=False)
    pregnancy_rows = []
    for scope, subset in [('all_DEMO', joined), ('age_20_44', joined.loc[joined.RIDAGEYR.between(config['age_min'], config['age_max'])])]:
        for sex, code in [('male', 1), ('female', 2)]:
            group = subset.loc[subset.RIAGENDR.eq(code)]
            pregnancy_rows.append({'scope': scope, 'sex': sex, 'n': len(group),
                                   'pregnant_code_1': int(group.RIDEXPRG.eq(1).sum()),
                                   'not_pregnant_code_2': int(group.RIDEXPRG.eq(2).sum()),
                                   'uncertain_code_3': int(group.RIDEXPRG.eq(3).sum()),
                                   'missing': int(group.RIDEXPRG.isna().sum()),
                                   'interpretation': 'not applicable; missing never excludes males' if code == 1 else 'public pregnancy status only ages20–44'})
    pregnancy_audit = pd.DataFrame(pregnancy_rows)
    pregnancy_audit.to_csv(reports/'pregnancy_status_audit.csv', index=False)
    source_audit = pd.DataFrame(source_audit)
    source_audit.to_csv(reports/'raw_source_audit.csv', index=False)
    pd.DataFrame(schema_rows).to_csv(reports/'raw_schema_availability.csv', index=False)
    code_hashes = {str(p.relative_to(root)): digest(p) for folder in ['src', 'scripts', 'configs'] for p in sorted((root/folder).rglob('*')) if p.suffix in ['.py', '.json']}
    versions = {m: importlib.metadata.version(m) for m in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib', 'seaborn', 'joblib', 'nbformat', 'nbclient', 'tabulate']}
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True)
    docs_path = root/'docs/sources/documentation_provenance.json'
    provenance = {'processed_at_utc': datetime.now(timezone.utc).isoformat(), 'python': sys.version, 'os': platform.platform(),
                  'machine': platform.machine(), 'libraries': versions, 'seed': config['seed'], 'config_sha256': protocol_hash,
                  'protocol_version': config['version'], 'code_sha256': code_hashes, 'git_head': git.stdout.strip() if git.returncode == 0 else None,
                  'git_scope_note': 'Parent repository HEAD may predate this uncommitted research project; code hashes are authoritative.',
                  'files': provenance_files, 'documentation': json.loads(docs_path.read_text()) if docs_path.exists() else []}
    save_json(reports/'dataset_provenance.json', provenance)
    scope = json.loads((root/'configs/eda_scope.json').read_text())
    assert scope['split_seed'] == scope['partition_seed'] == config['seed'] == 42
    provenance['eda_scope'] = scope
    save_json(reports/'dataset_provenance.json', provenance)
    # Sealed raw test is written without exploration. Only training is returned.
    for name, info in splits.items():
        destination = root/f'data/processed/{name}_raw.csv'
        if not destination.exists():
            cohort.iloc[info['cohort_positions']].to_csv(destination, index=False)
    train = cohort.iloc[splits['training']['cohort_positions']].copy().reset_index(drop=True)
    train_ids = set(train.SEQN)
    train_raw = {name: d.loc[d.SEQN.isin(train_ids)].copy() for name, d in raw.items()}
    # Inclusion comparison excludes EVERY held-out eligible person.
    excluded = joined.loc[~remaining].copy()
    # Keep only availability/demography of excluded records for selection-bias audit.
    excluded = excluded[['RIDAGEYR', 'RIAGENDR', 'RIDEXPRG', 'RIDSTATR', 'LBXHGB', 'LBXFER', 'LBXHSCRP']].copy()
    return {'root': root, 'config': config, 'scope': scope, 'reports': reports, 'training': train, 'raw_training': train_raw,
            'source_audit': source_audit, 'matching': pd.DataFrame(source_counts), 'attrition': pd.DataFrame(attrition),
            'splits': split_doc, 'excluded': excluded, 'provenance': provenance,
            'cohort_class_audit': class_audit, 'availability_audit': availability_audit, 'pregnancy_audit': pregnancy_audit, 'target_trace': target_trace,
            'eligibility_availability': joined[['RIDAGEYR', 'RIAGENDR', 'RIDEXPRG', 'LBXFER', 'RIDSTATR']].assign(included=remaining)}


def export_preprocessing(context):
    """Deprecated entry point deliberately prevents EDA from fitting final transforms."""
    raise RuntimeError('EDA-only: fitting/export preprocessing final ditunda ke Notebook 02 setelah protokol disetujui.')


def write_manifest(root):
    root = Path(root)
    tracked = []
    for folder in ['data/raw', 'data/processed', 'data/splits', 'configs', 'docs', 'scripts', 'tests']:
        tracked.extend(p for p in (root/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for p in sorted((root/'src/anemia').glob('*.py')): tracked.append(p)
    tracked.append(root/'requirements-eda.txt')
    manifest = {str(p.relative_to(root)).replace('\\', '/'): digest(p) for p in sorted(tracked)}
    save_json(root/'results/reports/eda/artifact_manifest.json', manifest)
    return manifest


def load_experiment_bundle(root, final_evaluation=False, include_monitoring=False):
    """Contract v2: verify and return raw preparation artifacts, never fit or resplit.

    Default returns training only. Notebook 02 must fit its own approved pipeline
    on training. Neither monitoring nor test is opened during EDA compatibility QA.
    """
    root = Path(root)
    manifest = json.loads((root/'results/reports/eda/artifact_manifest.json').read_text())
    for relative, expected in manifest.items():
        if not (root/relative).is_file() or digest(root/relative) != expected:
            raise ValueError(f'Artifact hash mismatch: {relative}')
    result = {'config': json.loads((root/'configs/eda_protocol.json').read_text()),
              'scope': json.loads((root/'configs/eda_scope.json').read_text()),
              'splits': json.loads((root/'data/splits/splits.json').read_text()),
              'features': json.loads((root/'data/processed/feature_names.json').read_text()), 'contract_version': 2}
    for scenario in ['iid', 'noniid']:
        result[scenario] = json.loads((root/f'data/splits/{scenario}_clients.json').read_text())
    for split in ['training'] + (['monitoring'] if include_monitoring else []) + (['test'] if final_evaluation else []):
        data = pd.read_csv(root/f'data/processed/{split}_raw.csv')
        assert data.SEQN.astype(int).tolist() == result['splits']['splits'][split]['SEQN'], 'Raw row order mismatch.'
        result[split+'_raw'] = data
    return result
