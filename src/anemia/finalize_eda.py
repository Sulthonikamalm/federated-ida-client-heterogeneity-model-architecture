"""Record the user-approved cohort decision without changing locked data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from .data import digest, save_json, write_manifest


def finalize_notebook_01(eda):
    root,out=eda.root,eda.out
    selection=json.loads((root/'configs/main_cohort.json').read_text(encoding='utf-8'))
    assert selection['main_cohort']=='A' and selection['cohort_selection_status']=='APPROVED_BY_USER'
    assert not any(selection[k] for k in ['fit_final_preprocessing','train_models','evaluate_models','notebook_02_authorized'])
    expected=selection['expected_counts']
    split=eda.c['splits']['splits']
    groups=[set(v['SEQN']) for v in split.values()]
    assert all(not a&b for i,a in enumerate(groups) for b in groups[i+1:])
    assert sum(map(len,groups))==len(set.union(*groups))==expected['participants']
    assert all(len(split[k]['SEQN'])==expected[k] for k in ['training','monitoring','test'])
    assert len(eda.train)==expected['training'] and int(eda.train.IDA.sum())==expected['training_IDA']
    classes=eda.c['cohort_class_audit'].set_index('IDA')
    assert int(classes.loc[1,'n'])==expected['IDA'] and int(classes.loc[0,'n'])==expected['non_IDA']
    protected=json.loads((root/selection['protected_inputs']).read_text())
    actual={p:digest(root/p) for p in protected}
    assert actual==protected,'Locked inputs changed during finalization.'
    old_tables=json.loads((root/'results/archive/eda_v3_before_cohort_A_finalization/preserved_empirical_tables.json').read_text())
    assert all(digest(root/p)==h for p,h in old_tables.items()),'Empirical result table changed.'
    # Independent vector audit on permitted training only; no held-out values read.
    t=eda.train
    assert t.RIDAGEYR.between(20,44).all()
    assert t.loc[t.RIAGENDR.eq(2),'RIDEXPRG'].eq(2).all()
    assert np.isfinite(t[['LBXHGB','LBXFER','LBXHSCRP']]).all().all()
    assert t.LBXHGB.gt(0).all() and t.LBXFER.gt(0).all() and t.LBXHSCRP.ge(0).all()
    hb=np.where(t.RIAGENDR.eq(1),13.,12.)
    fer=np.where(t.LBXHSCRP.gt(5),70.,15.)
    independent=((t.LBXHGB.to_numpy()<hb)&(t.LBXFER.to_numpy()<fer)).astype(int)
    assert np.array_equal(independent,t.IDA.to_numpy())
    audit=pd.read_csv(out/'clinical_label_audit.csv')
    assert set(audit.SEQN)==set(t.SEQN) and len(audit)==len(t)
    assert audit.sort_values('SEQN').IDA.tolist()==t.sort_values('SEQN').IDA.tolist()
    forbidden=set(eda.cfg['forbidden_predictors'])
    assert not set(eda.features)&forbidden
    leakage=json.loads((out/'leakage_audit.json').read_text())
    assert leakage['status']=='PASS' and not leakage['forbidden_overlap']
    assert not leakage['final_preprocessing_fitted'] and not leakage['imputation_performed']
    checks={
        'protected_inputs':{'status':'PASS','scope':f'{len(actual)} raw/data/split/config SHA-256 fingerprints unchanged'},
        'empirical_tables':{'status':'PASS','scope':f'{len(old_tables)} existing empirical CSV fingerprints unchanged'},
        'fixed_split':{'status':'PASS','scope':'1260/140/351; zero ID overlap; existing indices and partitions unchanged'},
        'clinical_label_implementation':{'status':'PASS','scope':'Independent vector reconstruction and full training audit CSV match; strict Hb/ferritin thresholds and CRP >5'},
        'clinical_label_validity':{'status':'WARNING','scope':'CRP without AGP; unadjusted Hb; conditional ferritin recommendation; no clinical external validation'},
        'feature_leakage':{'status':'PASS','scope':'Forbidden component/identified mathematical derivative overlap zero; biological correlation can remain'},
        'heldout_access':{'status':'PASS','scope':'No additional monitoring/test feature or label exploration; structural ID/hash checks only'},
        'cohort_selection':{'status':'PASS','scope':'A explicitly approved by user; B/C retained as sensitivity appendix'},
        'minority_scarcity':{'status':'WARNING','scope':'98 total IDA; 70 training; male training IDA 3; minimum Non-IID IDA 5'},
        'legacy_compatibility':{'status':'BLOCKED','scope':'Comparator source unavailable; no claim of successful old-implementation validation'},
        'notebook_02_and_experiment_protocol':{'status':'PENDING_APPROVAL','scope':'No final preprocessing, training, or model evaluation authorized or performed'}
    }
    save_json(out/'eda_finalization_checks.json',{'main_cohort':'A','status':'FINALIZED_WITH_WARNINGS','checks':checks,
        'protected_input_hashes':actual,'existing_empirical_table_hashes':old_tables,
        'clinical_training_rows_checked':len(t),'clinical_label_mismatches':0,'new_heldout_rows_analyzed':0})
    report=json.loads((out/'experiment_readiness_report.json').read_text())
    report['cohort_selection_status']='APPROVED_BY_USER'
    report['main_cohort_configuration']='configs/main_cohort.json'
    report['eda_finalization_status']='FINALIZED_WITH_WARNINGS'
    report['scientific_status']='BLOCKED_PENDING_EXPERIMENT_PROTOCOL'
    report['cohort_sensitivity']['decision']='A_APPROVED_BY_USER; B_C_APPENDIX_ONLY'
    report['checks'].append({'check':'cohort_selection','status':'PASS','reason':'Cohort A explicitly selected by user; no data/split/partition changes.'})
    save_json(out/'experiment_readiness_report.json',report)
    save_json(root/'results/metrics/eda_integrity_checks.json',report['checks'])
    eda.table(pd.DataFrame(report['checks']),'experiment_readiness_checks')
    justification=(root/'docs/cohort_selection_justification.md').read_text(encoding='utf-8')
    pending=(root/'docs/decisions_before_notebook_02.md').read_text(encoding='utf-8')
    (out/'cohort_selection_report.md').write_text(justification+'\n\n'+pending,encoding='utf-8')
    (out/'decisions_before_notebook_02.md').write_text(pending,encoding='utf-8')
    summary=out/'eda_summary.md'
    content=summary.read_text(encoding='utf-8')
    content='**Keputusan final pemilihan cohort: A disetujui pengguna; 1.751 peserta. B/C hanya lampiran sensitivitas. EDA selesai dengan keterbatasan; protokol eksperimen berikutnya belum disetujui.**\n\n'+content
    summary.write_text(content+'\n\n'+justification+'\n\n'+pending,encoding='utf-8')
    # Historical locked configuration remains evidence, while the decision overlay is authoritative.
    save_json(out/'main_cohort_decision.json',selection)
    write_manifest(root)
    display(Markdown(justification))
    display(Markdown(pending))
    display(Markdown('**Status Notebook 01: FINALIZED_WITH_WARNINGS.** Audit teknis label training, leakage, ID/hash, tabel empiris, dan split lulus. Validitas klinis tetap memiliki keterbatasan; kompatibilitas source lama BLOCKED. QA eksekusi lengkap dan unit test dicatat terpisah pada `eda_final_qa_report.md` setelah verifikasi delivery.'))
    return checks
