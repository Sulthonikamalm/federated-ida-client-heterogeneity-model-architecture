"""Pre-finalization cohort audit; never explores baseline held-out values.

All clinical thresholds come from data.label_components. A/B full cohort label
totals are aggregate arithmetic on the frozen A total and new B participants.
Age/feature comparisons and sex-specific label counts use training A + new B.
Candidate C is not labeled when nonpregnancy cannot be ascertained.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Markdown, display

from .data import EXPECTED, FILES, UNITS, digest, label_components, read_xpt_source, save_json, stable_hash, write_manifest

LABEL_KEYS=['hb_male_g_dl','hb_female_g_dl','ferritin_no_inflammation_ug_l','ferritin_inflammation_ug_l',
            'crp_inflammation_mg_l','require_all_label_biomarkers','female_pregnancy_required_code']


def read_structural_audit(root):
    """Read original XPT, build one-to-one table and count-only eligibility flags.

    This function does not construct outcomes or calculate any held-out feature
    distribution. The returned source table is filtered by the caller before
    clinical labeling and descriptive comparison.
    """
    root=Path(root)
    frames={name:read_xpt_source(root/'data/raw'/f'{name}.xpt',EXPECTED[name]) for name in FILES}
    d=frames['DEMO_J'].copy()
    assert d.SDDSRVYR.eq(10).all()
    for name in FILES[1:]:
        assert set(frames[name].SEQN)<=set(d.SEQN)
        d=d.merge(frames[name],on='SEQN',how='left',validate='one_to_one')
    assert len(d)==len(frames['DEMO_J']) and d.SEQN.is_unique
    return d


def candidate_eligibility(d, spec, name):
    """Rules audit only; biomarker availability/validity is not outcome labeling."""
    remaining=pd.Series(True,index=d.index)
    rows=[{'candidate':name,'stage':'DEMO awal','n_before':len(d),'excluded':0,'remaining':len(d),'loss_pct_previous':0.}]
    def exclude(stage,fail):
        nonlocal remaining
        before=int(remaining.sum()); removed=remaining&fail.fillna(True)
        remaining &= ~removed
        rows.append({'candidate':name,'stage':stage,'n_before':before,'excluded':int(removed.sum()),
                     'remaining':int(remaining.sum()),'loss_pct_previous':100*removed.sum()/before if before else 0.})
    age=(d.RIAGENDR.eq(1)&d.RIDAGEYR.between(spec['male_age_min'],spec['male_age_max']))
    age|=(d.RIAGENDR.eq(2)&d.RIDAGEYR.between(spec['female_age_min'],spec['female_age_max']))
    exclude('Di luar cakupan usia/sex kandidat',~age)
    nominal=remaining.copy()
    exclude('Tidak diperiksa MEC / sex tidak valid',d.RIDSTATR.ne(2)|~d.RIAGENDR.isin([1,2]))
    exclude('Hamil',d.RIAGENDR.eq(2)&d.RIDEXPRG.eq(1))
    exclude('Status kehamilan tidak pasti/kosong',d.RIAGENDR.eq(2)&~d.RIDEXPRG.isin([1,2]))
    for variable,label in [('LBXHGB','Hb tidak tersedia'),('LBXFER','Ferritin tidak tersedia'),('LBXHSCRP','CRP tidak tersedia: label uncertain')]:
        exclude(label,d[variable].isna())
    invalid=(~np.isfinite(d.LBXHGB)|d.LBXHGB.le(0)|~np.isfinite(d.LBXFER)|d.LBXFER.le(0)
             |~np.isfinite(d.LBXHSCRP)|d.LBXHSCRP.lt(0))
    exclude('Biomarker label tidak valid',invalid)
    return remaining,pd.DataFrame(rows),nominal


def label_allowed_participants(frame, config, forbidden_ids):
    """Fail closed if any baseline monitoring/test record reaches label analysis."""
    assert not set(frame.SEQN)&set(forbidden_ids),'Held-out row passed to cohort sensitivity label analysis.'
    extended=dict(config,age_max=59)
    assert all(extended[k]==config[k] for k in LABEL_KEYS)
    out=label_components(frame,extended)
    assert out.IDA.notna().all(),'Unknown biomarker/eligibility must not be forced to non-IDA.'
    out['IDA']=out.IDA.astype('int64')
    return out


def function_ast(path,name):
    tree=ast.parse(Path(path).read_text(encoding='utf-8'))
    return ast.dump(next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name==name),include_attributes=False)


def run_cohort_sensitivity(eda):
    root,out,cfg=eda.root,eda.out,eda.cfg
    spec=json.loads((root/'configs/cohort_sensitivity.json').read_text())
    archive=root/'results/archive/eda_v2_before_cohort_sensitivity'
    protected=json.loads((archive/'protected_inputs.json').read_text())
    before={relative:digest(root/relative) for relative in protected}
    assert before==protected,'Protected baseline artifact differs before sensitivity audit.'
    split=eda.c['splits']['splits']
    training_ids=set(split['training']['SEQN'])
    heldout=set(split['monitoring']['SEQN'])|set(split['test']['SEQN'])
    baseline_ids=training_ids|heldout
    raw=read_structural_audit(root)
    a_mask,a_flow,a_nominal=candidate_eligibility(raw,spec['candidates']['A'],'A')
    b_mask,b_flow,b_nominal=candidate_eligibility(raw,spec['candidates']['B'],'B')
    assert set(raw.loc[a_mask,'SEQN'])==baseline_ids,'Original XPT do not reproduce baseline eligibility IDs.'
    assert (a_mask<=b_mask).all(),'A must be an eligibility subset of B.'
    eda.table(pd.concat([a_flow,b_flow],ignore_index=True),'cohort_sensitivity_attrition',limit=25)

    # Filter out ALL baseline held-out records BEFORE calling clinical label logic.
    fresh_training=label_allowed_participants(raw.loc[raw.SEQN.isin(training_ids)].copy(),cfg,heldout).sort_values('SEQN')
    stored_training=eda.train.sort_values('SEQN')
    assert fresh_training.SEQN.tolist()==stored_training.SEQN.tolist()
    assert fresh_training.IDA.tolist()==stored_training.IDA.tolist()
    np.testing.assert_allclose(fresh_training[cfg['features']].to_numpy(),stored_training[cfg['features']].to_numpy(),equal_nan=True)
    new_mask=b_mask&~raw.SEQN.isin(baseline_ids)
    added=label_allowed_participants(raw.loc[new_mask].copy(),cfg,heldout).sort_values('SEQN')
    assert added.RIAGENDR.eq(1).all() and added.RIDAGEYR.between(45,59).all()
    assert not set(added.SEQN)&baseline_ids
    a_pool=fresh_training.reset_index(drop=True)
    b_pool=pd.concat([a_pool,added],ignore_index=True)
    pools={'A_training':a_pool,'B_available_pool':b_pool,'B_additional_only':added}

    # Frozen aggregate is verified against the reexecuted baseline preparation.
    frozen=pd.read_csv(archive/'results/reports/eda/cohort_label_distribution.csv').set_index('IDA')
    current=eda.c['cohort_class_audit'].set_index('IDA')
    assert frozen.n.to_dict()==current.n.to_dict()
    a_positive=int(frozen.loc[1,'n']);a_negative=int(frozen.loc[0,'n'])
    new_positive=int(added.IDA.sum());new_negative=int(added.IDA.eq(0).sum())
    summaries=[]
    for name,mask,positive,negative in [('A',a_mask,a_positive,a_negative),('B',b_mask,a_positive+new_positive,a_negative+new_negative)]:
        n=int(mask.sum());selected=raw.loc[mask]
        summaries.append({'candidate':name,'status':'RECOMMENDED' if name=='A' else 'NOT RECOMMENDED',
                          'DEMO_n':len(raw),'nominal_age_sex_n':int((a_nominal if name=='A' else b_nominal).sum()),
                          'eligible_and_label_determinable_n':n,'excluded_from_DEMO_n':len(raw)-n,
                          'IDA_n':positive,'non_IDA_n':negative,'IDA_pct':positive/n*100,
                          'majority_to_minority':max(positive,negative)/min(positive,negative),
                          'male_n_structural':int(selected.RIAGENDR.eq(1).sum()),'female_n_structural':int(selected.RIAGENDR.eq(2).sum()),
                          'male_age_policy':f"{spec['candidates'][name]['male_age_min']}–{spec['candidates'][name]['male_age_max']}",
                          'female_age_policy':'20–44, RIDEXPRG=2','added_original_participants':0 if name=='A' else len(added),
                          'added_original_IDA':0 if name=='A' else new_positive,
                          'male_IDA_whole_cohort':np.nan,'female_IDA_whole_cohort':np.nan,
                          'label_count_scope':'A frozen aggregate verified by baseline rerun; B arithmetic A + new only; no held-out subgroup labels opened',
                          'whole_cohort_sex_label_limitation':'Not recomputed: baseline monitoring/test sex-specific labels remain sealed'})
    women45=raw.loc[raw.RIAGENDR.eq(2)&raw.RIDAGEYR.between(45,59)]
    c_verified=int(women45.RIDEXPRG.eq(2).sum())
    c_unknown=int(women45.RIDEXPRG.isna().sum()+women45.RIDEXPRG.eq(3).sum())
    c_nominal=raw.RIDAGEYR.between(20,59)&raw.RIAGENDR.isin([1,2])
    assert c_verified==0 and c_unknown==len(women45),'Unexpected pregnancy release: review CDC coverage before candidate C.'
    summaries.append({'candidate':'C','status':'BLOCKED','DEMO_n':len(raw),'nominal_age_sex_n':int(c_nominal.sum()),
                      'eligible_and_label_determinable_n':np.nan,'excluded_from_DEMO_n':np.nan,'IDA_n':np.nan,'non_IDA_n':np.nan,
                      'IDA_pct':np.nan,'majority_to_minority':np.nan,'male_n_structural':np.nan,'female_n_structural':np.nan,
                      'male_age_policy':'20–59','female_age_policy':'20–59; nonpregnancy unascertainable at45–59',
                      'added_original_participants':np.nan,'added_original_IDA':np.nan,
                      'label_count_scope':'Not constructed; candidate definition cannot be met',
                      'whole_cohort_sex_label_limitation':'No labels forced for women with unascertainable pregnancy status'})
    comparison=eda.table(pd.DataFrame(summaries),'cohort_sensitivity_comparison')
    pool_rows=[]
    for name,d in pools.items():
        positive=int(d.IDA.sum());negative=len(d)-positive
        pool_rows.append({'analysis_pool':name,'n':len(d),'IDA_n':positive,'non_IDA_n':negative,'IDA_pct':positive/len(d)*100 if len(d) else np.nan,
                          'majority_to_minority':max(positive,negative)/min(positive,negative) if min(positive,negative)>0 else np.nan,
                          'male_n':int(d.RIAGENDR.eq(1).sum()),'female_n':int(d.RIAGENDR.eq(2).sum()),
                          'male_IDA':int(d.loc[d.RIAGENDR.eq(1),'IDA'].sum()),'female_IDA':int(d.loc[d.RIAGENDR.eq(2),'IDA'].sum()),
                          'female_pct':d.RIAGENDR.eq(2).mean()*100,'age_mean':d.RIDAGEYR.mean(),'age_median':d.RIDAGEYR.median(),
                          'age_min':d.RIDAGEYR.min(),'age_max':d.RIDAGEYR.max(),'inflamed_n':int(d.inflamed.sum()),
                          'missing_predictor_cells':int(d[cfg['features']].isna().sum().sum()),
                          'scope':'Permitted sensitivity pool, NOT a new training split; no baseline held-out records'})
    pool_comparison=eda.table(pd.DataFrame(pool_rows),'cohort_sensitivity_analysis_pools')

    # Count-only biomarker availability before cohort selection is structural QA.
    missing_rows=[]
    for name,mask in [('A',a_nominal),('B',b_nominal),('C_nominal_only',c_nominal)]:
        for variable in ['LBXHGB','LBXFER','LBXHSCRP']:
            group=raw.loc[mask,variable]
            missing_rows.append({'candidate':name,'variable':variable,'nominal_population_n':len(group),
                                 'available_n':int(group.notna().sum()),'missing_n':int(group.isna().sum()),
                                 'missing_pct':group.isna().mean()*100,
                                 'scope':'Structural availability only, BEFORE MEC/pregnancy/biomarker exclusions; C is not an eligible cohort'})
    missing=eda.table(pd.DataFrame(missing_rows),'cohort_sensitivity_biomarker_availability')
    eligibility=pd.DataFrame([
        {'candidate':'A','criterion':'Nonpregnancy women20–44','status':'PASS','n':int(raw.loc[a_mask,'RIAGENDR'].eq(2).sum()),'reason':'Included women require RIDEXPRG=2; male missing status does not exclude.'},
        {'candidate':'B','criterion':'Additional men45–59','status':'PASS','n':len(added),'reason':'WHO adult Hb age scope covers these ages; same ferritin/CRP rule; all label biomarkers complete/valid.'},
        {'candidate':'C','criterion':'Public pregnancy status women45–59','status':'BLOCKED','n':len(women45),'reason':f'RIDEXPRG=2 observed in {c_verified}; unknown/missing in {c_unknown}. Missing is not nonpregnant.'},
        {'candidate':'A/B','criterion':'Inflammation and Hb adjustment limitations','status':'WARNING','n':np.nan,'reason':'CRP alone without AGP; unadjusted Hb; ferritin inflammation recommendation is conditional, low certainty.'}])
    eda.table(eligibility,'cohort_sensitivity_clinical_eligibility')
    descriptive=[]
    for name,d in pools.items():
        for feature in cfg['features']+['LBXHGB','LBXFER','LBXHSCRP']:
            x=d[feature].dropna()
            descriptive.append({'analysis_pool':name,'variable':feature,'unit':UNITS.get(feature,'code'),
                                'n':len(x),'mean':x.mean(),'median':x.median(),'std':x.std(),'min':x.min(),'max':x.max(),
                                'missing_pct':d[feature].isna().mean()*100})
    eda.table(pd.DataFrame(descriptive),'cohort_sensitivity_feature_summary',limit=14)
    crp_rows=[]
    for name,d in [('A_training',a_pool),('B_additional_only',added)]:
        for policy,sub in [('Current_conditional_ferritin',d),('Hypothetical_exclude_CRP_gt5',d.loc[~d.inflamed])]:
            crp_rows.append({'analysis_pool':name,'policy':policy,'n':len(sub),'IDA_n':int(sub.IDA.sum()),
                             'interpretation':'Rule sensitivity only, NOT replication or verification of unavailable old experiment code'})
    crp=eda.table(pd.DataFrame(crp_rows),'cohort_sensitivity_crp_rule_audit')

    same_functions={name:function_ast(root/'src/anemia/data.py',name)==function_ast(archive/'src/anemia/data.py',name)
                    for name in ['label_components','make_splits','iid_partition','dirichlet_partition']}
    assert all(same_functions.values()),'Baseline clinical/split/partition source logic changed.'
    consistency={'current_EDA_source_status':'PASS','baseline_v2_function_AST_unchanged':same_functions,
                 'clinical_thresholds_from_preserved_config':{key:cfg[key] for key in LABEL_KEYS},
                 'baseline_feature_order':cfg['features'],'split_seed':42,'partition_seed':42,
                 'planned_training_seeds':eda.scope['planned_training_seeds'],
                 'raw_SHA256':{name:digest(root/'data/raw'/f'{name}.xpt') for name in FILES},
                 'split_ID_hash':eda.c['splits']['split_ids_sha256'],
                 'partition_ID_hashes':{s:getattr(eda,s)['client_ids_sha256'] for s in ['iid','noniid']},
                 'legacy_experiment_compatibility_status':'BLOCKED','legacy_source_available':False,
                 'reported_legacy_policy':'CRP >5 mg/L excluded; user-reported, not verified in original source',
                 'current_EDA_policy':'CRP >5 retained; ferritin threshold70 instead of15; same Hb criteria',
                 'incompatibility_implication':'Changes both sample eligibility and label ascertainment; cannot silently interchange protocols.',
                 'required_missing_artifacts':spec['legacy_required_artifacts'],
                 'EDA_can_continue':True,'EDA_overall_status':'WARNING; not BLOCKED by missing legacy code'}
    save_json(out/'source_code_consistency_report.json',consistency)
    label_calls={'training_rows':len(a_pool),'additional_rows':len(added),'baseline_heldout_rows_passed_to_sensitivity_label_function':0,
                 'heldout_feature_distributions_computed':False,'heldout_sex_specific_IDA_computed':False,
                 'whole_A_IDA_source':'Frozen aggregate verified by standard baseline EDA rerun',
                 'whole_B_IDA_source':'Arithmetic whole_A_IDA + IDA in additional participants only'}
    save_json(out/'cohort_sensitivity_access_audit.json',label_calls)

    make_figures(eda,comparison,pool_comparison,missing,women45,c_verified,c_unknown,a_pool,b_pool,added,crp)
    decision=make_decision(eda,comparison,pool_comparison,eligibility,consistency,a_flow,b_flow,missing,crp,new_positive,len(added))
    after={relative:digest(root/relative) for relative in protected}
    assert after==before==protected,'Baseline changed during cohort sensitivity.'
    repro={'status':'PASS','protected_file_count':len(protected),'before':before,'after':after,
           'baseline_eligible_IDs_reproduced_from_XPT':True,'training_labels_reproduced_from_XPT':True,
           'baseline_rows':len(baseline_ids),'baseline_IDA_frozen_aggregate_verified':a_positive,
           'split_sizes':{k:len(v['SEQN']) for k,v in split.items()},'new_IDA':new_positive,'new_participants':len(added),
           'new_participant_IDs_sha256':stable_hash(added.SEQN.astype(int).tolist()),'new_dataset_or_split_created':False,
           'final_dataset_changed':False,'final_preprocessing_fitted':False,'training_performed':False}
    save_json(out/'cohort_sensitivity_reproducibility_audit.json',repro)
    readiness=json.loads((out/'experiment_readiness_report.json').read_text())
    readiness['cohort_sensitivity']={'completed':True,'recommended_candidate':'A','decision':'A_APPROVED_BY_USER; B_C_APPENDIX_ONLY',
                                  'candidate_B_added_IDA':new_positive,'candidate_B_added_n':len(added),'candidate_C_status':'BLOCKED',
                                  'final_dataset_changed':False,'source_legacy_compatibility':'BLOCKED'}
    readiness['checks'].append({'check':'legacy_experiment_source_compatibility','status':'BLOCKED',
                               'reason':'Old source unavailable, confirmed by user; current EDA/sensitivity remain complete and auditable.'})
    save_json(out/'experiment_readiness_report.json',readiness)
    save_json(root/'results/metrics/eda_integrity_checks.json',readiness['checks'])
    eda.table(pd.DataFrame(readiness['checks']),'experiment_readiness_checks')
    eda.table(pd.DataFrame(eda.figures),'figure_interpretations',limit=4)
    save_json(out/'visual_text_inventory.json',eda.visual_texts)
    eda.manifest=write_manifest(root)
    summary_path=out/'eda_summary.md'
    text=summary_path.read_text(encoding='utf-8')
    marker='\n\n## AA. Cohort Sensitivity and Dataset Expansion Feasibility Analysis\n\n'
    text=text.split(marker)[0]+marker+decision
    summary_path.write_text(text,encoding='utf-8')
    display(Markdown(decision))
    eda.note('AA. Kesimpulan audit sensitivitas cohort','Membandingkan manfaat marginal perluasan tanpa mengubah dataset.',
             f'A terverifikasi {len(baseline_ids)} peserta dan {a_positive} IDA agregat. B menambah {len(added)} peserta, {new_positive} IDA dan {new_negative} non-IDA. C tidak dapat memverifikasi nonkehamilan pada {len(women45)} perempuan45–59.',
             'Manfaat peserta tambahan dinilai bersama perubahan target population, ketimpangan sex/usia, dan kelangkaan positif; bukan berdasarkan performa model.',
             'A telah disetujui pengguna sebagai cohort utama dengan batas generalisasi; B tidak direkomendasikan sebagai pengganti utama; C BLOCKED. Seluruh split, partisi, raw data dan konfigurasi baseline tetap.',
             'Kompatibilitas source eksperimen lama saja BLOCKED. EDA/sensitivitas selesai dan pemilihan Cohort A disetujui. Protokol preprocessing dan eksperimen berikutnya tetap memerlukan keputusan pengguna. Tidak ada klaim power, presisi performa atau kelayakan publikasi jurnal.')
    return {'comparison':comparison,'pools':pool_comparison,'reproducibility':repro,'source_consistency':consistency}


def make_figures(eda,comparison,pool_comparison,missing,women45,c_verified,c_unknown,a_pool,b_pool,added,crp):
    valid=comparison.loc[comparison.candidate.isin(['A','B'])].set_index('candidate')
    for metric,title,ylabel,name in [
        ('eligible_and_label_determinable_n','Jumlah peserta cohort kandidat — audit kelayakan','Jumlah peserta','cohort_candidate_counts'),
        ('IDA_n','Jumlah IDA — agregat baseline dan peserta tambahan','Kasus positif asli','cohort_candidate_ida_counts')]:
        fig,ax=plt.subplots(figsize=(10,5))
        values=valid.loc[['A','B'],metric].to_numpy()
        ax.bar(['A','B'],values,color=['#3574a6','#b7803c'])
        ax.set(title=title,xlabel='Kandidat cohort',ylabel=ylabel,xlim=(-.6,2.6),ylim=(0,max(values)*1.22))
        ax.set_xticks([0,1,2],['A','B','C'])
        for x,value in enumerate(values): ax.text(x,value+max(values)*.025,f'{int(value):,}',ha='center')
        ax.text(2,max(values)*.45,'BLOCKED\nTidak dapat ditentukan',ha='center',color='#777')
        eda.fig(fig,name,f'A={int(values[0])}, B={int(values[1])}. C tidak ditampilkan sebagai nol karena definisi cohort penuh tidak dapat dipenuhi. Jumlah IDA B dihitung dari agregat A yang telah dibekukan ditambah kasus peserta baru; tidak membuka label individual monitoring/test.')
    pools=pool_comparison.set_index('analysis_pool')
    fig,ax=plt.subplots(figsize=(10,5));x=np.arange(2);width=.32
    for offset,column,label,color in [(-width/2,'male_IDA','Laki-laki','#3574a6'),(width/2,'female_IDA','Perempuan','#b7803c')]:
        values=pools.loc[['A_training','B_available_pool'],column]
        bars=ax.bar(x+offset,values,width,label=label,color=color)
        ax.bar_label(bars,padding=3)
    ax.set_xticks(x,['Training A','Pool B'])
    ax.set(title='IDA menurut jenis kelamin — pool analisis yang diizinkan',xlabel='Pool analisis sensitivitas',ylabel='Kasus positif asli',ylim=(0,max(pools.female_IDA)*1.2));ax.legend(loc='upper left')
    eda.fig(fig,'cohort_candidate_ida_by_sex',f'Training A: laki-laki {int(pools.loc["A_training","male_IDA"])}, perempuan {int(pools.loc["A_training","female_IDA"])}. Pool B: laki-laki {int(pools.loc["B_available_pool","male_IDA"])}, perempuan {int(pools.loc["B_available_pool","female_IDA"])}. Pool B adalah training A+seluruh peserta baru yang eligible, bukan split training baru. Jumlah IDA per sex pada seluruh cohort tidak dihitung ulang karena held-out disegel.')
    fig,ax=plt.subplots(figsize=(9,5))
    neg=valid.non_IDA_n/(valid.IDA_n+valid.non_IDA_n)*100
    pos=100-neg
    ax.bar(valid.index,neg,label='non-IDA',color='#3574a6')
    ax.bar(valid.index,pos,bottom=neg,label='IDA',color='#c65145')
    for i,value in enumerate(pos): ax.text(i,97,f'IDA {value:.2f}%',ha='center',va='top',color='white',fontweight='bold')
    ax.set(title='Proporsi kelas — agregat cohort kandidat',xlabel='Kandidat cohort',ylabel='Proporsi (%)',ylim=(0,100));ax.legend(loc='lower right')
    eda.fig(fig,'cohort_candidate_class_proportions',f'Proporsi IDA A={valid.loc["A","IDA_pct"]:.3f}%, B={valid.loc["B","IDA_pct"]:.3f}%; semua tanpa bobot. Kenaikan jumlah peserta tidak berarti proporsi atau kelangkaan kelas positif membaik.')
    fig,ax=plt.subplots(figsize=(11,5))
    sns.barplot(data=missing,x='variable',y='missing_pct',hue='candidate',palette=['#3574a6','#b7803c','#999999'],ax=ax)
    ax.set(title='Missing biomarker — populasi usia/sex sebelum seleksi',xlabel='Biomarker',ylabel='Missing (%)')
    ax.legend(title='Kandidat / cakupan nominal',loc='upper left',bbox_to_anchor=(1.01,1))
    eda.fig(fig,'cohort_candidate_biomarker_missingness','Denominator adalah populasi usia/sex sebelum syarat MEC, nonkehamilan, dan kelengkapan biomarker; bukan cohort lengkap yang sudah diseleksi. C hanya audit ketersediaan nominal dan tetap tidak layak dibentuk. Angka hanya availability, bukan eksplorasi nilai held-out.')
    fig,ax=plt.subplots(figsize=(10,5))
    bars=ax.bar(['Tidak hamil terverifikasi','Tidak tersedia'],[c_verified,c_unknown],color=['#3574a6','#b7803c']);ax.bar_label(bars,padding=3)
    ax.set(title='Status kehamilan publik perempuan 45–59 tahun',xlabel='Status RIDEXPRG',ylabel='Jumlah peserta',ylim=(0,max(1,len(women45))*1.15))
    eda.fig(fig,'cohort_candidate_pregnancy_coverage',f'Pada {len(women45)} perempuan usia45–59, RIDEXPRG=2 tersedia untuk {c_verified}; status missing/tidak pasti={c_unknown}. Dokumentasi RHQ_J juga menyatakan informasi kehamilan saat ini tidak tersedia untuk usia45+. Tidak mengasumsikan nonkehamilan karena usia.')
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    age=pd.concat([a_pool[['RIDAGEYR']].assign(pool='Training A'),b_pool[['RIDAGEYR']].assign(pool='Pool B'),added[['RIDAGEYR']].assign(pool='Tambahan B')])
    sns.ecdfplot(data=age,x='RIDAGEYR',hue='pool',palette=['#3574a6','#b7803c','#8477ad'],ax=axes[0])
    axes[0].set(title='Usia — pool analisis yang diizinkan',xlabel='Usia (tahun)',ylabel='Proporsi kumulatif')
    sex=pd.DataFrame([{'pool':name,'Perempuan':d.RIAGENDR.eq(2).mean()*100,'Laki-laki':d.RIAGENDR.eq(1).mean()*100}
                      for name,d in [('Training A',a_pool),('Pool B',b_pool)]]).set_index('pool')
    sex.plot.bar(stacked=True,ax=axes[1],color=['#b7803c','#3574a6'],rot=0)
    axes[1].set(title='Komposisi jenis kelamin — pool sensitivitas',xlabel='Pool analisis sensitivitas',ylabel='Proporsi (%)',ylim=(0,100))
    eda.fig(fig,'cohort_candidate_demography',f'Training A mean usia={a_pool.RIDAGEYR.mean():.2f}, perempuan={a_pool.RIAGENDR.eq(2).mean():.2%}; pool B mean usia={b_pool.RIDAGEYR.mean():.2f}, perempuan={b_pool.RIAGENDR.eq(2).mean():.2%}. Perluasan hanya laki-laki membuat dukungan usia45–59 tidak memiliki pembanding perempuan; ini perubahan target population dan risiko confounding, bukan bukti fairness model.')
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for ax,metric,ylabel in [(axes[0],'n','Jumlah peserta'),(axes[1],'IDA_n','Kasus positif asli')]:
        sns.barplot(data=crp,x='analysis_pool',y=metric,hue='policy',palette=['#3574a6','#b7803c'],ax=ax)
        ax.set(title='Dampak pengecualian CRP — audit aturan',xlabel='Pool analisis sensitivitas',ylabel=ylabel)
        ax.legend(title='Aturan hipotetis',fontsize=8)
    fig.suptitle('Sensitivitas aturan CRP — bukan replikasi implementasi lama',y=1.02)
    eda.fig(fig,'cohort_candidate_crp_policy_audit','Perbandingan ini menerapkan pengecualian CRP>5 pada data yang boleh dianalisis dengan seluruh aturan lain tetap. Ini audit mekanisme seleksi, bukan hasil eksperimen lama yang belum tersedia; tidak boleh menganggapnya verifikasi kode lama atau mengganti protokol.')


def make_decision(eda,comparison,pool_comparison,eligibility,consistency,a_flow,b_flow,missing,crp,new_positive,new_n):
    out=eda.out; c=comparison.set_index('candidate');p=pool_comparison.set_index('analysis_pool')
    n_a=int(c.loc['A','eligible_and_label_determinable_n']);n_b=int(c.loc['B','eligible_and_label_determinable_n'])
    pos_a=int(c.loc['A','IDA_n']);pos_b=int(c.loc['B','IDA_n'])
    participant_gain=new_n/n_a*100;positive_gain=new_positive/pos_a*100
    decisions=[
        ['Validitas label','Laboratory-defined; conditional CRP rule; residual uncertainty','Same thresholds, appropriate adult age range; residual uncertainty unchanged','Cannot label full candidate under verified-nonpregnancy criterion'],
        ['Ketersediaan biomarker',f'{n_a} complete and valid',f'{n_b} complete and valid; {new_n} additional','Nominal availability only; not a valid complete cohort'],
        ['Verifikasi nonkehamilan','Women20–44 RIDEXPRG=2; male missing allowed','Same women20–44 rule; additional participants are men45–59','Missing current-pregnancy status in women45–59'],
        ['Jumlah peserta',str(n_a),str(n_b),'Not determined for full clinically eligible C'],
        ['Jumlah kasus IDA',str(pos_a),str(pos_b)+' (A frozen aggregate + new cases)','Not constructed'],
        ['IDA laki-laki (pool yang boleh dianalisis)',str(int(p.loc['A_training','male_IDA'])),str(int(p.loc['B_available_pool','male_IDA'])),'Not constructed'],
        ['IDA perempuan (pool yang boleh dianalisis)',str(int(p.loc['A_training','female_IDA'])),str(int(p.loc['B_available_pool','female_IDA'])),'Not constructed'],
        ['Keselarasan populasi sasaran','Symmetric ages20–44; known nonpregnancy in women','Male20–59 vs female20–44; changes target population','Symmetric desired ages but nonpregnancy not ascertainable'],
        ['Risiko bias','Complete-biomarker selection; rare male IDA','Baseline risks plus sex-age support mismatch and poorer overall class balance','Unverifiable pregnancy classification if forced'],
        ['Kompleksitas implementasi','Existing fixed split/partitions; no migration','New data version, split and audit required if approved; not performed','Additional ascertainment beyond public scope required'],
        ['Reproducibility','Baseline XPT, IDs, labels and hashes verified','Marginal cases reproducible; no new split created','Documented BLOCKED; no fabricated sample/label counts'],
        ['Kelayakan penelitian S1','Defensible controlled comparative study with limitations; not a power guarantee','Limited marginal gain; does not remove minority scarcity; target redesign needed','Not feasible under available ascertainment'],
        ['Status akhir','SELECTED — main cohort A approved by user','NOT RECOMMENDED as replacement main cohort','BLOCKED']
    ]
    decision_table=pd.DataFrame(decisions,columns=['Kriteria','Baseline A','Alternatif B','Alternatif C'])
    eda.table(decision_table,'cohort_sensitivity_decision_matrix',limit=20)
    brief=(f'**Keputusan pengguna: tetapkan Cohort A ({n_a:,} peserta; {pos_a} IDA agregat) sebagai cohort utama.** '
           f'Perluasan B menambah {new_n} peserta, tetapi hanya {new_positive} IDA dan {new_n-new_positive} non-IDA. '
           'Tidak ada dataset, split, partisi atau cut-off final yang diubah. Kandidat C BLOCKED; kompatibilitas source lama saja BLOCKED. EDA/sensitivitas tetap selesai dengan keterbatasan yang dinyatakan.\n\n')
    questions=(
        f'### Pertanyaan1 — Apakah baseline masih dapat dipertanggungjawabkan?\n\n'
        f'Ya, **RECOMMENDED** untuk studi komparatif FL tingkat S1 yang dibatasi pada populasi usia20–44 dengan nonkehamilan perempuan terverifikasi. '
        f'Integritas ID dan pembagian data dapat diuji, fitur/aturan label sama bagi seluruh algoritma, dan partisi aktual memiliki kedua kelas. '
        f'Namun, training hanya {int(p.loc["A_training","IDA_n"])} IDA, termasuk {int(p.loc["A_training","male_IDA"])} laki-laki; ini membatasi presisi metrik subgroup. '
        'Jumlah peserta bukan bukti analisis power, kecukupan presisi performa, keunggulan algoritma, atau kelayakan publikasi Q3. Laporkan hasil sebagai studi komparatif terkontrol dengan batas generalisasi.\n\n'
        f'### Pertanyaan2 — Apakah perluasan memberi tambahan IDA valid dan bermakna?\n\n'
        f'B memberi **{new_positive} kasus IDA asli tambahan** di antara {new_n} laki-laki45–59 ({new_positive/new_n:.2%}), menggunakan ambang Hb/ferritin/CRP yang sama. '
        f'Jumlah peserta bertambah {participant_gain:.2f}%, sedangkan IDA hanya bertambah {positive_gain:.2f}%. '
        f'Agregat kandidat B menjadi {n_b} peserta, {pos_b} IDA, dan {int(c.loc["B","non_IDA_n"])} non-IDA. '
        f'Pool sensitivitas yang boleh dianalisis memiliki {int(p.loc["B_available_pool","male_IDA"])} IDA laki-laki, tetapi pool ini **bukan training split baru**; '
        'tidak semua tambahan kasus dapat diklaim akan masuk training setelah pembagian versi baru. Manfaat tambahan nyata, tetapi tidak menghilangkan kelangkaan kelas positif.\n\n'
        f'### Pertanyaan3 — Apakah manfaat lebih besar daripada risiko dan kompleksitas?\n\n'
        f'Untuk mengganti dataset utama saat ini, belum ada alasan kuat. Proporsi IDA agregat berubah dari {c.loc["A","IDA_pct"]:.3f}% menjadi {c.loc["B","IDA_pct"]:.3f}%, '
        f'dan rasio mayoritas/minoritas dari {c.loc["A","majority_to_minority"]:.2f} menjadi {c.loc["B","majority_to_minority"]:.2f}. '
        'Penambahan didominasi kelas negatif, sementara usia45–59 hanya diwakili laki-laki. Ketidakselarasan dukungan usia menurut sex dapat mencampurkan efek komposisi populasi dengan interpretasi hasil. '
        'Pembandingan algoritma di dalam B masih dapat dibuat fair secara teknis jika seluruh metode memakai data yang sama, tetapi hasilnya menjawab populasi sasaran berbeda dan tidak langsung sebanding dengan A.\n\n'
        '### Pertanyaan4 — Kandidat mana yang direkomendasikan?\n\n'
        '**A: SELECTED_BY_USER**, karena kriteria usia simetris, nonkehamilan perempuan terverifikasi, dan artefak baseline sudah dapat direproduksi. '
        '**B: NOT RECOMMENDED sebagai pengganti cohort utama** berdasarkan manfaat marginal yang terbatas dibanding perubahan target population dan kompleksitas migrasi. '
        'B tetap dapat diajukan kembali sebagai analisis sekunder **CONDITIONAL** bila pengguna memiliki alasan substantif untuk target usia berbeda menurut sex. '
        '**C: BLOCKED** karena status nonkehamilan perempuan45–59 tidak tersedia dalam empat sumber. '
        'Dokumentasi RHQ_J diperiksa sebagai verifikasi tambahan: RHD143 juga hanya dirilis untuk perempuan20–44 dan informasi kehamilan saat ini tidak tersedia pada45+. '
        'Tidak menambahkan RHQ_J.xpt, tidak menganggap menopause/umur sebagai bukti nonkehamilan, dan tidak melabeli C secara paksa.\n\n'
        '### Pertanyaan5 — Apa yang harus diselesaikan sebelum preprocessing?\n\n'
        'Persetujuan cohort dan definisi laboratory-defined IDA; pengakuan keterbatasan CRP tanpa AGP serta Hb tanpa koreksi smoking/elevasi; '
        'penetapan urutan fitur dan penanganan fitur turunan Hb; keputusan strategi preprocessing training-only/global-vs-local; '
        'penetapan protokol36 run dan metrik/aturan seleksi melalui monitoring; serta batas klaim subgroup dengan dukungan positif kecil. '
        'Source lama yang belum tersedia menghalangi **verifikasi kompatibilitas lama**, bukan penyelesaian EDA ini. '
        'Jika source itu tetap tidak diperoleh, protokol terbaru harus disahkan secara eksplisit sebagai sumber kebenaran dan implementasi eksperimen berikutnya diuji terhadapnya; jangan menyatakan kesetaraan dengan kode lama.\n\n'
    )
    scope=(
        '### Cakupan angka dan perlindungan held-out\n\n'
        'Tabel perbandingan utama memuat **jumlah eligibility seluruh kandidat** dari audit struktural sumber. '
        'Agregat IDA A berasal dari laporan baseline yang sudah dibekukan dan diverifikasi saat rerun EDA standar. '
        'Agregat IDA B adalah penjumlahan agregat A dengan kasus peserta baru; tidak membaca ulang label individual held-out untuk perbandingan. '
        'Usia empiris, distribusi fitur dan jumlah IDA menurut sex hanya menggunakan training A dan peserta tambahan di luar semua split baseline. '
        'IDA laki-laki/perempuan pada **seluruh** A/B tidak dihitung ulang; kolom tersebut NA, bukan nol, karena memerlukan tabulasi label individual monitoring/test. '
        'Statistik monitoring hanya ukuran, ID/hash, dan keterbatasan dukungan yang sudah tercatat; tidak membuka nilai biomarker/labelnya. '
        'Missing biomarker sebelum seleksi menggunakan indikator availability saja, bukan distribusi nilai. '
        'C memiliki cakupan nominal untuk audit availability, tetapi tidak memiliki cohort lengkap atau label yang dipaksakan. '
        'Semua proporsi tidak berbobot dan bukan prevalensi nasional AS.\n\n'
        '### Ketidaksetaraan aturan CRP dengan source lama\n\n'
        'Pernyataan bahwa implementasi lama mengecualikan CRP>5 adalah **informasi dari pengguna, belum diverifikasi terhadap kode lama**. '
        'Source EDA yang tersedia menggunakan ambang ferritin15/70 sesuai CRP dan mempertahankan peserta inflamasi. '
        'Kedua kebijakan tidak boleh dipertukarkan diam-diam: pengecualian mengubah eligibility, sedangkan ambang kondisional mengubah ascertainment defisiensi besi. '
        'Tabel audit CRP hanya menerapkan kebijakan pengecualian hipotetis pada pool yang boleh dianalisis dengan aturan lain tetap; ini **bukan replikasi hasil lama**.\n\n'
    )
    references=(
        '### Rujukan primer\n\n'
        '- [CDC DEMO_J](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm): RIDEXPRG publik20–44; kode1/2/3 bukan trimester.\n'
        '- [CDC RHQ_J](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/RHQ_J.htm): RHD14320–44; informasi kehamilan saat ini tidak tersedia untuk45+. Dokumentasi saja diperiksa, tidak menambah file data.\n'
        '- [CDC CBC_J](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/CBC_J.htm): Hb g/dL.\n'
        '- [CDC FERTIN_J](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/FERTIN_J.htm): LBXFER ng/mL setara numerik LBDFERSI µg/L; cakupan usia1–5 dan≥12.\n'
        '- [CDC HSCRP_J](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/HSCRP_J.htm): CRP mg/L.\n'
        '- [WHO Hb2024](https://www.who.int/publications/i/item/9789240088542), [tabel WHO](https://www.ncbi.nlm.nih.gov/books/NBK602183/table/fm-ch1.tab1/?report=objectonly): usia dewasa15–65 mencakup kandidat yang layak, Hb<130/120g/L untuk laki-laki/perempuan tidak hamil.\n'
        '- [WHO ferritin2020](https://www.who.int/publications/i/item/9789240000124), [executive summary](https://www.ncbi.nlm.nih.gov/books/NBK569877/): ferritin<15 tanpa indikasi inflamasi dan<70 pada dewasa dengan inflamasi; pilihan70 bersifat kondisional dengan kepastian bukti rendah; CRP/AGP relevan.\n\n'
    )
    approvals=(
        '### Keputusan pemilihan cohort dan tindak lanjut\n\n'
        '1. **SELESAI:** pengguna menetapkan A sebagai cohort utama dan mempertahankan label yang diaudit. Tidak ada perubahan dataset atau klaim validasi klinis eksternal.\n'
        '2. **SELESAI:** B dan C dipertahankan sebagai lampiran sensitivitas. Studi sekunder B di masa depan memerlukan protokol terpisah.\n'
        '3. Menetapkan preprocessing dan kebijakan ketimpangan kelas untuk Notebook02; belum dijalankan.\n'
        '4. Menetapkan protokol pelatihan/evaluasi berikutnya sebelum membuka test. Tidak ada notebook02/03/04 dimulai.\n'
        '5. Menyediakan source lama jika hendak mengklaim kompatibilitas, atau mendokumentasikan migrasi eksplisit ke protokol terbaru tanpa klaim tersebut.\n\n'
        'Jika B kelak disetujui, buat versi data baru, arsipkan baseline, dan rancang split/partisi serta perlindungan test baru sebelum model dikembangkan. '
        'Peserta baru di lampiran ini telah diperiksa pada tahap feasibility; jangan mengklaim mereka sama sekali belum pernah diaudit. '
        'Jaga test baru dari keputusan preprocessing/model dan pertimbangkan validasi independen untuk generalisasi usia lebih luas. Tidak ada perubahan tersebut dilakukan sekarang.\n\n'
    )
    document=('# AA. Cohort Sensitivity and Dataset Expansion Feasibility Analysis\n\n'+brief+scope+
              '### Tabel perbandingan cohort\n\n'+comparison.to_markdown(index=False,floatfmt='.3f')+'\n\n'+
              '### Pool analisis yang diizinkan — bukan split baru\n\n'+pool_comparison.to_markdown(index=False,floatfmt='.3f')+'\n\n'+
              '### Attrition kandidat A\n\n'+a_flow.to_markdown(index=False,floatfmt='.3f')+'\n\n'+
              '### Attrition kandidat B\n\n'+b_flow.to_markdown(index=False,floatfmt='.3f')+'\n\n'+
              '### Kelayakan klinis\n\n'+eligibility.to_markdown(index=False)+'\n\n'+
              '### Missing biomarker sebelum seleksi\n\n'+missing.to_markdown(index=False,floatfmt='.3f')+'\n\n'+
              '### Audit mekanisme aturan CRP — bukan replikasi lama\n\n'+crp.to_markdown(index=False)+'\n\n'+
              '### Tabel keputusan\n\n'+decision_table.to_markdown(index=False)+'\n\n'+questions+approvals+references)
    (out/'cohort_sensitivity_report.md').write_text(document,encoding='utf-8')
    source_report=('# Audit konsistensi source code\n\n**EDA saat ini: PASS. Kompatibilitas eksperimen lama: BLOCKED.**\n\n'
                   'Kode pembanding lama tidak tersedia, dikonfirmasi pengguna. Tidak menganggap arsip EDA v1/v2 sebagai source eksperimen lama. '
                   'Tidak mengklaim verifikasi berhasil hanya karena dependensi EDA tersedia.\n\n'
                   'Fungsi label, split dan partisi EDA saat ini dibandingkan melalui AST dengan snapshot v2 dan tidak berubah. '
                   'SHA-256 data, urutan fitur, split seed/partition seed dan ID hashes tercatat dalam JSON. '
                   'Pembacaan XPT difaktorkan ke fungsi shared tanpa mengubah aturan cohort/label.\n\n'
                   'Aturan CRP lama: dilaporkan pengguna mengecualikan CRP>5. Aturan EDA tersedia: mempertahankan CRP>5 dan memakai ferritin<70, sementara CRP≤5 memakai<15. '
                   'Perbedaan tersebut harus menjadi keputusan migrasi eksplisit; hasil tidak boleh diam-diam memakai aturan berbeda.\n\n'
                   '**Artefak pembanding yang dibutuhkan:**\n\n'+'\n'.join('- '+s for s in consistency['required_missing_artifacts'])+'\n\n'
                   'EDA dan sensitivitas tetap dapat diselesaikan. Belum ada training atau preprocessing final.\n')
    (out/'source_code_consistency_report.md').write_text(source_report,encoding='utf-8')
    return brief+questions+approvals
