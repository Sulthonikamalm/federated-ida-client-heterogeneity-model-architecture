"""Independent, inference-free evaluation QA using persisted scores and NumPy/sklearn."""
from pathlib import Path
import ast
import hashlib
import json
import math
import sys
import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix,precision_score,recall_score,f1_score,
                            roc_auc_score,average_precision_score,matthews_corrcoef,brier_score_loss)

sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'results_v2/evaluation'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))

def main():
    training_inventory=read(ROOT/'results_v2/manifests/output_inventory_v2.json')
    training_delivery=read(ROOT/'results_v2/manifests/delivery_manifest_v2.json')
    for item in training_inventory+training_delivery['files']:
        assert sha(ROOT/item['path'])==item['sha256'],item['path']
    selection=read(OUT/'selection/model_selection_v2.json');protocol=read(OUT/'configs/evaluation_protocol_v2.json')
    archived=OUT/'archive/cache_text_reader_revision/model_selection_v2_unchanged.json'
    assert not archived.exists() or sha(archived)==sha(OUT/'selection/model_selection_v2.json')
    final=pd.read_csv(ROOT/'results_v2/metrics/training/round100_per_seed_v2.csv')
    keys=['scenario','algorithm','model'];names=['precision','recall','f1','specificity','roc_auc','average_precision','mcc','log_loss','brier']
    rows=[]
    for key,g in final.groupby(keys):
        row=dict(zip(keys,key));row['configuration']=row['model']+'_'+row['scenario']+'_'+row['algorithm']
        for metric in names:
            values=g['monitoring_'+metric].dropna().to_numpy();mean=sum(values)/len(values)
            sd=math.sqrt(sum((v-mean)**2 for v in values)/(len(values)-1)) if len(values)>1 else np.nan
            row[metric+'_mean']=mean;row[metric+'_sd']=sd
        row['order']=protocol['fixed_configuration_order'].index(row['configuration']);rows.append(row)
    ranked=sorted(rows,key=lambda x:(-x['f1_mean'],-x['recall_mean'],x['log_loss_mean'],x['order']))
    winner=ranked[0]
    assert (winner['model'],winner['algorithm'],winner['scenario'])==(selection['selected_model'],selection['selected_algorithm'],selection['selected_scenario'])
    for r in rows:
        number={'iid':'table_iv_iid.csv','noniid_alpha_0p5':'table_v_noniid_alpha_0p5.csv','noniid_alpha_0p1':'table_vi_noniid_alpha_0p1.csv'}[r['scenario']]
        table=pd.read_csv(OUT/'tables'/number);original=table[(table.model==r['model'])&(table.algorithm==r['algorithm'])].iloc[0]
        for metric in names:
            np.testing.assert_allclose([original['monitoring_'+metric+'_mean'],original['monitoring_'+metric+'_sd']],
                [r[metric+'_mean'],r[metric+'_sd']],atol=1e-12,rtol=1e-12,equal_nan=True)
    test=pd.read_csv(OUT/'metrics/test_metrics_per_seed_v2.csv')
    predictions=pd.read_csv(OUT/'predictions/test_predictions_selected_configuration_v2.csv')
    summary=pd.read_csv(OUT/'metrics/test_metrics_summary_v2.csv').iloc[0]
    assert len(test)==3 and len(predictions)==1053 and predictions.SEQN.nunique()==351
    assert set(test.seed)=={42,123,456} and len(set(zip(test.model,test.algorithm,test.scenario)))==1
    expected_ids=read(ROOT/'data/splits/splits.json')['splits']['test']['SEQN']
    for seed,g in predictions.groupby('seed'):
        assert g.SEQN.tolist()==expected_ids and len(g)==351 and g.y_true.sum()==20
        r=test[test.seed==seed].iloc[0];y=g.y_true.to_numpy();p=g.score.to_numpy();pred=(p>=0.5).astype(int)
        np.testing.assert_array_equal(pred,g.y_pred)
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        assert [tn,fp,fn,tp]==[r.tn,r.fp,r.fn,r.tp]
        refs={'precision':precision_score(y,pred),'recall':recall_score(y,pred),'f1':f1_score(y,pred),
            'specificity':tn/(tn+fp),'mcc':matthews_corrcoef(y,pred),'roc_auc':roc_auc_score(y,p),
            'average_precision':average_precision_score(y,p),'brier':brier_score_loss(y,p),
            'log_loss':np.mean(np.logaddexp(0,g.logit)-y*g.logit)}
        for name,value in refs.items():
            np.testing.assert_allclose(r[name],value,atol=1e-7 if name=='log_loss' else 1e-12,rtol=3e-6 if name=='log_loss' else 1e-12)
    for metric in names:
        values=test[metric].to_numpy();mean=sum(values)/3;sd=math.sqrt(sum((v-mean)**2 for v in values)/2)
        np.testing.assert_allclose([summary[metric+'_mean'],summary[metric+'_sd']],[mean,sd],atol=1e-12,rtol=1e-12)
    # Verify every paired seed delta and its sample summary independently.
    counts={}
    for kind in ['cross_scenario','algorithm','architecture']:
        paired=pd.read_csv(OUT/f'metrics/{kind}_comparison_per_seed.csv')
        for metric in names:
            col='monitoring_'+metric
            np.testing.assert_allclose(paired['delta_'+col],paired[col+'_new']-paired[col+'_base'],rtol=1e-12,atol=1e-12,equal_nan=True)
        agg=pd.read_csv(OUT/f'metrics/{kind}_comparison.csv')
        groupkeys=[k for k in ['scenario','algorithm','model','contrast','new_level','base_level'] if k in agg]
        for _,r in agg.iterrows():
            subset=paired
            for key in groupkeys:subset=subset[subset[key]==r[key]]
            assert len(subset)==3
            for metric in names:
                col='delta_monitoring_'+metric;v=subset[col].dropna().to_numpy();mean=np.mean(v)
                sd=np.sqrt(np.sum((v-mean)**2)/(len(v)-1))
                np.testing.assert_allclose([r[col+'_mean'],r[col+'_sd']],[mean,sd],atol=1e-12,rtol=1e-12,equal_nan=True)
        counts[kind]=len(paired)
    undefined=pd.read_csv(OUT/'metrics/undefined_metric_records.csv')
    assert undefined.metric.value_counts().to_dict()=={'mcc':147,'precision':134}
    assert undefined['round'].lt(100).all()
    curves=pd.read_csv(ROOT/'results_v2/metrics/training/convergence_aggregated_v2.csv')
    assert len(curves)==3600 and curves.n_seeds.eq(3).all() and not curves.duplicated(keys+['round']).any()
    assert curves.groupby(keys)['round'].apply(lambda x:sorted(x)==list(range(1,101))).all()
    styles=read(OUT/'handoff/visualization_style_contract.json')
    assert styles['source_sha256']==sha(ROOT/'results_v2/metrics/training/convergence_aggregated_v2.csv')
    lock=read(OUT/'manifests/evaluation_lock.json')
    assert lock['selection_sha256']==sha(OUT/'selection/model_selection_v2.json')
    assert lock['implementation_sha256']==sha(OUT/'code/evaluation_v2.py')
    nb=nbformat.read(ROOT/'notebooks/04_Evaluation_V2.ipynb',as_version=4);nbformat.validate(nb)
    assert all(c.execution_count is not None for c in nb.cells if c.cell_type=='code')
    assert not [o for c in nb.cells if c.cell_type=='code' for o in c.outputs if o.output_type=='error']
    canonical=json.dumps([{'cell_type':c.cell_type,'source':c.source} for c in nb.cells],sort_keys=True,separators=(',',':'),allow_nan=False)
    assert hashlib.sha256(canonical.encode()).hexdigest()==lock['notebook_source_sha256']
    assert all(any(f'## {n}. ' in c.source for c in nb.cells if c.cell_type=='markdown') for n in range(1,25))
    module=ast.parse((OUT/'code/evaluation_v2.py').read_text(encoding='utf-8'))
    calls=[n for n in ast.walk(module) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ['backward','fit','step','train']]
    assert not calls,'Training/fitting operation found'
    original=ast.parse((ROOT/'results_v2/code/training_v2.py').read_text(encoding='utf-8'))
    for name in ['LogisticRegression','MLP','MLPLayerNorm','ResidualMLP']:
        a=next(n for n in module.body if isinstance(n,ast.ClassDef) and n.name==name)
        b=next(n for n in original.body if isinstance(n,ast.ClassDef) and n.name==name)
        assert ast.dump(a)==ast.dump(b),'Model definition differs: '+name
    access=read(OUT/'reports/evaluation_access_audit.json')
    assert not access['denied_operations'] and access['test_reads']
    assert all(x['selection_sha256']==lock['selection_sha256'] for x in access['test_reads'])
    assert read(OUT/'reports/artifact_preservation_check.json')['status']=='PASS'
    assert len(list((OUT/'tables').glob('*.tex')))==8
    report={'status':'PASS','training_inventory_hashes_verified':len(training_inventory),'monitoring_summaries_verified':36,
        'independent_monitoring_selection':winner['configuration'],'selected_manifest_unchanged_from_first_execution':True,
        'test_metric_sets_verified':3,'unique_test_participants':351,'test_prediction_records':1053,
        'paired_delta_records_verified':counts,'undefined_precision_records':134,'undefined_mcc_records':147,
        'all_metric_round100_defined':True,'convergence_rows':3600,'publication_latex_tables':8,
        'executed_notebook_code_cells':sum(c.cell_type=='code' for c in nb.cells),
        'model_definition_AST_equal_to_training':True,'training_or_fit_calls_in_evaluation':0,
        'historical_test_status':'descriptive post-hoc;historically exposed','scientific_status':'WARNING'}
    (OUT/'reports/independent_evaluation_qa.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (OUT/'reports/INDEPENDENT_EVALUATION_QA.md').write_text(
        '# Independent Evaluation QA\n\nPASS: 36 monitoring summaries and monitoring-only selection independently reconstructed. '
        'Three test metric sets verified with scikit-learn/NumPy from1053 score records on351 unique participants. '
        'All paired seed deltas and sample SDs verified. Undefined metrics,convergence coverage,and8 LaTeX tables verified. '
        'All four model classes are AST-identical to training definitions;no training/fitting calls exist in evaluation code. '
        'Original training inventory and delivery hashes remain unchanged. Selection remains byte-identical to first evaluation. '
        'Scientific status remains WARNING due to historical exposure and other limitations.\n',encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
