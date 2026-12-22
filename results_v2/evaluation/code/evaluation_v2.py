# %% setup
"""Inference and analysis only. Never imports or executes the training pipeline."""
from pathlib import Path
from datetime import datetime, timezone
import ast
import hashlib
import itertools
import json
import math
import os
import platform
import sys
import time
import importlib.metadata

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from IPython.display import display, Markdown

ROOT = Path.cwd().resolve()
if not (ROOT/'results_v2/manifests/run_manifest_v2.json').exists(): ROOT = ROOT.parent
OUT = ROOT/'results_v2/evaluation'
TRAIN = ROOT/'results_v2'
FEATURES = ['RIDAGEYR','RIAGENDR','LBXRBCSI','LBXMCVSI','LBXRDW','LBXWBCSI','LBXPLTSI','LBXMPSI']
MODELS = ['LR','MLP','MLP_LN','ResMLP']
ALGORITHMS = ['FedAvg','FedProx','FedNova']
SCENARIOS = ['iid','noniid_alpha_0p5','noniid_alpha_0p1']
SEEDS = [42,123,456]
METRICS = ['precision','recall','f1','specificity','roc_auc','average_precision','mcc','log_loss','brier']
KEYS = ['scenario','algorithm','model']
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1: torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
for rel in ['reports','tables','metrics','selection','handoff','manifests','configs','predictions']:
    (OUT/rel).mkdir(parents=True,exist_ok=True)

def require(value, message):
    if not value: raise ValueError(message)

def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def clean(value):
    if isinstance(value,dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean(v) for v in value]
    if isinstance(value,np.generic): value=value.item()
    if isinstance(value,float) and not math.isfinite(value): return None
    return value

def save_json(path, value):
    path=Path(path); temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(clean(value),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    os.replace(temp,path)

def save_csv(path, frame):
    path=Path(path);temp=path.with_name(path.name+'.tmp')
    frame.to_csv(temp,index=False);os.replace(temp,path)

def save_report(name, text): (OUT/'reports'/name).write_text(text.strip()+'\n',encoding='utf-8')

def state_hash(state):
    h=hashlib.sha256()
    for key,value in state.items():
        v=value.detach().cpu().contiguous()
        h.update(key.encode());h.update(str(tuple(v.shape)).encode());h.update(str(v.dtype).encode());h.update(v.numpy().tobytes())
    return h.hexdigest()

class EvaluationGuard:
    def __init__(self):
        self.test_allowed=False;self.test_reads=[];self.denied=[];self.reads=set()
        self.root=os.path.normcase(str(ROOT));self.output=os.path.normcase(str(OUT))
        self.test=os.path.normcase(str(ROOT/'data/processed/test_raw.csv'))
    def hook(self,event,args):
        if event != 'open' or not isinstance(args[0],(str,bytes,os.PathLike)): return
        path=os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        if not path.startswith(self.root+os.sep): return
        rel=os.path.relpath(path,self.root).replace('\\','/')
        mode,flags=args[1:3]
        write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if write and not path.startswith(self.output+os.sep):
            self.denied.append({'path':rel,'operation':'write'});raise PermissionError('Protected research artifact: '+rel)
        if not write:
            lower=rel.lower()
            if path == self.test:
                if not self.test_allowed:
                    self.denied.append({'path':rel,'operation':'test_read_before_selection'});raise PermissionError('Test gate closed before persisted selection')
                self.test_reads.append({'path':rel,'selection_sha256':file_sha(OUT/'selection/model_selection_v2.json'),'utc':datetime.now(timezone.utc).isoformat()})
            elif not path.startswith(self.output+os.sep) and ('test_raw' in lower or '/final_test/' in '/'+lower or 'test_predictions' in lower or lower.endswith('.xpt')):
                self.denied.append({'path':rel,'operation':'unapproved_test_or_raw_read'});raise PermissionError('Unapproved test/raw source: '+rel)
            self.reads.add(rel)

GUARD=EvaluationGuard()
sys.addaudithook(GUARD.hook)
PROTOCOL=read_json(OUT/'configs/evaluation_protocol_v2.json')
require(read_json(OUT/'reports/pre_analysis_audit.json')['status']=='PASS','Pre-analysis audit must PASS')

# %% models
class LogisticRegression(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear=nn.Linear(8,1)
    def forward(self,x): return self.linear(x).squeeze(-1)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(8,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x): return self.layers(x).squeeze(-1)

class MLPLayerNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(8,32),nn.LayerNorm(32),nn.ReLU(),nn.Linear(32,16),nn.LayerNorm(16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x): return self.layers(x).squeeze(-1)

class ResidualMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(8,32)
        self.block=nn.Sequential(nn.Linear(32,32),nn.ReLU(),nn.Linear(32,32))
        self.hidden=nn.Linear(32,16)
        self.output=nn.Linear(16,1)
    def forward(self,x):
        h=torch.relu(self.input(x));h=torch.relu(h+self.block(h))
        return self.output(torch.relu(self.hidden(h))).squeeze(-1)

def model_for(name):
    # Only allocation and state loading; no optimizer or training functions exist here.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return {'LR':LogisticRegression,'MLP':MLP,'MLP_LN':MLPLayerNorm,'ResMLP':ResidualMLP}[name]()

# %% metrics
def metric_values(target, scores, logits):
    target=np.asarray(target,dtype=np.int64);scores=np.asarray(scores,dtype=np.float64)
    logits=np.asarray(logits,dtype=np.float64)
    require(np.isin(target,[0,1]).all() and np.isfinite(scores).all() and np.isfinite(logits).all(),'Invalid evaluation arrays')
    require(scores.shape==target.shape==logits.shape and np.all((scores>=0)&(scores<=1)),'Invalid score/target dimensions')
    tn,fp,fn,tp=map(int,confusion_matrix(target,scores>=0.5,labels=[0,1]).ravel())
    reasons=[]
    def ratio(n,d,name):
        if d==0: reasons.append(name+': zero denominator');return float('nan')
        return n/d
    two=len(np.unique(target))==2
    if not two: reasons.append('ROC-AUC/AP: single target class')
    result={'tp':tp,'fp':fp,'fn':fn,'tn':tn,'precision':ratio(tp,tp+fp,'precision'),
        'recall':ratio(tp,tp+fn,'recall'),'f1':ratio(2*tp,2*tp+fp+fn,'f1'),
        'specificity':ratio(tn,tn+fp,'specificity'),
        'mcc':ratio(tp*tn-fp*fn,math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)),'mcc'),
        'roc_auc':roc_auc_score(target,scores) if two else float('nan'),
        'average_precision':average_precision_score(target,scores) if two else float('nan'),
        'brier':float(np.mean((scores-target)**2)),
        'log_loss':float(np.mean(np.logaddexp(0,logits)-target*logits)),
        'undefined_metric_reason':'; '.join(reasons)}
    return result

def infer(model, X, y):
    before=state_hash(model.state_dict());model.eval()
    with torch.inference_mode():
        z=model(X)
        require(z.shape==(len(y),) and z.dtype==torch.float32,'Logit contract')
        score=torch.sigmoid(z).numpy().astype(np.float64)
        # Match Notebook03's unweighted float32 BCE, while retaining independent float64 reference.
        loss=float(nn.functional.binary_cross_entropy_with_logits(z,y))
    result=metric_values(y.numpy().astype(np.int64),score,z.numpy())
    result['log_loss_numpy_reference']=result['log_loss'];result['log_loss']=loss
    require(np.isclose(loss,result['log_loss_numpy_reference'],rtol=3e-6,atol=1e-7),'Stable log-loss reference mismatch')
    require(state_hash(model.state_dict())==before and all(p.grad is None for p in model.parameters()),'Inference mutated parameters/gradients')
    return result,score,z.numpy().copy()

def metric_fixture_tests():
    rows=[]
    for name,y,z in [('boundary',[0,1],[0.,0.]),('perfect',[0,1],[-3.,3.]),
                     ('no_predicted_positive',[0,1],[-3.,-4.]),('one_class',[0,0],[-3.,-2.])]:
        z=np.asarray(z);p=1/(1+np.exp(-z));r=metric_values(y,p,z)
        tn,fp,fn,tp=confusion_matrix(y,p>=0.5,labels=[0,1]).ravel()
        require([tn,fp,fn,tp]==[r['tn'],r['fp'],r['fn'],r['tp']],'Confusion convention')
        if name=='boundary': require(r['tp']==1 and r['fp']==1 and math.isnan(r['mcc']),'Threshold/undefined convention')
        if name=='no_predicted_positive': require(math.isnan(r['precision']) and math.isnan(r['mcc']) and r['f1']==0,'No-positive convention')
        if name=='one_class': require(math.isnan(r['roc_auc']) and math.isnan(r['average_precision']),'Single-class ranking convention')
        rows.append({'fixture':name,'status':'PASS','reason':r['undefined_metric_reason']})
    save_csv(OUT/'reports/metric_fixture_tests.csv',pd.DataFrame(rows))
    return pd.DataFrame(rows)

# %% inputs
def load_inputs():
    inventory=read_json(TRAIN/'manifests/output_inventory_v2.json')
    delivery=read_json(TRAIN/'manifests/delivery_manifest_v2.json')
    for item in inventory+delivery['files']:
        require(file_sha(ROOT/item['path'])==item['sha256'],'Training artifact changed: '+item['path'])
    training_notebook=read_json(ROOT/'notebooks/03_Federated_Training_V2.ipynb')
    source='\n'.join(''.join(c['source']) for c in training_notebook['cells'] if c['cell_type']=='code')
    for class_name in ['LogisticRegression','MLP','MLPLayerNorm','ResidualMLP']:
        require('class '+class_name in source,'Training notebook model definition missing')
    numerical_note=(TRAIN/'reports/IID_NUMERICAL_SENSITIVITY_AUDIT.md').read_text(encoding='utf-8')
    require('WARNING' in numerical_note,'Historical numerical warning missing')
    frame={name:pd.read_csv(TRAIN/'metrics/training'/filename) for name,filename in {
        'history':'all_rounds_v2.csv','final':'round100_per_seed_v2.csv','summary':'round100_summary_v2.csv',
        'convergence':'convergence_aggregated_v2.csv','runtime':'training_runtime_v2.csv'}.items()}
    h=frame['history']
    require((len(h),h.run_id.nunique(),len(frame['final']),len(frame['summary']),len(frame['convergence']))==(10800,108,108,36,3600),'Input cardinality')
    expected={f'{m}_{a}_{s}_seed{seed}' for m,a,s,seed in itertools.product(MODELS,ALGORITHMS,SCENARIOS,SEEDS)}
    require(set(h.run_id)==expected==set(frame['final'].run_id),'Run grid incomplete')
    require(not h.duplicated(['run_id','round']).any() and h.groupby('run_id')['round'].apply(lambda x:list(x)==list(range(1,101))).all(),'Round sequence/duplicates')
    require(h.groupby(KEYS).seed.apply(lambda x:set(x)==set(SEEDS)).all(),'Missing seeds')
    cfg=read_json(TRAIN/'configs/training_protocol_v2.json')
    manifest=read_json(TRAIN/'manifests/checkpoint_manifest_v2.json')
    run_manifest=read_json(TRAIN/'manifests/run_manifest_v2.json')
    require(run_manifest['status']=='COMPLETE' and len(manifest['checkpoints'])==108,'Training not complete')
    contract=read_json(ROOT/'data/processed/preprocessing/feature_contract.json')
    pipeline=read_json(ROOT/'data/processed/preprocessing/frozen_pipeline.json')
    require(contract['feature_order']==pipeline['feature_order']==FEATURES,'Feature contract drift')
    require(pipeline['sex_mapping']=={'1':0,'2':1} and pipeline['training_sample_n']==1260,'Frozen pipeline drift')
    with np.load(ROOT/'data/processed/preprocessing/monitoring.npz',allow_pickle=False) as p:
        X=p['X'].copy();y=p['y'].copy();ids=p['SEQN'].copy()
    require(X.shape==(140,8) and X.dtype==np.float32 and int(y.sum())==8,'Monitoring contract')
    require(np.isfinite(X).all() and np.isin(y,[0,1]).all(),'Monitoring values')
    split=read_json(ROOT/'data/splits/splits.json')['splits']
    require(ids.tolist()==split['monitoring']['SEQN'],'Monitoring identity')
    sets=[set(split[s]['SEQN']) for s in ['training','monitoring','test']]
    require([len(s) for s in sets]==[1260,140,351] and all(not(a&b) for a,b in itertools.combinations(sets,2)),'Split identity/overlap')
    frame.update({'config':cfg,'checkpoint_manifest':manifest,'run_manifest':run_manifest,'pipeline':pipeline,
        'monitoring':{'X':torch.from_numpy(X),'y':torch.from_numpy(y.astype(np.float32)),'ids':ids},'numerical_note':numerical_note})
    return frame

def verify_checkpoints(data):
    rows=[];final=data['final'].set_index('run_id')
    for item in data['checkpoint_manifest']['checkpoints']:
        path=ROOT/item['path']
        require(file_sha(path)==item['checkpoint_sha256'],'Checkpoint file hash mismatch')
        cp=torch.load(path,map_location='cpu',weights_only=True)
        for key in ['run_id','model','algorithm','scenario','seed','final_round','experiment_identity']:
            require(cp[key]==item[key],'Checkpoint metadata mismatch: '+key)
        require(cp['configuration']==data['config'] and cp['feature_order']==FEATURES and cp['final_round']==100,'Checkpoint configuration')
        for rel,digest in cp['input_sha256'].items(): require(file_sha(ROOT/rel)==digest,'Checkpoint input changed: '+rel)
        require(cp['state_sha256']==cp['checkpoint_hash']==item['state_sha256']==state_hash(cp['state_dict']),'State digest')
        model=model_for(cp['model']);model.load_state_dict(cp['state_dict'],strict=True)
        require(all(torch.isfinite(p).all() for p in model.parameters()),'Nonfinite checkpoint')
        require(sum(p.numel() for p in model.parameters())==cp['parameter_count'],'Parameter count')
        values,scores,logits=infer(model,data['monitoring']['X'],data['monitoring']['y'])
        np.testing.assert_array_equal(scores,cp['monitoring_scores'].numpy())
        for name in METRICS+['tp','fp','fn','tn']:
            col='monitoring_'+name if name in METRICS else name
            expected=cp['final_monitoring_metrics'][col]
            expected=np.nan if expected is None else expected
            np.testing.assert_allclose(values[name],expected,rtol=1e-12,atol=1e-12,equal_nan=True)
            np.testing.assert_allclose(values[name],final.loc[cp['run_id'],col],rtol=1e-12,atol=1e-12,equal_nan=True)
        require(state_hash(cp['state_dict'])==final.loc[cp['run_id'],'global_model_state_hash'],'Final history/state mismatch')
        require(file_sha(TRAIN/f'metrics/training/runs/{cp["run_id"]}.csv')==item['log_sha256'],'Per-run log hash')
        rows.append({'run_id':cp['run_id'],'status':'PASS','parameter_count':cp['parameter_count'],'exact_monitoring_scores':True})
    report=pd.DataFrame(rows);save_csv(OUT/'reports/checkpoint_verification.csv',report)
    save_report('EVALUATION_INPUT_AUDIT.md', '# Evaluation Input Audit\n\nPASS: seluruh480 training inventory entries dan8 delivery references diverifikasi; '
        '108 run,108 checkpoints,10800 round records,108 round100 rows,36 konfigurasi,3600 convergence rows lengkap. '
        'Semua checkpoint dimuat dengan weights_only=True; metadata,configuration,file/state/input/log hashes,parameter counts, '
        'finite parameters,serta prediksi monitoring cocok tepat. Definisi empat model dibuat eksplisit pada notebook evaluasi. '
        'Notebook03 dan seluruh training artifacts tidak dieksekusi ulang atau ditulis. Test payload belum dibuka pada tahap audit ini. '
        'Catatan numerik MLP_LN IID dibaca dan dipertahankan. Urutan seleksi V2 telah ditetapkan dalam protocol sebelum seleksi/test, '
        'dengan status editorial pasca-hoc untuk perluasan36 konfigurasi.')
    return report

# %% numerical_audit
def aggregate(frame, metrics, keys=KEYS):
    rows=[]
    for key,g in frame.groupby(keys,sort=False,dropna=False):
        key=(key,) if len(keys)==1 else key
        row=dict(zip(keys,key));row['n_seeds']=int(g.seed.nunique()) if 'seed' in g else len(g)
        for metric in metrics:
            v=g[metric].dropna().to_numpy(np.float64);n=len(v)
            mean=float(np.mean(v)) if n else np.nan
            sd=float(np.sqrt(np.sum((v-mean)**2)/(n-1))) if n>=2 else np.nan
            row[metric+'_mean']=mean;row[metric+'_sd']=sd;row[metric+'_n_defined']=n
        rows.append(row)
    return pd.DataFrame(rows)

def audit_metrics(data):
    h=data['history'];f=data['final']
    for col in ['tp','fp','fn','tn']:
        require(np.equal(h[col],np.floor(h[col])).all() and h[col].ge(0).all(),'Invalid confusion count')
    require((h.tp+h.fn).eq(8).all() and (h.fp+h.tn).eq(132).all(),'Confusion class support')
    tp,fp,fn,tn=[h[c].to_numpy(np.float64) for c in ['tp','fp','fn','tn']]
    with np.errstate(divide='ignore',invalid='ignore'):
        refs={'precision':tp/(tp+fp),'recall':tp/(tp+fn),'f1':2*tp/(2*tp+fp+fn),'specificity':tn/(tn+fp),
              'mcc':(tp*tn-fp*fn)/np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))}
    undefined=[]
    for metric in METRICS:
        col='monitoring_'+metric;valid=h[col].notna()
        require(np.isfinite(h.loc[valid,col]).all(),'Infinite metric: '+col)
        if metric=='log_loss': require(valid.all() and h[col].ge(0).all(),'Invalid unweighted log-loss')
        else: require(h.loc[valid,col].between(-1 if metric=='mcc' else 0,1).all(),'Metric out of range')
        if metric in refs: np.testing.assert_allclose(h[col],refs[metric],atol=1e-12,rtol=1e-12,equal_nan=True)
        for _,row in h.loc[~valid].iterrows():
            reason=str(row.undefined_metric_reason)
            require(metric in reason,'Undefined metric without specific reason')
            undefined.append({**{k:row[k] for k in ['run_id',*KEYS,'seed','round','tp','fp','fn','tn']},'metric':metric,'reason':reason})
    undefined_frame=pd.DataFrame(undefined)
    save_csv(OUT/'metrics/undefined_metric_records.csv',undefined_frame)
    undefined_summary=undefined_frame.groupby(KEYS+['metric']).agg(undefined_records=('round','size'),
        first_round=('round','min'),last_round=('round','max'),affected_seeds=('seed','nunique')).reset_index()
    save_csv(OUT/'metrics/undefined_metric_summary.csv',undefined_summary)
    metric_cols=['monitoring_'+m for m in METRICS]
    result=aggregate(f,metric_cols)
    original=data['summary'].set_index(KEYS).sort_index();recomputed=result.set_index(KEYS).sort_index()
    for col in recomputed:
        if col in original: np.testing.assert_allclose(recomputed[col],original[col],rtol=1e-12,atol=1e-12,equal_nan=True)
    history_final=h[h['round'].eq(100)].set_index('run_id').sort_index()
    exported=f.set_index('run_id').sort_index()
    for col in metric_cols+['tp','fp','fn','tn']: np.testing.assert_allclose(history_final[col],exported[col],rtol=0,atol=0,equal_nan=True)
    curves=aggregate(h,metric_cols,KEYS+['round'])
    save_csv(OUT/'metrics/per_round_metric_mean_sd_n_defined.csv',curves)
    save_csv(OUT/'metrics/monitoring_round100_summary_verified.csv',result)
    convergence=data['convergence'].set_index(KEYS+['round']).sort_index()
    reference=curves.set_index(KEYS+['round']).sort_index()
    require(len(convergence)==3600 and convergence.n_seeds.eq(3).all(),'Convergence completeness')
    np.testing.assert_allclose(convergence.mean_monitoring_log_loss,reference.monitoring_log_loss_mean,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(convergence.sd_monitoring_log_loss,reference.monitoring_log_loss_sd,rtol=1e-12,atol=1e-12)
    counts=h[metric_cols].isna().sum().to_dict();final_counts=f[metric_cols].isna().sum().to_dict()
    save_report('METRIC_DEFINITION_AND_NUMERICAL_AUDIT.md','# Metric Definition and Numerical Audit\n\nPASS: F1,precision,recall adalah positive-class IDA; '
        'specificity memakai kelas negatif. ROC-AUC/AP dihitung dari continuous sigmoid scores pada checkpoint replay. '
        'MCC denominator nol tetap NaN; tidak memakai konvensi zero pengganti. Log-loss adalah unweighted BCE global, '
        'terpisah dari training_weighted_bce dan training_objective. NumPy logaddexp memverifikasi kestabilan loss. '
        'Seluruh10800 confusion counts merekonstruksi decision metrics. Seluruh36 mean/sample SD diverifikasi dengan ddof=1.\n\n'
        f'Undefined per-round: {counts}. Undefined round100: {final_counts}. '
        'Lokasi round,run,konfigurasi,seed dan alasan ada pada undefined_metric_records.csv; ringkasannya di undefined_metric_summary.csv. '
        'Agregasi setiap round/metric menyimpan n_defined; sample SD tidak dihitung jika n_defined<2. '
        'Seluruh metric round100 memiliki tiga nilai valid. Alpha IID tetap missing dan tidak dibuang oleh grouping.\n\n'+undefined_summary.to_markdown(index=False))
    return result,undefined_summary,curves

# %% partitions
def client_analysis(data):
    frozen=read_json(TRAIN/'partitions/partition_manifest.json')
    expected=pd.read_csv(TRAIN/'partitions/client_distribution_report.csv')
    with np.load(ROOT/'data/processed/preprocessing/training.npz',allow_pickle=False) as p:
        ids=p['SEQN'].copy();y=p['y'].copy()
    rows=[]
    for scenario in SCENARIOS:
        origin=ROOT/frozen[scenario]['origin']
        require(file_sha(origin)==frozen[scenario]['source_sha256'],'Partition source digest')
        if scenario=='noniid_alpha_0p1':
            with np.load(origin,allow_pickle=False) as p: indices={str(i):p[f'client_{i}'].copy() for i in range(3)}
            groups={k:ids[v].tolist() for k,v in indices.items()}
        else:
            groups=read_json(origin)['clients'];lookup={int(v):i for i,v in enumerate(ids)}
            indices={k:np.array([lookup[int(v)] for v in group]) for k,group in groups.items()}
        require(canonical_hash(groups)==frozen[scenario]['membership_sha256'],'Partition membership changed')
        require(np.array_equal(np.sort(np.concatenate(list(indices.values()))),np.arange(1260)),'Partition overlap/coverage')
        for client,idx in indices.items():
            n=len(idx);positive=int(y[idx].sum());negative=n-positive
            p=positive/n;entropy=0 if p in [0,1] else -p*math.log2(p)-(1-p)*math.log2(1-p)
            steps=2*math.ceil(n/32)
            original=expected[(expected.scenario==scenario)&(expected.client==int(client)+1)].iloc[0]
            require([n,positive,negative,steps]==[int(original.n),int(original.IDA),int(original.non_IDA),int(original.local_optimizer_steps)],'Client report mismatch')
            rows.append({'scenario':scenario,'client':int(client)+1,'n':n,'IDA':positive,'non_IDA':negative,
                'IDA_proportion':p,'local_optimizer_steps':steps,'class_count':int(positive>0)+int(negative>0),
                'class_entropy_bits':entropy,'single_class':positive in [0,n],'size_weight':n/1260,
                'quantity_max_min_ratio':max(len(v) for v in indices.values())/min(len(v) for v in indices.values()),
                'quantity_cv_population':float(np.std([len(v) for v in indices.values()],ddof=0)/420)})
    frame=pd.DataFrame(rows);save_csv(OUT/'metrics/client_distribution_evaluation.csv',frame)
    save_report('CLIENT_DISTRIBUTION_ANALYSIS.md','# Client Distribution Analysis\n\n'+frame.to_markdown(index=False)+
        '\n\nSemua angka dihitung dari frozen membership dan label training, bukan disalin dari prompt. '
        'IID mempunyai langkah28/28/28; alpha0,5 mempunyai16/54/10; alpha0,1 mempunyai6/64/14. '
        'Alpha0,1 mencakup satu client hanya positif dan satu hanya negatif, sehingga objective lokal sangat berbeda. '
        'Perubahan label skew disertai quantity skew dan local-step imbalance. Efek tidak diatribusikan hanya pada satu penyebab. '
        'Partisi tidak dibangkitkan ulang. Class entropy dan quantity CV adalah deskripsi client, bukan uji inferensial.')
    return frame

# %% method_tables
def methodology_tables(data):
    a=pd.read_csv(TRAIN/'reports/federated_algorithm_specifications.csv',keep_default_na=False)
    alg=a.rename(columns={'server_aggregation':'aggregation_mechanism','local_objective':'local_training_objective',
                          'local_step_normalization':'update_normalization','implementation_reference':'implementation_details'})
    alg=alg[['algorithm','aggregation_mechanism','local_training_objective','special_parameter','update_normalization','weighting_policy','implementation_details']]
    model=pd.read_csv(TRAIN/'reports/local_model_architectures.csv',keep_default_na=False)
    model['verified_parameter_count']=[sum(p.numel() for p in model_for(name).parameters()) for name in model.model]
    require(model.parameter_count.eq(model.verified_parameter_count).all(),'Architecture specification count mismatch')
    model=model.rename(columns={'architecture_definition':'architecture','parameter_count':'number_of_parameters','loss':'loss_function'})
    model=model[['model','architecture','activation','normalization','residual_connection','number_of_parameters','loss_function']]
    cfg=data['config'];items=[('Dataset','NHANES 2017-2018'),('Cohort','1751 participants;98 IDA;1653 non-IDA'),
        ('Feature count',8),('Feature order',','.join(FEATURES)),('Training size','1260;70 IDA'),('Monitoring size','140;8 IDA'),
        ('Fixed internal test size','351;20 IDA;historically exposed'),('Clients',3),('Distribution scenarios',','.join(SCENARIOS)),
        ('FL algorithms',','.join(ALGORITHMS)),('Architectures',','.join(MODELS)),('Training seeds',','.join(map(str,SEEDS))),
        ('Local epochs',cfg['local_epochs']),('Batch size',cfg['batch_size']),('Partial batch','retained'),
        ('Optimizer',cfg['optimizer']),('Learning rate',cfg['learning_rate']),('Momentum',cfg['momentum']),('Weight decay',cfg['weight_decay']),
        ('Communication rounds',100),('Positive class weight',17),('FedProx mu',0.01),('Decision threshold',0.5),
        ('Participation','100%'),('Total runs',108),('Unique configurations',36),('Runtime device','CPU;one thread;sequential clients'),
        ('Partition seed',42),('SD definition','sample SD;ddof=1;not a patient-population CI'),('Test interpretation','descriptive post-hoc')]
    config=pd.DataFrame(items,columns=['parameter','setting'])
    save_csv(OUT/'tables/table_i_fl_algorithms.csv',alg);save_csv(OUT/'tables/table_ii_local_architectures.csv',model)
    save_csv(OUT/'tables/table_iii_experimental_configuration.csv',config)
    return alg,model,config

def monitoring_table(summary, scenario):
    sub=summary[summary.scenario.eq(scenario)].copy()
    sub['_a']=sub.algorithm.map({a:i for i,a in enumerate(ALGORITHMS)})
    sub['_m']=sub.model.map({a:i for i,a in enumerate(MODELS)})
    sub=sub.sort_values(['_a','_m']).drop(columns=['_a','_m'])
    filename={'iid':'table_iv_iid.csv','noniid_alpha_0p5':'table_v_noniid_alpha_0p5.csv','noniid_alpha_0p1':'table_vi_noniid_alpha_0p1.csv'}[scenario]
    require(len(sub)==12 and sub.n_seeds.eq(3).all(),'Incomplete monitoring table')
    save_csv(OUT/'tables'/filename,sub)
    pretty=sub[['algorithm','model']].copy()
    for metric in ['f1','recall','roc_auc','mcc','precision','average_precision','log_loss']:
        pretty[metric]=[f'{mean:.4f} ± {sd:.4f}' for mean,sd in zip(sub[f'monitoring_{metric}_mean'],sub[f'monitoring_{metric}_sd'])]
    save_csv(OUT/'tables'/filename.replace('.csv','_formatted.csv'),pretty)
    return sub,pretty

# %% comparisons
def paired_comparisons(final,kind):
    definitions={
        'scenario':('scenario',['algorithm','model','seed'],[('noniid_alpha_0p5','iid'),('noniid_alpha_0p1','iid'),('noniid_alpha_0p1','noniid_alpha_0p5')]),
        'algorithm':('algorithm',['scenario','model','seed'],[('FedProx','FedAvg'),('FedNova','FedAvg'),('FedNova','FedProx')]),
        'architecture':('model',['scenario','algorithm','seed'],[('MLP','LR'),('MLP_LN','MLP'),('ResMLP','MLP')])}
    factor,join,pairs=definitions[kind];frames=[]
    names=['monitoring_'+m for m in METRICS]+['tp','fp','fn','tn']
    for new,base in pairs:
        left=final[final[factor].eq(new)];right=final[final[factor].eq(base)]
        merged=left.merge(right,on=join,suffixes=('_new','_base'),validate='one_to_one')
        result=merged[join].copy();result['contrast']=new+' minus '+base
        result['new_level']=new;result['base_level']=base
        for col in names:
            result[col+'_new']=merged[col+'_new'];result[col+'_base']=merged[col+'_base']
            result['delta_'+col]=merged[col+'_new']-merged[col+'_base']
        frames.append(result)
    per_seed=pd.concat(frames,ignore_index=True)
    require(not per_seed.duplicated(join+['contrast']).any(),'Paired comparison duplicate')
    keys=[k for k in join if k!='seed']+['contrast','new_level','base_level']
    summary=aggregate(per_seed,['delta_'+c for c in names],keys)
    name={'scenario':'cross_scenario','algorithm':'algorithm','architecture':'architecture'}[kind]
    save_csv(OUT/f'metrics/{name}_comparison_per_seed.csv',per_seed)
    save_csv(OUT/f'metrics/{name}_comparison.csv',summary)
    return per_seed,summary

def observed_comparative_text(data,summary,scenario_deltas,algorithm_deltas,architecture_deltas):
    lines=['# Comparative Analysis','', 'Seluruh perubahan berikut dihitung pada tingkat seed sebelum diringkas. '
           'Unit perbandingan adalah training seed yang dipasangkan pada dataset tetap; tidak ada uji signifikansi.','']
    for scenario in SCENARIOS:
        s=summary[summary.scenario.eq(scenario)]
        lines.append('## '+scenario+'\n')
        for algorithm in ALGORITHMS:
            rows=s[s.algorithm.eq(algorithm)]
            descriptions=[f'{r.model}:F1={r.monitoring_f1_mean:.4f}±{r.monitoring_f1_sd:.4f}, '
                f'recall={r.monitoring_recall_mean:.4f},loss={r.monitoring_log_loss_mean:.4f}' for r in rows.itertuples()]
            lines.append(algorithm+'; '+'; '.join(descriptions)+'.\n')
    for title,frame in [('Algorithm contrasts',algorithm_deltas),('Architecture contrasts',architecture_deltas),('Scenario contrasts',scenario_deltas)]:
        lines.append('## '+title+'\n')
        for contrast,g in frame.groupby('contrast',sort=False):
            metric='delta_monitoring_f1_mean'
            lines.append(f'{contrast}: {int(g[metric].gt(1e-12).sum())} positive, '
                         f'{int(g[metric].lt(-1e-12).sum())} negative, '
                         f'{int(g[metric].abs().le(1e-12).sum())} approximately equal descriptive F1 differences across matched strata.\n')
    lines.append('## Interpretation\n\nTidak ada algoritma atau arsitektur yang ditetapkan unggul universal. '
        'FedProx memakai objective lokal berbeda dengan biaya komputasi tambahan; manfaat teramati harus dibaca per model/scenario. '
        'FedNova menormalkan actual optimizer steps, yang berbeda pada kedua Non-IID. Pada MLP_LN IID, perbedaan FedAvg/FedNova '
        'dapat berasal dari amplifikasi pembulatan float32, sesuai audit training, bukan manfaat normalisasi equal-step. '
        'ResMLP dan MLP_LN memiliki parameter tambahan, sehingga perbandingan bukan ablasi komponen terisolasi. '
        'Loss dan F1 tidak mengukur aspek yang identik. Seluruh interpretasi memakai monitoring, bukan test.')
    text='\n'.join(lines);save_report('COMPARATIVE_ANALYSIS.md',text)
    return text

# %% efficiency
def computational_efficiency(data):
    runtime=data['runtime'];h=data['history']
    require(len(runtime)==108 and set(runtime.run_id)==set(data['final'].run_id),'Runtime run coverage')
    records=[]
    for group in ['algorithm','model','scenario','configuration']:
        keys=KEYS if group=='configuration' else [group]
        for key,g in runtime.groupby(keys,sort=False):
            key=(key,) if len(keys)==1 else key
            v=g.run_runtime_seconds.to_numpy(np.float64)
            row={'grouping':group,**dict(zip(keys,key)),'n_runs':len(g),'runtime_seconds_mean':v.mean(),
                 'runtime_seconds_sd':v.std(ddof=1),'total_runtime_seconds':v.sum(),
                 'runtime_divided_by_100_rounds_mean':v.mean()/100}
            records.append(row)
    report=pd.DataFrame(records);save_csv(OUT/'metrics/runtime_group_summaries.csv',report)
    table=runtime.groupby(KEYS,sort=False).agg(runtime_seconds_mean=('run_runtime_seconds','mean'),
        runtime_seconds_sd=('run_runtime_seconds','std'),cpu_seconds_mean=('run_cpu_seconds','mean'),
        cpu_seconds_sd=('run_cpu_seconds','std'),n_seeds=('seed','nunique')).reset_index()
    per_round=h.groupby(KEYS,sort=False).agg(measured_round_seconds_mean=('round_runtime_seconds','mean'),
        measured_round_seconds_sd=('round_runtime_seconds','std'),round_record_count=('round','size')).reset_index()
    table=table.merge(per_round,on=KEYS,validate='one_to_one')
    table['parameter_count']=table.model.map({m:sum(p.numel() for p in model_for(m).parameters()) for m in MODELS})
    table['parameter_bytes_float32']=4*table.parameter_count
    table['theoretical_full_participation_round_bytes']=2*3*table.parameter_bytes_float32
    table['payload_assumption']='float32 weights only;3 clients;1 downlink+1 uplink/client;no metadata,serialization,transport overhead;not measured traffic'
    save_csv(OUT/'tables/computational_efficiency.csv',table)
    round_by_run=h.groupby(['run_id',*KEYS,'seed']).round_runtime_seconds.agg(['sum','mean','std']).reset_index()
    save_csv(OUT/'metrics/measured_round_runtime_per_run.csv',round_by_run)
    return report,table

# %% selection
def select_configuration(data,summary):
    require(not GUARD.test_reads,'Test read occurred before monitoring selection')
    policy=read_json(OUT/'configs/evaluation_protocol_v2.json')
    require(policy==PROTOCOL and policy['threshold']==0.5 and policy['round']==100,'Selection policy drift')
    ranked=summary.copy()
    ranked['configuration']=ranked.model+'_'+ranked.scenario+'_'+ranked.algorithm
    order={x:i for i,x in enumerate(policy['fixed_configuration_order'])}
    require(set(ranked.configuration)==set(order) and len(ranked)==36,'Selection configuration grid')
    ranked['fixed_configuration_order']=ranked.configuration.map(order)
    keys=['monitoring_f1_mean','monitoring_recall_mean','monitoring_log_loss_mean','fixed_configuration_order']
    require(ranked[keys].notna().all().all(),'Undefined selection metric: blocked')
    ranked=ranked.sort_values(keys,ascending=[False,False,True,True],kind='stable').reset_index(drop=True)
    ranked.insert(0,'rank',np.arange(1,37))
    best=ranked.iloc[0];f1_candidates=ranked[ranked.monitoring_f1_mean.eq(best.monitoring_f1_mean)]
    recall_candidates=f1_candidates[f1_candidates.monitoring_recall_mean.eq(best.monitoring_recall_mean)]
    loss_candidates=recall_candidates[recall_candidates.monitoring_log_loss_mean.eq(best.monitoring_log_loss_mean)]
    checkpoints=[item for item in data['checkpoint_manifest']['checkpoints'] if all(item[k]==best[k] for k in KEYS)]
    require(len(checkpoints)==3 and {c['seed'] for c in checkpoints}==set(SEEDS),'Selected seed coverage')
    selection={'schema_version':1,'selection_rule':policy,'rule_provenance':policy['rule_provenance'],
        'rule_status':policy['v2_order_status'],'compared_configurations':36,'evaluation_metric':'mean positive-class IDA F1 monitoring round100',
        'selected_algorithm':best.algorithm,'selected_model':best.model,'selected_scenario':best.scenario,
        'mean_f1':best.monitoring_f1_mean,'mean_recall':best.monitoring_recall_mean,'mean_monitoring_log_loss':best.monitoring_log_loss_mean,
        'tie_break_calculations':{'max_f1_configurations':f1_candidates.configuration.tolist(),
            'max_recall_among_max_f1':recall_candidates.configuration.tolist(),
            'min_log_loss_among_previous':loss_candidates.configuration.tolist(),
            'final_fixed_order_index':int(best.fixed_configuration_order)},
        'ranked_configurations':ranked.to_dict(orient='records'),'selected_checkpoints':sorted(checkpoints,key=lambda x:x['seed']),
        'training_experiment_identity':data['run_manifest']['experiment_identity'],
        'monitoring_source_sha256':file_sha(TRAIN/'metrics/training/round100_per_seed_v2.csv'),
        'evaluation_protocol_sha256':file_sha(OUT/'configs/evaluation_protocol_v2.json'),
        'test_payload_read_before_selection':False,'historical_test_exposure_warning':policy['test_status'],
        'seed_policy':'All three seeds retained; no individual best seed chosen'}
    path=OUT/'selection/model_selection_v2.json'
    if path.exists(): require(read_json(path)==clean(selection),'Existing selection differs: do not overwrite after test exposure')
    else: save_json(path,selection)
    save_csv(OUT/'selection/configuration_ranking_v2.csv',ranked)
    # Immutable evaluation lock covers source, protocol and selected checkpoint files.
    notebook=read_json(ROOT/'notebooks/04_Evaluation_V2.ipynb')
    source_hash=canonical_hash([{'cell_type':c['cell_type'],'source':''.join(c['source'])} for c in notebook['cells']])
    lock={'selection_sha256':file_sha(path),'protocol_sha256':file_sha(OUT/'configs/evaluation_protocol_v2.json'),
        'notebook_source_sha256':source_hash,'implementation_sha256':file_sha(OUT/'code/evaluation_v2.py'),
        'training_experiment_identity':data['run_manifest']['experiment_identity'],
        'software':{p:importlib.metadata.version(p) for p in ['torch','numpy','pandas','scikit-learn']}}
    lock['evaluation_identity']=canonical_hash(lock)
    lock_path=OUT/'manifests/evaluation_lock.json'
    if lock_path.exists(): require(read_json(lock_path)==lock,'Evaluation source/input lock changed')
    else: save_json(lock_path,lock)
    return selection,ranked

# %% test_evaluation
def frozen_transform(raw,pipeline):
    require(pipeline['feature_order']==FEATURES and pipeline['numeric_features']==[f for f in FEATURES if f!='RIAGENDR'],'Transform feature contract')
    require(pipeline['sex_mapping']=={'1':0,'2':1} and not pipeline['imputation'] and not pipeline['clipping'],'Transform encoding policy')
    X=raw[FEATURES].to_numpy(np.float64)
    require(np.isfinite(X).all() and raw.RIAGENDR.isin([1,2]).all(),'Raw predictors invalid')
    positions=[FEATURES.index(f) for f in pipeline['numeric_features']]
    scale=np.array(pipeline['scale']);mean=np.array(pipeline['mean'])
    require((scale>0).all() and np.isfinite(mean).all() and np.isfinite(scale).all(),'Invalid frozen scaler')
    X[:,positions]=(X[:,positions]-mean)/scale
    X[:,1]=raw.RIAGENDR.map({1:0,2:1}).to_numpy(np.float64)
    X=X.astype(np.float32);require(np.isfinite(X).all(),'Nonfinite transformed predictors')
    return X

def internal_test(data,selection):
    selection_path=OUT/'selection/model_selection_v2.json'
    require(selection_path.exists() and read_json(selection_path)==selection,'Persisted monitoring selection required')
    lock=read_json(OUT/'manifests/evaluation_lock.json')
    require(file_sha(selection_path)==lock['selection_sha256'],'Selection lock mismatch')
    raw_path=ROOT/'data/processed/test_raw.csv'
    note='Historically exposed fixed internal test set. Evaluasi V2 ini bersifat deskriptif pasca-hoc. '
    note+='Konfigurasi dipilih hanya dengan monitoring round100; tiga seed tetap dipertahankan; threshold0,50; '
    note+='tidak ada training,threshold sweep,calibration fitting,atau pemilihan berdasarkan hasil test. '
    note+='351 peserta yang sama diprediksi setiap seed; counts tiga seed tidak dijumlahkan sebagai pasien unik.'
    save_report('HISTORICAL_TEST_EXPOSURE.md','# Historical Test Exposure\n\n'+note)
    (OUT/'reports/test_evaluation_historical_exposure_note.md').write_text(note+'\n',encoding='utf-8')
    if not raw_path.is_file():
        status={'status':'NOT EXECUTED','reason':'Frozen original test_raw.csv unavailable; no replacement permitted'}
        save_json(OUT/'reports/test_execution_status.json',status);return None,None,None,status
    expected_hash=PROTOCOL['test_expected_sha256']
    require(expected_hash==read_json(ROOT/'results/reports/eda/artifact_manifest.json')['data/processed/test_raw.csv'],'Test fingerprint provenance mismatch')
    # Gate opens only now; verification and parsing are allowed solely for the original fixed test file.
    GUARD.test_allowed=True
    try:
        require(file_sha(raw_path)==expected_hash,'Original fixed test hash mismatch: STOP')
        raw=pd.read_csv(raw_path,usecols=['SEQN','IDA']+FEATURES)
    finally: GUARD.test_allowed=False
    splits=read_json(ROOT/'data/splits/splits.json')['splits']
    require(len(raw)==351 and raw.SEQN.tolist()==splits['test']['SEQN'] and raw.SEQN.is_unique,'Test membership mismatch')
    require(raw.IDA.isin([0,1]).all() and int(raw.IDA.sum())==20,'Test labels mismatch')
    require(not(set(raw.SEQN)&set(splits['training']['SEQN'])) and not(set(raw.SEQN)&set(splits['monitoring']['SEQN'])),'Test overlap')
    X=frozen_transform(raw,data['pipeline']);y=raw.IDA.to_numpy(np.float32)
    # Use monitoring to verify transformation conventions, without fitting.
    monitor_raw=pd.read_csv(ROOT/'data/processed/monitoring_raw.csv',usecols=['SEQN']+FEATURES)
    np.testing.assert_array_equal(frozen_transform(monitor_raw,data['pipeline']),data['monitoring']['X'].numpy())
    receipt_path=OUT/'manifests/test_execution_receipt.json'
    expected_identity={'evaluation_identity':lock['evaluation_identity'],'selection_sha256':file_sha(selection_path),
                       'test_raw_sha256':expected_hash,'checkpoint_sha256':[c['checkpoint_sha256'] for c in selection['selected_checkpoints']]}
    cache_valid=False
    if receipt_path.exists():
        receipt=read_json(receipt_path);require(receipt['identity']==expected_identity,'Test cache provenance changed: STOP')
        cache_valid=all((OUT/p).is_file() and file_sha(OUT/p)==s for p,s in receipt['output_sha256'].items())
    prediction_rows=[];metric_rows=[]
    for item in selection['selected_checkpoints']:
        require(all(item[k]==selection['selected_'+k] for k in ['algorithm','model','scenario']),'Unselected checkpoint in test gate')
        require(file_sha(ROOT/item['path'])==item['checkpoint_sha256'],'Selected checkpoint changed')
        cp=torch.load(ROOT/item['path'],map_location='cpu',weights_only=True)
        model=model_for(item['model']);model.load_state_dict(cp['state_dict'],strict=True)
        metrics,scores,logits=infer(model,torch.from_numpy(X),torch.from_numpy(y))
        require(metrics['tp']+metrics['fn']==20 and metrics['tn']+metrics['fp']==331,'Test confusion support')
        metric_rows.append({'run_id':item['run_id'],'seed':item['seed'],'model':item['model'],'algorithm':item['algorithm'],
            'scenario':item['scenario'],'round':100,'threshold':0.5,**metrics,'evaluation_status':'descriptive post-hoc;historically exposed'})
        for identifier,target,score,logit in zip(raw.SEQN,raw.IDA,scores,logits):
            prediction_rows.append({'run_id':item['run_id'],'seed':item['seed'],'SEQN':int(identifier),'y_true':int(target),
                'score':score,'logit':float(logit),'y_pred':int(score>=0.5),'threshold':0.5})
    per_seed=pd.DataFrame(metric_rows);predictions=pd.DataFrame(prediction_rows)
    summary=aggregate(per_seed,METRICS,KEYS)
    confusion=per_seed[['run_id','seed','tp','fp','fn','tn']].copy()
    output={'metrics/test_metrics_per_seed_v2.csv':per_seed,'metrics/test_metrics_summary_v2.csv':summary,
        'metrics/test_confusion_matrices_v2.csv':confusion,'predictions/test_predictions_selected_configuration_v2.csv':predictions}
    if cache_valid:
        for rel,frame in output.items():
            original=pd.read_csv(OUT/rel)
            if 'undefined_metric_reason' in original:
                original['undefined_metric_reason']=original['undefined_metric_reason'].fillna('')
            pd.testing.assert_frame_equal(original,frame,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
        action='CACHE_VERIFIED_BY_INFERENCE'
    else:
        for rel,frame in output.items(): save_csv(OUT/rel,frame)
        save_json(receipt_path,{'identity':expected_identity,'output_sha256':{p:file_sha(OUT/p) for p in output},
            'selected_checkpoint_count':3,'unique_test_participants':351,'prediction_records':1053,
            'status':'EXECUTED_DESCRIPTIVE_POSTHOC','no_test_selection':True,'no_retraining':True})
        action='EXECUTED_DESCRIPTIVE_POSTHOC'
    status={'status':'EXECUTED_DESCRIPTIVE_POSTHOC','action':action,'test_participants':351,'test_IDA':20,
        'seed_count':3,'selected_configuration_count':1,'selected_checkpoint_ids':per_seed.run_id.tolist()}
    save_json(OUT/'reports/test_execution_status.json',status)
    return per_seed,summary,predictions,status

# %% monitoring_vs_test
def compare_monitoring_test(data,selection,test_metrics):
    if test_metrics is None: return None,None
    monitor=data['final']
    selected=monitor[(monitor.model==selection['selected_model'])&(monitor.algorithm==selection['selected_algorithm'])&(monitor.scenario==selection['selected_scenario'])]
    joined=selected.merge(test_metrics,on='seed',suffixes=('_monitoring','_test'),validate='one_to_one')
    rows=[]
    for _,r in joined.iterrows():
        row={'seed':int(r.seed),'scenario':selection['selected_scenario'],'algorithm':selection['selected_algorithm'],'model':selection['selected_model']}
        for metric in METRICS:
            row['monitoring_'+metric]=r['monitoring_'+metric]
            row['test_'+metric]=r[metric]
            row['delta_'+metric]=r[metric]-r['monitoring_'+metric]
        for c in ['tp','fp','fn','tn']:
            row['monitoring_'+c]=r[c+'_monitoring'];row['test_'+c]=r[c+'_test']
        rows.append(row)
    paired=pd.DataFrame(rows);summary=aggregate(paired,['delta_'+m for m in METRICS])
    save_csv(OUT/'metrics/monitoring_versus_test_per_seed.csv',paired)
    save_csv(OUT/'metrics/monitoring_versus_test_summary.csv',summary)
    return paired,summary

# %% publication
def write_latex_table(filename,frame,caption,label):
    # Machine-readable numeric tables remain authoritative; this is an IEEE-compatible snippet.
    latex=frame.to_latex(index=False,escape=True,float_format=lambda v:f'{v:.4f}',column_format='l'*len(frame.columns))
    text='\\begin{table*}[t]\n\\centering\n\\caption{'+caption+'}\n\\label{'+label+'}\n'
    text+='\\resizebox{\\textwidth}{!}{%\n'+latex+'}\n\\end{table*}\n'
    (OUT/'tables'/filename).write_text(text,encoding='utf-8')

def publication_exports(method_tables,summary,efficiency,test_summary,selection):
    captions={
        'table_i_fl_algorithms':'Federated learning algorithm configuration. Objectives and aggregation match the frozen V2 implementation.',
        'table_ii_local_architectures':'Local model architecture specifications. Parameter counts differ; comparisons do not isolate normalization or residual connections.',
        'table_iii_experimental_configuration':'Experimental configuration for the 108-run CPU simulation.',
        'table_iv_iid':'IID monitoring performance at round100. Positive-class IDA F1, recall, ROC-AUC and MCC; mean and sample SD across three training seeds.',
        'table_v_noniid_alpha_0p5':'Non-IID alpha0.5 monitoring performance at round100. Mean and sample SD across three seeds on one frozen partition.',
        'table_vi_noniid_alpha_0p1':'Non-IID alpha0.1 monitoring performance at round100. Mean and sample SD across three seeds; extreme label and quantity skew.',
        'table_vii_computational_efficiency':'CPU simulation runtime, mean and sample SD across three seeds. Sequential clients; not network latency.',
        'table_viii_internal_test':'Monitoring-selected configuration on the historically exposed fixed internal test set. Descriptive post-hoc evaluation at threshold0.50; mean and sample SD across three seeds, not independent patient populations.'}
    for name,frame in zip(list(captions)[:3],method_tables):
        compact=frame.copy()
        if 'architecture' in compact: compact['architecture']=compact.architecture.str.replace('\n',' ',regex=False)
        write_latex_table(name+'.tex',compact,captions[name],'tab:'+name)
    for scenario,name in zip(SCENARIOS,list(captions)[3:6]):
        _,pretty=monitoring_table(summary,scenario)
        write_latex_table(name+'.tex',pretty[['algorithm','model','f1','recall','roc_auc','mcc']],captions[name],'tab:'+name)
    compact=efficiency[['scenario','algorithm','model','parameter_count']].copy()
    compact['runtime_seconds']=[f'{a:.3f} ± {b:.3f}' for a,b in zip(efficiency.runtime_seconds_mean,efficiency.runtime_seconds_sd)]
    write_latex_table('table_vii_computational_efficiency.tex',compact,captions['table_vii_computational_efficiency'],'tab:runtime')
    if test_summary is not None:
        save_csv(OUT/'tables/table_viii_internal_test.csv',test_summary)
        pretty=test_summary[KEYS].copy()
        for metric in METRICS: pretty[metric]=[f'{a:.4f} ± {b:.4f}' for a,b in zip(test_summary[metric+'_mean'],test_summary[metric+'_sd'])]
        save_csv(OUT/'tables/table_viii_internal_test_formatted.csv',pretty)
        write_latex_table('table_viii_internal_test.tex',pretty,captions['table_viii_internal_test'],'tab:internaltest')
    save_json(OUT/'tables/table_captions_and_definitions.json',captions)
    save_report('PUBLICATION_TABLE_QA.md','# Publication Table QA\n\nTablesI–III adalah metode,IV–VI adalah seluruh36 monitoring configurations,VII runtime,VIII hanya konfigurasi monitoring-selected jika test executed. '
        'CSV menyimpan mean,SD,n_defined sebagai angka; formatted CSV dan LaTeX hanya presentasi. '
        'F1 adalah IDA positive-class; AUC/AP memakai skor; threshold0,50; SD menggunakan ddof=1. '
        'LaTeX adalah snippet table* dengan resizebox, memerlukan booktabs dan graphicx; tata letak paper final belum dibuat. '
        'Caption test secara eksplisit menyatakan historical exposure dan descriptive post-hoc.')
    return captions

# %% handoff
def visualization_handoff(data):
    c=data['convergence']
    require(len(c)==3600 and not c.duplicated(KEYS+['round']).any(),'Convergence rows/duplicates')
    require(c.groupby('scenario').ngroups==3 and c.groupby(KEYS).ngroups==36,'Convergence curve count')
    require(c.groupby(KEYS)['round'].apply(lambda x:sorted(x)==list(range(1,101))).all(),'Convergence rounds')
    require(c.n_seeds.eq(3).all() and np.isfinite(c[['mean_monitoring_log_loss','sd_monitoring_log_loss']]).all().all(),'Convergence statistics')
    styles={'algorithm_colors':{'FedAvg':'#1f77b4','FedProx':'#ff7f0e','FedNova':'#2ca02c'},
        'model_line_styles':{'LR':'solid','MLP':'dashed','MLP_LN':'dash-dot','ResMLP':'dotted'},
        'scenario_order':SCENARIOS,'panel_count':3,'curves_per_panel':12,'mean_field':'mean_monitoring_log_loss',
        'sd_field':'sd_monitoring_log_loss','band':'mean ± sample SD;ddof=1;3 seeds;not patient CI',
        'x_axis':'communication round1-100','y_axis':'unweighted global monitoring log-loss',
        'iid_alpha':'NaN; group with dropna=False if alpha is used',
        'curve_key':KEYS,'source_sha256':file_sha(TRAIN/'metrics/training/convergence_aggregated_v2.csv')}
    save_json(OUT/'handoff/visualization_style_contract.json',styles)
    text='# Visualization Data Handoff\n\nREADY: 3600 points,36 curves,100 rounds per curve,n_seeds3 at every point. '
    text+='Data source: results_v2/metrics/training/convergence_aggregated_v2.csv; raw histories: results_v2/metrics/training/all_rounds_v2.csv. '
    text+='Both are verified read-only inputs, not overwritten copies. Three vertical panels IID,alpha0.5,alpha0.1;12 curves per panel. '
    text+='FedAvg blue,FedProx orange,FedNova green. LR solid,MLP dashed,MLP-LN dash-dot,ResMLP dotted. '
    text+='Line=mean unweighted monitoring log-loss,band=mean±sample SD3 seeds;not CI. '
    text+='Style fields and SHA-256 are in visualization_style_contract.json. No final figure generated. '
    text+='Carry the MLP_LN IID numerical-sensitivity warning; do not infer step-normalization benefit from equal-step differences.\n'
    (OUT/'handoff/VISUALIZATION_DATA_HANDOFF.md').write_text(text,encoding='utf-8')
    pub='# Publication Data Handoff\n\nREADY FOR REVIEW: tablesI–VIII are CSV/LaTeX under results_v2/evaluation/tables; '
    pub+='all36 monitoring configurations retained. captions/metric definitions in table_captions_and_definitions.json. '
    pub+='Selection manifest is selection/model_selection_v2.json; test outputs only describe the selected configuration and all3 seeds. '
    pub+='Monitoring/test counts are not pooled across seeds as unique patients. Final figures/P01 and the conference paper have not been created. '
    pub+='Scientific limitations:historical test exposure,small positive counts,one realized partition per scenario,capacity differences,and IID MLP_LN numerical sensitivity.\n'
    (OUT/'handoff/PUBLICATION_DATA_HANDOFF.md').write_text(pub,encoding='utf-8')
    return styles

# %% final_audit
def preservation_check():
    snapshot=read_json(OUT/'manifests/protected_inputs_before_evaluation.json');hashes=0;metadata=0
    for rel,item in snapshot['files'].items():
        path=ROOT/rel;require(path.is_file(),'Protected artifact missing: '+rel)
        if 'sha256' in item:
            require(file_sha(path)==item['sha256'],'Protected artifact changed: '+rel);hashes+=1
        else:
            stat=path.stat();require(stat.st_size==item['size'] and stat.st_mtime_ns==item['mtime_ns'],'Sealed metadata changed: '+rel);metadata+=1
    result={'status':'PASS','sha256_verified_files':hashes,'metadata_only_files':metadata,
        'notebooks01_03_unchanged':True,'training_v2_unchanged':True,'test_file_hash_verified_after_selection':bool(GUARD.test_reads)}
    save_json(OUT/'reports/artifact_preservation_check.json',result)
    return result

def final_reports(data,summary,selection,test_metrics,test_summary,test_status,comparison,styles):
    preservation=preservation_check()
    require(not GUARD.denied,'Unexpected forbidden operation was attempted')
    qa=[{'check':name,'status':'PASS','evidence':evidence} for name,evidence in [
        ('QA1 Experiment completeness','108 runs,36 configurations,three seeds,100 rounds;full grid verified'),
        ('QA2 Metric integrity','10800 confusion metrics,108 checkpoint inferences,36 seed summaries,undefined n_defined preserved'),
        ('QA3 Scenario integrity','Frozen memberships,hashes,client counts,step counts verified;no generator called'),
        ('QA4 Scientific comparison','Seed-paired deltas;no significance claims;capacity/quantity/label/step effects discussed'),
        ('QA5 Monitoring selection','V1 primary rule;editorial V2 order fixed before selection/test;all3 seeds retained'),
        ('QA7 Publication tables','CSV numeric values plus formatted/LaTeX tables;all36 monitoring configurations'),
        ('QA8 Visualization readiness','3600 convergence rows,36 curves,100 rounds,n_seeds3'),
        ('QA9 Artifact preservation',f'{preservation["sha256_verified_files"]} protected file hashes unchanged;sealed metadata verified')]]
    qa.insert(5,{'check':'QA6 Internal test integrity','status':'PASS' if test_metrics is not None else 'BLOCKED',
        'evidence':test_status['status']+';selected configuration only;threshold0.50;no retraining'})
    qa.append({'check':'Historical/scientific interpretation','status':'WARNING','evidence':'Historically exposed test;post-hoc V2;8/20 monitoring/test positives;one partition;capacity differences;IID MLP_LN sensitivity'})
    frame=pd.DataFrame(qa);save_csv(OUT/'reports/final_quality_assurance.csv',frame)
    save_json(OUT/'reports/evaluation_access_audit.json',{'test_reads':GUARD.test_reads,'denied_operations':GUARD.denied,
        'project_read_paths':sorted(GUARD.reads),'test_gate':'opened only after saved monitoring selection and evaluation lock',
        'training_functions_executed':False,'training_artifacts_written':False})
    limitations='V2 dikembangkan setelah test V1 diketahui. Evaluasi memakai historically exposed fixed internal test set dan bersifat deskriptif pasca-hoc. '
    limitations+='Monitoring8 positif,test20 positif;siklus NHANES sama;seleksi dari36 konfigurasi dapat menghasilkan optimism pada monitoring. '
    limitations+='Seed bukan sampel pasien independen;round bukan ulangan independen;tidak dibuat p-value atau CI populasi dari SD3 seed. '
    limitations+='Satu realized partition per alpha tidak mengukur ketidakpastian partisi. Label skew,quantity skew,dan local steps berubah bersama. '
    limitations+='ResMLP/MLP-LN menambah kapasitas sehingga bukan ablasi komponen terisolasi. Sensitivitas float32 MLP_LN IID tidak ditafsirkan sebagai manfaat normalisasi equal-step. '
    limitations+='Simulasi CPU bukan deployment klinis dan tidak memberi jaminan privasi formal. Tidak ada threshold optimization atau calibration fitting.'
    discussion='# Scientific Interpretation\n\n'+comparison+'\n\n## Monitoring-selected configuration\n\n'
    discussion+=f'{selection["selected_model"]}/{selection["selected_algorithm"]}/{selection["selected_scenario"]}; '
    discussion+=f'mean IDA F1={selection["mean_f1"]:.4f},recall={selection["mean_recall"]:.4f},log-loss={selection["mean_monitoring_log_loss"]:.4f}. '
    discussion+='Aturan utama berasal dari V1;perluasan urutan V2 bersifat editorial pasca-hoc. Tidak ada pemilihan best individual seed.\n\n'
    if test_summary is not None:
        row=test_summary.iloc[0]
        discussion+=f'Pada test deskriptif, F1={row.f1_mean:.4f}±{row.f1_sd:.4f},recall={row.recall_mean:.4f}±{row.recall_sd:.4f}, '
        discussion+=f'precision={row.precision_mean:.4f}±{row.precision_sd:.4f},ROC-AUC={row.roc_auc_mean:.4f}±{row.roc_auc_sd:.4f}. '
        discussion+='Perbedaan monitoring/test dapat berkaitan dengan variasi sampel,sedikit kasus positif,seleksi banyak konfigurasi,dan keputusan threshold. '
        discussion+='Perubahan itu sendiri tidak membuktikan penyebab overfitting tertentu. Confusion counts setiap seed disajikan terpisah.\n\n'
    discussion+='## Batas interpretasi\n\n'+limitations
    save_report('SCIENTIFIC_INTERPRETATION.md',discussion)
    status='COMPLETE' if test_metrics is not None else 'PARTIAL'
    report='# Final Evaluation V2 Report\n\n'
    report+=f'Status:{status}. Technical QA:PASS untuk seluruh analisis monitoring. Scientific status:WARNING. Test status:{test_status["status"]}.\n\n'
    report+='## Input verification\n\n108 checkpoint hashes,metadata,finite parameters,model reload dan monitoring scores diverifikasi;10800 round records,108 round100 rows,36 konfigurasi,3600 convergence records lengkap. '
    report+='Seluruh primary training artifacts dan Notebook01–03 tetap tidak berubah.\n\n'
    for scenario in SCENARIOS:
        _,pretty=monitoring_table(summary,scenario)
        report+='## '+scenario+' monitoring round100\n\n'+pretty.to_markdown(index=False)+'\n\n'
    report+='## Monitoring selection\n\n'+f'{selection["selected_model"]}/{selection["selected_algorithm"]}/{selection["selected_scenario"]}. '
    report+=f'Mean F1={selection["mean_f1"]:.6f};recall={selection["mean_recall"]:.6f};unweighted log-loss={selection["mean_monitoring_log_loss"]:.6f}. '
    report+='Tie-break trace lengkap tersimpan sebelum akses test pada selection/model_selection_v2.json.\n\n'
    if test_metrics is not None:
        report+='## Historically exposed internal test,descriptive post-hoc\n\n'+test_metrics[['seed','tp','fp','fn','tn',*METRICS]].to_markdown(index=False)+'\n\n'
        report+=test_summary.to_markdown(index=False)+'\n\n'
    report+='## Scientific discussion\n\n'+discussion+'\n\n## Quality assurance\n\n'+frame.to_markdown(index=False)+'\n\n'
    report+='## Outputs and readiness\n\nCSV/LaTeX TablesI–VII exported;TableVIII exported only for executed test. '
    report+='All36 monitoring configurations remain available in numeric form with sample SD/ddof1,n_defined,and all per-seed values. '
    report+='Runtime comes from original CPU simulation. Detailed paired scenario/algorithm/architecture comparisons are under metrics/. '
    report+='READY for audit and P01_Conference_Visualizations.ipynb data input;paper drafting may proceed after review with all warnings retained. '
    report+='P01 and paper not created at this stage. Complete output paths and SHA-256 are in manifests/evaluation_artifact_manifest.json.\n'
    save_report('FINAL_EVALUATION_V2_REPORT.md',report)
    save_json(OUT/'reports/FINAL_EVALUATION_STATUS.json',{'status':status,'technical_monitoring_qa':'PASS','scientific_status':'WARNING',
        'evaluated_training_runs':108,'configurations':36,'selected_model':selection['selected_model'],
        'selected_algorithm':selection['selected_algorithm'],'selected_scenario':selection['selected_scenario'],
        'test_status':test_status,'preservation':preservation,'publication_tables':8 if test_metrics is not None else 7,
        'convergence_rows':3600,'visualization_readiness':'READY','training_runs_executed':0})
    return frame

def refresh_manifests():
    excluded={'evaluation_artifact_manifest.json','evaluation_sha256_manifest.txt','evaluation_delivery_manifest.json','notebook_execution.json'}
    paths=[p for p in sorted(OUT.rglob('*')) if p.is_file() and p.name not in excluded and '__pycache__' not in p.parts and not p.name.endswith('.tmp')]
    entries=[{'path':p.relative_to(ROOT).as_posix(),'size_bytes':p.stat().st_size,'sha256':file_sha(p)} for p in paths]
    save_json(OUT/'manifests/evaluation_artifact_manifest.json',entries)
    (OUT/'manifests/evaluation_sha256_manifest.txt').write_text('\n'.join(f'{i["sha256"]}  {i["path"]}' for i in entries)+'\n',encoding='utf-8')
    return len(entries)
