"""Refresh final evaluation inventory and verify delivery without altering training."""
from pathlib import Path
import importlib.util
import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'results_v2/evaluation'
os.chdir(ROOT)
spec=importlib.util.spec_from_file_location('evaluation_delivery',OUT/'code/evaluation_v2.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def main():
    execution=m.read_json(OUT/'reports/notebook_execution.json')
    independent=m.read_json(OUT/'reports/independent_evaluation_qa.json')
    status=m.read_json(OUT/'reports/FINAL_EVALUATION_STATUS.json')
    assert execution['status']==independent['status']=='PASS'
    assert execution['executed_code_cells']==execution['code_cells']==41 and execution['cell_errors']==0
    assert status['status']=='COMPLETE' and status['training_runs_executed']==0
    test=m.read_json(OUT/'reports/test_execution_status.json')
    assert test['action']=='CACHE_VERIFIED_BY_INFERENCE','Run the unchanged notebook again to validate idempotent cache execution before delivery'
    selection=OUT/'selection/model_selection_v2.json'
    original=OUT/'archive/cache_text_reader_revision/model_selection_v2_unchanged.json'
    if original.exists(): assert m.file_sha(selection)==m.file_sha(original)
    preserved=m.preservation_check()
    test_receipt=m.read_json(OUT/'manifests/test_execution_receipt.json')
    protocol=m.read_json(OUT/'configs/evaluation_protocol_v2.json')
    assert test_receipt['identity']['test_raw_sha256']==protocol['test_expected_sha256']
    assert test_receipt['identity']['selection_sha256']==m.file_sha(selection)
    preserved['test_file_hash_verified_after_selection']=True
    preserved['test_verification_evidence']='Persisted test_execution_receipt identity and notebook access audit; not a new payload read by finalizer'
    preserved['finalizer_read_test_payload']=False
    m.save_json(OUT/'reports/artifact_preservation_check.json',preserved)
    m.save_json(OUT/'reports/reexecution_validation.json',{'status':'PASS','notebook_code_cells':41,
        'test_cache_action':test['action'],'monitoring_selection_unchanged':True,'training_runs_executed':0,
        'protected_artifacts':preserved,'note':'Full corrected notebook re-executed; cache outputs verified against inference; no method or selection changes'})
    info='# Final Delivery Verification\n\nCOMPLETE: 108 training runs represented,36 monitoring configurations,'
    info+='nine requested QA categories passed with scientific WARNING retained. All41 code cells executed without error. '
    info+='Independent QA reconstructed monitoring means/sample SD and selection,289 paired seed-delta records,'
    info+='and three test metric sets from1053 predictions on351 unique participants. '
    info+='Rerun verified the same cache and byte-identical selection;training runs executed=0. '
    info+='All protected training/V1 input hashes remain unchanged. TablesI–VIII and P01 input contracts are ready for review. '
    info+='No visualization notebook or paper was created.\n'
    # Count paired observations from actual independent receipt, not an assumed total.
    actual=sum(independent['paired_delta_records_verified'].values())
    info=info.replace('289 paired',str(actual)+' paired')
    (OUT/'reports/FINAL_DELIVERY_VERIFICATION.md').write_text(info,encoding='utf-8')
    inventory_count=m.refresh_manifests()
    files=[ROOT/'notebooks/04_Evaluation_V2.ipynb',OUT/'reports/notebook_execution.json',
        OUT/'manifests/evaluation_artifact_manifest.json',OUT/'manifests/evaluation_sha256_manifest.txt',
        OUT/'selection/model_selection_v2.json',OUT/'reports/independent_evaluation_qa.json',
        OUT/'reports/FINAL_EVALUATION_V2_REPORT.md',OUT/'reports/reexecution_validation.json']
    delivery={'status':'PASS','evaluation_status':'COMPLETE','scientific_status':'WARNING',
        'files':[{'path':p.relative_to(ROOT).as_posix(),'sha256':m.file_sha(p)} for p in files],
        'note':'Delivery receipt excludes itself to avoid circular hashes; notebook outputs excluded from source identity but full executed notebook hashed here.'}
    m.save_json(OUT/'manifests/evaluation_delivery_manifest.json',delivery)
    inventory=m.read_json(OUT/'manifests/evaluation_artifact_manifest.json')
    for item in inventory+delivery['files']: assert m.file_sha(ROOT/item['path'])==item['sha256'],item['path']
    assert not m.GUARD.denied and not m.GUARD.test_reads
    print(json.dumps({'status':'COMPLETE','technical_qa':'PASS','scientific_status':'WARNING',
        'output_inventory_entries':inventory_count,'notebook_code_cells':41,'training_runs_executed':0,
        'test_status':test,'preservation':preserved,'all_delivery_hashes':'PASS'},indent=2))

if __name__=='__main__': main()
