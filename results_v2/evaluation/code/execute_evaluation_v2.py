"""Execute only Notebook04 V2 and save all outputs, including failure evidence."""
from pathlib import Path
import asyncio
import json
import sys
import time
import nbformat
from nbclient import NotebookClient

sys.stdout.reconfigure(encoding='utf-8');sys.stderr.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'results_v2/evaluation'
if sys.platform=='win32': asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
path=ROOT/'notebooks/04_Evaluation_V2.ipynb';nb=nbformat.read(path,as_version=4)
started=time.perf_counter();error=None

def progress(cell,cell_index,**kwargs):
    if cell.cell_type=='code':
        print('Completed code cell',cell_index,flush=True)
        for output in cell.get('outputs',[]):
            if output.output_type=='stream': print(output.get('text','')[-2000:],end='',flush=True)
    nbformat.write(nb,path)

try:
    NotebookClient(nb,timeout=3600,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}},on_cell_executed=progress).execute()
except Exception as exc: error=exc
finally: nbformat.write(nb,path)
errors=[o for c in nb.cells if c.cell_type=='code' for o in c.get('outputs',[]) if o.output_type=='error']
receipt={'status':'PASS' if error is None and not errors else 'BLOCKED',
    'code_cells':sum(c.cell_type=='code' for c in nb.cells),
    'executed_code_cells':sum(c.cell_type=='code' and c.execution_count is not None for c in nb.cells),
    'cell_errors':len(errors),'elapsed_seconds':time.perf_counter()-started,'exception':str(error) if error else None}
(OUT/'reports/notebook_execution.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps(receipt,indent=2),flush=True)
if error: raise error
