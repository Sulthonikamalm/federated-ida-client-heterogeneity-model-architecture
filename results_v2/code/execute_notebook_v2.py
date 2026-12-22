"""Execute V2 and preserve notebook outputs even on errors; do not execute V1."""
import asyncio
import json
import sys
import time
from pathlib import Path
import nbformat
from nbclient import NotebookClient

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parents[2]
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
path = ROOT/'notebooks/03_Federated_Training_V2.ipynb'
notebook = nbformat.read(path, as_version=4)
started = time.perf_counter()
error = None

def progress(cell, cell_index, **kwargs):
    if cell.cell_type == 'code':
        print(f'Cell {cell_index} completed', flush=True)
        for output in cell.get('outputs', []):
            if output.output_type == 'stream':
                print(output.get('text', '')[-30000:], end='', flush=True)
    nbformat.write(notebook, path)

try:
    NotebookClient(notebook, timeout=14400, kernel_name='python3',
        resources={'metadata': {'path': str(ROOT)}}, on_cell_executed=progress).execute()
except Exception as exc:
    error = exc
finally:
    nbformat.write(notebook, path)
errors = [o for c in notebook.cells if c.cell_type == 'code' for o in c.get('outputs', []) if o.output_type == 'error']
summary = {'status': 'PASS' if error is None and not errors else 'BLOCKED',
           'executed_code_cells': sum(c.cell_type == 'code' and c.execution_count is not None for c in notebook.cells),
           'total_code_cells': sum(c.cell_type == 'code' for c in notebook.cells), 'cell_errors': len(errors),
           'elapsed_seconds': time.perf_counter()-started, 'error': str(error) if error else None}
(ROOT/'results_v2/reports/notebook_execution_v2.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2), flush=True)
if error: raise error
