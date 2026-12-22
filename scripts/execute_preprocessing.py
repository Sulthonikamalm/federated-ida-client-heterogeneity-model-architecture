"""Execute Notebook02 completely, retain outputs, and run critical unit tests."""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
path = ROOT/'notebooks/02_Data_Preprocessing.ipynb'
notebook = nbformat.read(path, as_version=4)

def progress(cell, cell_index, **kwargs):
    if cell.cell_type == 'code':
        print(f'Cell {cell_index}: completed', flush=True)

try:
    NotebookClient(notebook, timeout=300, kernel_name='python3',
                   resources={'metadata': {'path': str(ROOT)}}, on_cell_executed=progress).execute()
finally:
    nbformat.write(notebook, path)
reports = ROOT/'results/reports/preprocessing'
reports.mkdir(parents=True, exist_ok=True)
command = [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_preprocessing.py', '-v']
run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding='utf-8')
(reports/'unit_test_results.txt').write_text(run.stdout+run.stderr, encoding='utf-8')
errors = [o for c in notebook.cells if c.cell_type == 'code' for o in c.outputs if o.output_type == 'error']
summary = {'status': 'PASS' if run.returncode == 0 and not errors else 'BLOCKED',
           'executed_code_cells': sum(c.cell_type == 'code' and c.execution_count is not None for c in notebook.cells),
           'notebook_errors': len(errors), 'unit_tests_exit_code': run.returncode, 'unit_tests_command': command}
(reports/'notebook_execution.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(run.stdout+run.stderr)
print(json.dumps(summary, indent=2))
if summary['status'] != 'PASS':
    raise SystemExit(1)
