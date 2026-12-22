"""Execute every notebook cell and retain outputs, including diagnostics on error."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient
import asyncio
import sys

if sys.platform=='win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'notebooks/01_EDA_Anemia.ipynb'
nb=nbformat.read(path,as_version=4)
def progress(cell,cell_index,**kwargs):
    if cell.cell_type=='code': print(f'Cell {cell_index}: {cell.source.splitlines()[0][:90]}',flush=True)
client=NotebookClient(nb,timeout=600,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}},on_cell_executed=progress)
try:
    client.execute()
finally:
    nbformat.write(nb,path)
errors=[o for c in nb.cells if c.cell_type=='code' for o in c.outputs if o.output_type=='error']
if errors: raise RuntimeError(f'{len(errors)} notebook cell errors.')
print('Notebook executed from start to finish; zero cell errors.',flush=True)
