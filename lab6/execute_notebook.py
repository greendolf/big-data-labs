"""Execute the notebook with this Python environment and local runtime files."""
import json
import os
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
runtime = root / 'lab6' / 'runtime'
kernel = runtime / 'jupyter' / 'kernels' / 'lab6-local'
kernel.mkdir(parents=True, exist_ok=True)
(kernel / 'kernel.json').write_text(json.dumps({'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'], 'display_name': 'Lab 6 local', 'language': 'python'}), encoding='utf-8')
os.environ.update(JUPYTER_PATH=str(runtime / 'jupyter'), JUPYTER_RUNTIME_DIR=str(runtime), IPYTHONDIR=str(runtime), MPLCONFIGDIR=str(runtime))
path = root / 'lab6' / 'lab6_devops.ipynb'
notebook = nbformat.read(path, as_version=4)
NotebookClient(notebook, timeout=120, kernel_name='lab6-local', resources={'metadata': {'path': str(root)}}).execute()
nbformat.write(notebook, path)
