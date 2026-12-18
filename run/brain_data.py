"""Local research artifacts belong to the primary checkout."""
from pathlib import Path
import subprocess

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE
if (CODE / '.git').is_file():
    common = subprocess.check_output(
        ['git', 'rev-parse', '--path-format=absolute', '--git-common-dir'], cwd=CODE, text=True,
        encoding='utf-8').strip()
    ROOT = Path(common).parent
OUTPUT = ROOT / 'output'
