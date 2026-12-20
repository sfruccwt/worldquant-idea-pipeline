"""Share local account artifacts between the primary checkout and research worktrees."""
from pathlib import Path
import subprocess

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE
if (CODE / '.git').is_file():
    ROOT = Path(subprocess.check_output(
        ['git','rev-parse','--path-format=absolute','--git-common-dir'],
        cwd=CODE,text=True,encoding='utf-8').strip()).parent
OUTPUT = ROOT/'output'
