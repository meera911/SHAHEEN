"""Interpret saved controller state without mislabelling completed experiments."""
from pathlib import Path
import re


def training_state(record,process_root=Path('/proc')):
    if not record:return {}
    value=dict(record);stage=str(value.get('stage',''))
    complete=bool(re.search(r'\bcomplete(?:d)?\b',stage,re.I)) and not value.get('error')
    if complete:
        value.update(state='completed',interrupted=False,running=False)
        return value
    try:
        pid=int(value['controller_pid'])
        live=pid>0 and b'run_8b_finetuning.py' in (process_root/str(pid)/'cmdline').read_bytes()
    except (OSError,ValueError,KeyError,TypeError):live=False
    value.update(running=live,interrupted=not live,state='running' if live else 'failed' if value.get('error') else 'interrupted')
    if not live and not value.get('error'):value['stage']='Stopped; resume required'
    return value
