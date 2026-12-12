import os,sys,psutil
from pathlib import Path
for p in psutil.process_iter(['pid','cmdline']):
 cmd=p.info['cmdline'] or []
 if p.pid!=os.getpid() and '--arm' not in cmd and any(str(x).endswith('measure_round2_public_morning_signals.py') for x in cmd):p.terminate();print('Stopped ONLY read-only queue',p.pid)
