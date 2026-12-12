"""Metadata-only receipt serialization adapter; frozen runner/model unchanged."""
import argparse
from pathlib import Path
import time
import run_round2_structural_transfer as base

ORIGINAL_WRITE=base.write

def normalized_receipt(path,data):
    if Path(path).name.endswith('.receipt.json'):
        # The target returned by public selection can be numpy.int64. Convert
        # this INDEX only; never coerce action/features/prediction arrays here.
        value=dict(data);index=int(value['target'])
        if index!=value['target']:raise ValueError('Nonintegral public target')
        value['target']=index
        return value
    return data

def receipt_write(path,data):return ORIGINAL_WRITE(path,normalized_receipt(path,data))

def verify_fix():
    p=base.read(base.OUT/'runtime_fix_lock.json')
    assert p['protocol_sha256']==base.sha(base.OUT/'protocol.json')
    for n,h in p['sources'].items():assert base.sha(base.REPO/'reports/scripts'/n)==h
    assert p['change']=='Onlynumpypublictargetindex->PythonintinreceiptJSON'

def main():
    verify_fix();parser=argparse.ArgumentParser();parser.add_argument('command',choices=['generate','baseline','worker','case']);parser.add_argument('--index',type=int);a=parser.parse_args()
    base.write=receipt_write
    # The existing case coordinator reexecutes __file__ for its child phases;
    # route those through this same audited serialization-only adapter.
    base.__file__=str(Path(__file__).resolve())
    getattr(base,a.command)(a.index) if a.command in ('baseline','worker','case') else getattr(base,a.command)()

if __name__=='__main__':
    try:main()
    except Exception as error:ORIGINAL_WRITE(base.OUT/'error.json',dict(adapter='serialization_only',error=repr(error),updated_at=time.time()));raise
