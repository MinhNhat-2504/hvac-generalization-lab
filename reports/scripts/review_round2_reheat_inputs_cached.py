"""Run the frozen reviewer with eager NPZ reads; identical data/algorithm.

The original reviewer repeatedly indexed compressed arrays inside its loop.
Cache copies once; do not edit its locked source or the recorded protocol.
"""
import json
import numpy as np
import review_round2_reheat_inputs as frozen
from run_round2_room_dynamics import sha,write


class EagerNPZ:
    def __init__(self,reader):
        self.files=reader.files.copy();self.arrays={k:reader[k] for k in self.files};reader.close()
    def __getitem__(self,key):return self.arrays[key]
    def __enter__(self):return self
    def __exit__(self,*args):self.arrays.clear()


def main():
    plan=json.loads((frozen.OUT/'trace_protocol.json').read_text())
    source=frozen.REPO/'reports/scripts/review_round2_reheat_inputs.py'
    if sha(source)!=plan['sources'][source.name]:raise ValueError('Frozen reviewer differs')
    native=np.load
    def cached(*args,**kwargs):
        r=native(*args,**kwargs)
        return EagerNPZ(r) if isinstance(r,np.lib.npyio.NpzFile) else r
    try:
        np.load=cached;frozen.main()
    finally:np.load=native
    write(frozen.OUT/'review_io_addendum.json',dict(status='complete_verified',wrapper_sha256=sha(__file__),
        frozen_reviewer_sha256=sha(source),review_sha256=sha(frozen.OUT/'verified_review.json'),
        scope='First review process stopped during repeated NPZ decompression before writing results. Same frozen reviewer rerun with eager array caching only; no algorithm/data/protocol/learner changes.'))


if __name__=='__main__':main()
