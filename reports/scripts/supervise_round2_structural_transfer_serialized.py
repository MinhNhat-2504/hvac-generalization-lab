"""Resume frozen study through the scalar-index serialization amendment."""
import subprocess
import supervise_round2_structural_transfer as base
from run_round2_structural_transfer_serialized import verify_fix

def existing():
    p=subprocess.run(['wsl','-d','Ubuntu','--','ps','-eo','pid=,args='],capture_output=True,text=True)
    if p.returncode:raise RuntimeError('CannotinspectWSL;noduplicateworker')
    return [line for line in p.stdout.splitlines() if 'python' in line and 'run_round2_structural_transfer' in line]

if __name__=='__main__':
    try:
        verify_fix();base.SCRIPT='reports/scripts/run_round2_structural_transfer_serialized.py';base.existing=existing;base.main();verify_fix()
    except Exception as error:base.status(status='failed',error=repr(error));raise
