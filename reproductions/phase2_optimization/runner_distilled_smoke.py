"""CPU selection regression: student deployment must bypass adaptive/teacher loading."""
from pathlib import Path
from reproductions.phase2_optimization.runner import distilled_policy

def main():
    calls=[];sentinel=object()
    def loader(base,student,device):calls.append((base,student,device));return sentinel
    base=Path('base.ckpt');student=Path('student.pt')
    assert distilled_policy(base,student,'cpu',loader) is sentinel
    assert calls==[(base,student,'cpu')]
    try:distilled_policy(base,None,'cpu',loader)
    except ValueError:pass
    else:raise AssertionError('Missing student accepted')
    assert len(calls)==1
    print('DISTILLED_DEPLOYMENT_SELECTION_PASSED')

if __name__=='__main__':main()
