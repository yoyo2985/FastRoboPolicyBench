"""DAgger-style developer-state aggregation; teacher labels mixed with demonstrations."""
import os,sys
import numpy as np
from reproductions.phase2_optimization import train_flow_phase2 as trainer
from reproductions.datasets.policy_windows import PolicyWindows

def main():
 path=sys.argv[sys.argv.index('--student-labels')+1] if '--student-labels' in sys.argv else os.environ['STUDENT_STATE_LABELS'];labels=np.load(path)
 mixture=float(sys.argv[sys.argv.index('--mixture')+1]) if '--mixture' in sys.argv else .25
 if not 0<mixture<1:raise ValueError('mixture must be in (0,1)')
 if labels['teacher_actions'].shape[1:]!=(16,2):raise ValueError('Full sixteen-position teacher plan required')
 class MixedWindows(PolicyWindows):
  calls=0
  def __init__(self,episodes):
   super().__init__(episodes);self.original_count=len(self.index)
   self.aggregate=MixedWindows.calls==0;MixedWindows.calls+=1
   # 25% label windows, 75% demonstration windows; deterministic cyclic oversampling.
   self.extra=int(self.original_count*mixture/(1-mixture)) if self.aggregate else 0
  def __len__(self):return self.original_count+self.extra
  def __getitem__(self,index):
   if index<self.original_count:return super().__getitem__(index)
   j=(index-self.original_count)%len(labels['teacher_actions'])
   return dict(obs=labels['history_frames'][j],action=labels['teacher_actions'][j],target_valid=np.ones(16,dtype=bool))
 trainer.PolicyWindows=MixedWindows
 print('PROJECT_AGGREGATION labels='+path+' training_fraction='+str(mixture)+' validation=original_demonstrations',flush=True)
 trainer.main()
if __name__=='__main__':main()
