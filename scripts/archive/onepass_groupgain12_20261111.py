"""One-pass local feedback with gains separated by actuator type."""
import argparse,hashlib,json,shutil
from pathlib import Path
import torch
from torch import nn
import onepass_gain12_20261111 as o
m=o.m;H,DA,DO=o.H,o.DA,o.DO
ORIGINAL_ROOT=o.ROOT
ROOT=Path('/mnt/d/CPS-runtime/runs/onepass_groupgain12_20261111')/m.TASK
OriginalGainNet=o.GainNet

class GroupGainNet(nn.Module):
    def __init__(self,n):
        super().__init__();self.groups=2*len(m.GRIP) if m.GRIP else 1
        self.net=nn.Sequential(nn.Linear(n,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,H*self.groups))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        index=[2*(i//10)+(1 if i in m.GRIP else 0) for i in range(DA)] if m.GRIP else [0]*DA
        self.register_buffer('group_index',torch.tensor(index,dtype=torch.long),persistent=False)
    def forward(self,x):
        gain=(2*self.net(x).sigmoid()).reshape(-1,H,self.groups)
        return gain[...,self.group_index] if m.GRIP else gain

o.GainNet=GroupGainNet;o.ROOT=ROOT

def copy_block(a):
    assert m.TASK=='blockpush';out=ROOT/'train0';out.mkdir(parents=True,exist_ok=True)
    for name in ['student.pt','selection.json','training.json']:
        if not (out/name).exists():shutil.copy2(ORIGINAL_ROOT/'train0'/name,out/name)
    payload=torch.load(out/'student.pt',map_location='cpu');old=OriginalGainNet(payload['input_dim']).eval();new=GroupGainNet(payload['input_dim']).eval()
    old.load_state_dict(payload['state_dict']);new.load_state_dict(payload['state_dict']);torch.manual_seed(20261121)
    with torch.no_grad():x=torch.randn(256,payload['input_dim']);assert torch.equal(old(x),new(x))
    m.dump(out/'reuse_frozen.json',{'source':str(ORIGINAL_ROOT/'train0/student.pt'),
      'source_sha256':hashlib.sha256((ORIGINAL_ROOT/'train0/student.pt').read_bytes()).hexdigest(),
      'copied_sha256':hashlib.sha256((out/'student.pt').read_bytes()).hexdigest(),'non_gripper_gain_exact_parity':True,
      'development_results':str(ORIGINAL_ROOT),'confirmation_results':'/mnt/d/CPS-runtime/runs/confirm_onepass_gain12_20261111/blockpush'})

def train(a):
    o.train(a)
    p=ROOT/'train0/training.json';d=json.loads(p.read_text());d.update({'gain_groups':'continuous pose and gripper for each arm; a single group for2D push actions',
      'group_map':[2*(i//10)+(1 if i in m.GRIP else 0) for i in range(DA)] if m.GRIP else [0]*DA,
      'group_driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()});m.dump(p,d)

def evaluate(a):
    o.evaluate(a)
    p=ROOT/a.label/'metadata.json';d=json.loads(p.read_text());d['gain_groups']='separate continuous and gripper gains per arm'
    d['group_driver_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();m.dump(p,d)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['copy_block','prepare','train','eval']);ap.add_argument('--task',required=True)
    ap.add_argument('--n',type=int,default=50);ap.add_argument('--batch',type=int,default=10);ap.add_argument('--seed',type=int,default=13000000)
    ap.add_argument('--label',default='new12');ap.add_argument('--base-only',action='store_true');a=ap.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True);{'copy_block':copy_block,'prepare':o.prepare,'train':train,'eval':evaluate}[a.mode](a)
