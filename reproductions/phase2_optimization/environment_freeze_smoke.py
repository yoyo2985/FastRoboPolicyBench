"""CPU fallback test; no torch, simulator, GPU or external command executes."""
import tempfile,json
from pathlib import Path
from unittest.mock import patch
from reproductions.phase2_optimization import environment_freeze as e

def main():
 with tempfile.TemporaryDirectory(dir='runs') as temp:
  root=Path(temp)
  for d in ('reproductions','scripts/archive','third_party/rti-locked'):(root/d).mkdir(parents=True)
  file=root/'scripts/archive/source.py';file.write_text('x=1\n',encoding='utf-8')
  with patch.object(e,'command',lambda argv:dict(argv=argv,status='CPU_FIXTURE_COMMAND_UNAVAILABLE')),patch.object(e.importlib.util,'find_spec',lambda name:None):
   result=e.capture(root,no_torch=True)
  assert result['torch']['status']=='SKIPPED_CPU_FIXTURE' and result['module_sources']['mujoco']['status']=='NOT_AVAILABLE'
  assert len(result['source_manifest']['files'])==1 and result['source_manifest']['files'][0]['sha256']==e.sha(file)
  assert set(result['selected_environment'])=={'CUDA_VISIBLE_DEVICES','MUJOCO_GL','OMP_NUM_THREADS','MKL_NUM_THREADS'}
  json.dumps(result)
 print('CPU_ENVIRONMENT_FREEZE_FALLBACK_PASS; no external commands, torch or GPU')
if __name__=='__main__':main()
