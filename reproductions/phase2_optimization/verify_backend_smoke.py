"""CPU gate fixture: actual backend drift must never verify as frozen FP32."""
import json,tempfile
from pathlib import Path
from reproductions.phase2_optimization.verify_final_results import verify_backend

def main():
 summary=dict(precision='fp32',tf32_matmul=False,tf32_cudnn=False,graph=False,compile=False,rollout_batch=10)
 job=dict(task='pusht',precision='fp32',tf32_matmul=False,tf32_cudnn=False)
 request=dict(precision='fp32',graph=False,compile=False,inference_mode=False,batch=10)
 with tempfile.TemporaryDirectory() as folder:
  root=Path(folder)
  def save(value):(root/'request.json').write_text(json.dumps(value))
  save(request);verify_backend(summary,job,root)
  for key,value in [('precision','fp16'),('precision','bf16'),('tf32_matmul',True),('tf32_cudnn',True),('graph',True),('compile',True),('rollout_batch',4)]:
   bad=dict(summary,**{key:value})
   try:verify_backend(bad,job,root)
   except ValueError:pass
   else:raise AssertionError('Accepted summary drift '+key)
  for key in summary:
   bad=dict(summary);del bad[key]
   try:verify_backend(bad,job,root)
   except ValueError:pass
   else:raise AssertionError('Accepted missing backend '+key)
  for key,value in [('inference_mode',True),('batch',4),('graph',True),('compile',True),('precision','fp16')]:
   save(dict(request,**{key:value}))
   try:verify_backend(summary,job,root)
   except ValueError:pass
   else:raise AssertionError('Accepted request drift '+key)
 print('FROZEN_PUSH_T_BACKEND_DRIFT_REJECTION_PASSED')

if __name__=='__main__':main()
