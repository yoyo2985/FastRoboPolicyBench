"""Re-run the selected horizon-aware method or one unchanged baseline."""
import argparse,hashlib,inspect,json
from pathlib import Path
import horizon_gated_adapter12_20261111 as h
from completion_timing_instrument_20261111 import instrument
m=h.m;ROOT=h.ROOT
ap=argparse.ArgumentParser();ap.add_argument('--task',required=True)
ap.add_argument('--method',choices=['new12','old10','dp','rti'],default='new12');ap.add_argument('--label',required=True)
ap.add_argument('--n',type=int,default=50);ap.add_argument('--batch',type=int);ap.add_argument('--seed',type=int,default=13000000)
a=ap.parse_args();a.batch=a.batch or (50 if m.TASK=='pusht' else 25 if m.TASK=='blockpush' else 10)
a.variant='student' if a.method in ['new12','old10'] else a.method;a.index=0;a.chunk=2;a.refresh=10 if a.method=='old10' else 12;a.gain=.25;a.limit=.05
ns=dict(m.__dict__);ns['ROOT']=ROOT
ns['Student']=lambda p,payload,refresh,chunk,gain,limit:(m.Student(p,payload['legacy_payload'],10,2,.25,.05) if a.method=='old10' else h.Student(p,payload,a.batch))
exec(compile(instrument(inspect.getsource(m.evaluate)),str(__file__)+'::eval','exec'),ns);ns['evaluate'](a)
p=ROOT/a.label/'metadata.json';meta=json.loads(p.read_text());meta.update({'selected_method':a.method,
 'dispatch':'H<12 uses short-horizon learned gate; H>=12 uses bounded vector adapter',
 'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'controller_sha256':hashlib.sha256(Path(h.__file__).read_bytes()).hexdigest()});m.dump(p,meta)
