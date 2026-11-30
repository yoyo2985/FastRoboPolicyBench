"""Decode and inspect every annotated illustration; never runs policy inference."""
import argparse,json,subprocess,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);records=json.loads(a.index.read_text());rows=[]
for r in records:
 assert r['status']=='ANNOTATED'
 video=Path(r['output']);actual=hashlib.sha256(video.read_bytes()).hexdigest();assert actual==r['output_sha256']
 probe=json.loads(subprocess.check_output(['/usr/bin/ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration','-show_entries','format=duration','-of','json',str(video)]))
 stream=probe['streams'][0];num,den=map(int,stream['avg_frame_rate'].split('/'));fps=num/den
 assert abs(fps-float(r['actual_video_fps']))<1e-8
 decode=subprocess.run(['/usr/bin/ffmpeg','-nostdin','-v','error','-i',str(video),'-f','null','-'],capture_output=True,text=True)
 assert decode.returncode==0 and not decode.stderr,decode.stderr
 frame=a.output/f'annotated_{r["index"]:03d}_frame.png'
 subprocess.run(['/usr/bin/ffmpeg','-nostdin','-v','error','-n','-i',str(video),'-frames:v','1',str(frame)],check=True)
 rows.append(dict(index=r['index'],method=r['method'],seed=r['seed'],success=r['success'],sha256=actual,video=str(video),frame=str(frame),probe=probe,status='HASH_FPS_AND_FULL_DECODE_VERIFIED',scope='Playback and metadata verification, not inference speed or formal policy evaluation'))
assert len(rows)==6
(a.output/'verification.json').write_text(json.dumps(dict(status='ALL_SIX_VIDEOS_DECODE_VERIFIED_VISUAL_REVIEW_PENDING',index_sha256=hashlib.sha256(a.index.read_bytes()).hexdigest(),records=rows),indent=2))
print('ALL_SIX_VIDEOS_DECODE_VERIFIED_VISUAL_REVIEW_PENDING')
