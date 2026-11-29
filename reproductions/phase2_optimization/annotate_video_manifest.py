"""Pad a metadata banner above source frames; never cover or replace originals."""
import argparse,json,subprocess,hashlib,textwrap
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--ffmpeg',default='ffmpeg');p.add_argument('--fontfile',type=Path);p.add_argument('--render',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);out=a.output.resolve();records=json.loads(a.manifest.read_text());rows=[]
 # All filter textfiles use local basenames and cwd=output: no Windows drive colon,
 # whitespace or shell quoting is ever passed through the ffmpeg filter parser.
 for i,r in enumerate(records):
  required=['path','method','seed','nfe','chunk','success','control_fps','playback_speed'];missing=[k for k in required if k not in r or r[k] is None];row=dict(index=i,source=r.get('path'),status='PENDING_MISSING_METADATA',missing=','.join(missing))
  if not missing:
   row.update({k:r[k] for k in required if k!='path'})
   row['provenance']={k:r[k] for k in ('source_episodes','source_summary','parity_receipt','weight_sha256','batch','inference_seed') if k in r}
   src=Path(r['path']).resolve();dst=out/f'annotated_{i:03d}.mp4';label='\n'.join([str(r['method']),f'seed {r["seed"]} | success {r["success"]}',f'NFE {r["nfe"]} | C {r["chunk"]}',f'playback {r["playback_speed"]}x | control {r["control_fps"]}Hz','simulation; not inference speed']);text=out/f'label_{i:03d}.txt'
   if text.exists() or dst.exists():raise FileExistsError(f'Output names already exist: {dst}')
   # Wrap unexpectedly long method/config labels rather than clipping them.
   lines=[part for line in label.splitlines() for part in textwrap.wrap(line,width=57)];label='\n'.join(lines);text.write_text(label,encoding='utf-8');banner=max(112,len(lines)*20+12);banner+=banner%2;row.update(status='READY',output=str(dst),label=label,banner_pixels=banner,actual_video_fps=r.get('actual_video_fps'),scope='source frames preserved below added black banner; simulation playback not inference speed')
   if not src.exists():row['status']='PENDING_MISSING_SOURCE'
   elif a.render:
    row['source_sha256']=hashlib.sha256(src.read_bytes()).hexdigest();filtertext=f'pad=iw:ih+{banner}:0:{banner}:color=black,drawtext=textfile={text.name}:expansion=none:fontcolor=white:fontsize=16:line_spacing=4:x=8:y=6'
    if a.fontfile:
     import shutil
     font=out/'annotation_font.ttf'
     if not font.exists():shutil.copyfile(a.fontfile,font)
     filtertext+=':fontfile=annotation_font.ttf'
    subprocess.run([a.ffmpeg,'-nostdin','-n','-i',str(src),'-vf',filtertext,'-c:v','libx264','-crf','18','-c:a','copy',str(dst)],cwd=out,check=True);row['status']='ANNOTATED';row['output_sha256']=hashlib.sha256(dst.read_bytes()).hexdigest()
  rows.append(row)
 index=out/'video_index.json'
 if index.exists():raise FileExistsError(index)
 index.write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
