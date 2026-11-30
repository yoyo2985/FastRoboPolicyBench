"""Pad a measured-width metadata banner; preserve the full simulation image."""
import argparse,hashlib,json,shutil,subprocess,textwrap
from pathlib import Path
from PIL import ImageFont
p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);out=a.output.resolve();rows=[]
fontsource=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf');shutil.copyfile(fontsource,out/'annotation_font.ttf');font=ImageFont.truetype(str(fontsource),16)
for i,r in enumerate(json.loads(a.manifest.read_text())):
 src=Path(r['path']).resolve();probe=json.loads(subprocess.check_output(['/usr/bin/ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height','-of','json',str(src)]));size=probe['streams'][0];width=max(384,int(size['width']));width+=width%2
 raw=[str(r['method']),f'seed {r["seed"]} | success {r["success"]}',f'NFE {r["nfe"]} | C {r["chunk"]}',f'playback {r["playback_speed"]}x | control {r["control_fps"]}Hz','simulation; not inference speed']
 lines=[part for line in raw for part in textwrap.wrap(line,width=max(20,(width-16)//10))];text='\n'.join(lines);measured=[font.getbbox(line)[2]-font.getbbox(line)[0] for line in lines];assert max(measured)<=width-16
 banner=max(112,len(lines)*20+12);banner+=banner%2;x=(width-int(size['width']))//2;label=out/f'label_{i:03d}.txt';label.write_text(text);dst=out/f'annotated_{i:03d}.mp4'
 vf=f'pad={width}:ih+{banner}:{x}:{banner}:color=black,drawtext=fontfile=annotation_font.ttf:textfile={label.name}:expansion=none:fontcolor=white:fontsize=16:line_spacing=4:x=8:y=6'
 subprocess.run(['/usr/bin/ffmpeg','-nostdin','-v','error','-n','-i',str(src),'-vf',vf,'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart','-c:a','copy',str(dst)],cwd=out,check=True)
 rows.append(dict(r,index=i,source=str(src),output=str(dst),status='ANNOTATED',source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),output_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),label=text,banner_pixels=banner,canvas_width=width,source_image_x_offset=x,measured_max_text_width=max(measured),font_sha256=hashlib.sha256(fontsource.read_bytes()).hexdigest(),scope='Development illustration; complete source image retained with external padding, no policy inference or new formal episode; playback does not measure inference speed'))
(out/'video_index.json').write_text(json.dumps(rows,indent=2));print('ALL_SIX_WIDTH_MEASURED_METADATA_BANNERS_RENDERED')
