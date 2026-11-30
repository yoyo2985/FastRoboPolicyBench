"""Render the authored history without altering scientific claims."""
import argparse,hashlib,json,re
from pathlib import Path
import markdown
p=argparse.ArgumentParser();p.add_argument('--markdown',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--scope',required=True);a=p.parse_args()
source=a.markdown.read_text(encoding='utf-8');hp=a.markdown.with_suffix('.html');old=hp.read_text(encoding='utf-8');prefix=old[:old.index('<body>')+6]
md=markdown.Markdown(extensions=['tables','fenced_code','toc']);body=md.convert(source);html=prefix+'<div class="toc">'+md.toc+'</div>'+body+'</body></html>'
headings=len(re.findall(r'^## ',source,re.M));assert html.count('<h2')==headings
assert markdown.markdown(source.strip().split('\n\n')[-1],extensions=['tables','fenced_code']) in body
images=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',source);missing=[x for x in images if not (a.markdown.parent/x).exists()];assert not missing,missing
hp.write_text(html,encoding='utf-8',newline='\n')
receipt=dict(markdown=str(a.markdown),markdown_sha256=hashlib.sha256(a.markdown.read_bytes()).hexdigest(),html=str(hp),html_sha256=hashlib.sha256(hp.read_bytes()).hexdigest(),characters=len(source),headings=headings,embedded_figures=len(images),missing_images=missing,scope=a.scope,html_h2_sections=html.count('<h2'),html_complete=True)
a.receipt.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(receipt,ensure_ascii=False))
