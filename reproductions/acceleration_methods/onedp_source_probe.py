"""Probe author-owned OneDP release routes; never implements an approximate OneDP."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.request import Request, urlopen


class Links(HTMLParser):
    def __init__(self): super().__init__(); self.links=[]
    def handle_starttag(self, tag, attrs):
        if tag=='a': self.links.extend(v for k,v in attrs if k=='href')


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    result=[]
    for name,url in [('project','https://research.nvidia.com/labs/cosmos-lab/onedp/'),
                     ('author','https://zhendong-wang.github.io/'),
                     ('paper','https://proceedings.mlr.press/v267/wang25ba.html')]:
        try:
            with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=20) as response:
                data=response.read(); final=response.url
            (a.output/(name+'.html')).write_bytes(data)
            links=Links();links.feed(data.decode('utf-8',errors='replace'))
            result.append(dict(name=name,url=url,final_url=final,sha256=hashlib.sha256(data).hexdigest(),
                               github_links=[x for x in links.links if 'github.com' in x],all_links=links.links))
        except Exception as e:result.append(dict(name=name,url=url,error=repr(e)))
    (a.output/'probe.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps([{k:v for k,v in x.items() if k!='all_links'} for x in result],indent=2))


if __name__=='__main__':main()
