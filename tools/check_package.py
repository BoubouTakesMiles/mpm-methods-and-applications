"""Check report assets, replay paths, HTML links and package SHA-256 hashes."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import unquote,urlsplit
import hashlib,json,re
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
class Links(HTMLParser):
    def __init__(self):super().__init__();self.values=[]
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ('href','src') and v:self.values.append(v)
def main():
    errors=[];manifest=json.loads((ROOT/'manifests/files.json').read_text(encoding='utf-8'))
    for row in manifest['files']:
        p=ROOT/row['destination']
        if not p.is_file():errors.append('Missing '+row['destination'])
        elif p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:errors.append('Changed '+row['destination'])
    count=0
    for p in ROOT.rglob('*.html'):
        if 'reruns' in p.parts or 'rebuilt' in p.parts:continue
        parser=Links();parser.feed(p.read_text(encoding='utf-8'))
        for s in parser.values:
            url=urlsplit(s)
            if url.scheme or url.netloc or not url.path:continue
            q=(p.parent/unquote(url.path)).resolve();count+=1
            if not q.exists():errors.append(f'Broken link {p.relative_to(ROOT)} -> {s}')
            elif not q.is_relative_to(ROOT):errors.append(f'Link outside package {p.relative_to(ROOT)} -> {s}')
    text=(ROOT/'report/main.tex').read_text(encoding='utf-8-sig')
    for f in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',text):
        if not (ROOT/'report'/f).is_file():errors.append('Missing report figure '+f)
    catalog=json.loads((ROOT/'catalog.json').read_text(encoding='utf-8'))
    ids=[c['id'] for c in catalog['cases']]
    if len(ids)!=len(set(ids)):errors.append('Duplicate case IDs')
    for c in catalog['cases']:
        for arg in c['command']:
            if arg.startswith('{root}/') and not (ROOT/arg[7:]).is_file():errors.append('Missing replay file '+arg)
        for f in c['raw']:
            if not (ROOT/f).is_file():errors.append('Missing raw file '+f)
    result={'passed':not errors,'hashed_files':len(manifest['files']),'local_html_links':count,'cases':len(ids),'builds':len(catalog['builds']),'errors':errors}
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if not errors else 1)
if __name__=='__main__':main()
