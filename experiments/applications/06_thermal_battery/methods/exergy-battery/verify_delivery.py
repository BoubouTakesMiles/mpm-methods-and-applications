from pathlib import Path
import hashlib,json,subprocess,sys,platform
import numpy as np
import matplotlib
from PIL import Image,__version__ as pillow_version
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
prov=json.loads((R/'provenance.json').read_text())
source_unchanged=all(sha(R/'snapshot'/'src'/name)==value for name,value in prov['source_hashes'].items())
assert source_unchanged
reports={p:sha(Path(p))==h for p,h in prov['reports_before'].items()};assert all(reports.values())
images={}
for p in (R/'media').iterdir():
 with Image.open(p) as im:
  frames=getattr(im,'n_frames',1)
  for j in range(frames):im.seek(j);im.load()
  images[p.name]=dict(width=im.width,height=im.height,frames=frames,sha256=sha(p))
with Image.open(R/'media'/'charging-comparison.gif') as im:
 samples=[]
 for j in [0,15,30,im.n_frames-1]:
  im.seek(j);small=im.convert('RGB');small.thumbnail((600,430));samples.append(small)
 sheet=Image.new('RGB',(1200,860),'white')
 for j,im in enumerate(samples):sheet.paste(im,((j%2)*600,(j//2)*430))
 sheet.save(R/'derived'/'animation-check.png')
software=dict(python=sys.version,numpy=np.__version__,matplotlib=matplotlib.__version__,pillow=pillow_version,platform=platform.platform())
software['cuda_compiler']=subprocess.check_output([str(R.parent/'cuda-toolkit-12.6'/'bin'/'nvcc.exe'),'--version'],text=True)
software['gpu_driver']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
manifest=dict(source_unchanged=source_unchanged,reports_unchanged=reports,software=software,images=images,
 files={str(p.relative_to(R)):sha(p) for p in R.iterdir() if p.is_file()},
 raw_runs={p.name:{str(q.relative_to(p)):dict(bytes=q.stat().st_size,sha256=sha(q)) for q in p.iterdir() if q.is_file()} for p in (R/'runs').iterdir()},
 notes='Raw results preserved. Main comparisons moderate-refined and hotter-refined. All pilot and sensitivity cases retained. No report edits.')
(R/'derived'/'delivery-manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(dict(source_unchanged=source_unchanged,reports_unchanged=reports,images=images),indent=2))
