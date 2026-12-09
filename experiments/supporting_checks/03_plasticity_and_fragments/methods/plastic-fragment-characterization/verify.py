from pathlib import Path
import json,hashlib
import numpy as np
R=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();cfg=json.loads((R/'protocol.json').read_text());prov=json.loads((R/'provenance.json').read_text());results=json.loads((R/'derived/results.json').read_text())
assert len(prov['cases'])==len(cfg['cases'])==len(results['cases'])
assert all(sha(R/p)==h for c in prov['cases'] for p,h in c['raw_hashes'].items())
assert all(sha(Path(cfg['source'])/n)==h==sha(R/'snapshot'/n) for n,h in prov['source_hashes'].items())
for name,key in [('check.cu','harness_sha256'),('run.py','driver_sha256'),('check.exe','executable_sha256'),('protocol.json','protocol_sha256')]:assert sha(R/name)==prov[key]
checks=[]
for r in results['cases']:
 c=r['case'];name=c['id'];status=r['status'];p=next(p for p in prov['cases'] if p['id']==name)
 assert (p['exit_code']==0)==(not status['error'])
 assert r['mass_unchanged'] and r['phase_unchanged'] and r['enthalpy_unchanged']
 logs=[json.loads(l) for l in (R/'runs'/f'{name}.mixed.jsonl').read_text().splitlines()] if (R/'runs'/f'{name}.mixed.jsonl').exists() else []
 successful=[q for q in logs if q['residual']<=q['target']]
 assert len(successful)>=int(status['completed_steps'])
 steps=np.loadtxt(R/'runs'/f'{name}.steps.csv',delimiter=',',skiprows=1,ndmin=2)
 assert len(steps)==int(status['completed_steps']) and np.isfinite(steps).all()
 assert (R/'derived/figures'/f'{name}.png').is_file()
 loading_reference_error=None
 if not c['mode']:
  meta=np.loadtxt(R/'runs'/f'{name}.frames.csv',delimiter=',',skiprows=1,ndmin=2);frames=np.memmap(R/'runs'/f'{name}.bin',dtype='<f8',mode='r').reshape(len(meta),c['np']**3,37)
  fp=np.eye(3);reference={0:(np.eye(3),fp.copy())}
  for k in range(1,201):
   lam=1+(c['stretch']-1)*k/200;total=np.diag([lam,lam**-.5,lam**-.5]);fe=total@np.linalg.inv(fp);u,s,vh=np.linalg.svd(fe);clamped=np.clip(s,.8,1.2)
   if np.any(clamped!=s) or np.linalg.det(fp)!=1:
    limited=(u*clamped)@vh;trial=np.linalg.solve(limited,fe@fp);scale=np.cbrt(np.linalg.det(trial));fe=scale*limited;fp=trial/scale
   reference[k]=(fe.copy(),fp.copy())
  loading_reference_error=0.
  for f,m in zip(frames,meta):
   if m[0]!=0:continue
   fe,fp=reference[int(m[1])];loading_reference_error=max(loading_reference_error,float(np.max(np.abs(f[:,6:15]-fe.ravel()))),float(np.max(np.abs(f[:,15:24]-fp.ravel()))))
  assert loading_reference_error<1e-10
 checks.append(dict(case=name,completed_steps=int(status['completed_steps']),requested_steps=c['steps'],error=status['error'],native_mixed_records=len(logs),successful_native_records=len(successful),max_com_drift=r['max_com_drift'],max_momentum=r['max_momentum'],kinematic_loading_numpy_reference_max_error=loading_reference_error))
out=dict(cases=checks,source_unchanged=True,raw_hashes_verified=True,experiment_images_present=True,analysis_sha256=sha(R/'analyze.py'),results_sha256=sha(R/'derived/results.json'))
(R/'derived/verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
