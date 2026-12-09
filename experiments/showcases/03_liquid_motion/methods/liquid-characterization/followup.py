from pathlib import Path
import sys,json,hashlib,subprocess
R=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();base=json.loads((R/'protocol.json').read_text());cases=[]
for name in ('column-baseline','column-halfdt'):
 c=next(c.copy() for c in base['cases'] if c['id']==name);c['id']+='-long';c['steps']=round(1/c['dt']);cases.append(c)
protocol=dict(reason='Both initial column comparisons retain motion at 0.3s; extend to 1s to assess settling rather than infer it from a transient endpoint.',authorization='User explicitly answered: Extend both to 1 second',execution='Fresh runs from identical initial data using the same executable; original 0.3s raw runs remain unchanged. Fresh trajectories are compared separately, not spliced.',cases=cases)
p=R/'followup-protocol.json';encoded=json.dumps(protocol,indent=2)
if p.exists():assert p.read_text()==encoded
else:p.write_text(encoded)
for c in cases:(R/'inputs'/f'{c["id"]}.txt').write_text(' '.join(str(c[k]) for k in ('mode','n','dt','steps','stride','transfer','pic','viscosity')))
if '--setup' in sys.argv:raise SystemExit
pv=R/'provenance.json';prov=json.loads(pv.read_text());assert prov['executable_sha256']==sha(R/'check.exe');prov['followup_driver_sha256']=sha(Path(__file__));prov['followup_protocol_sha256']=sha(p)
for c in cases:
 name=c['id']
 if any((R/'runs').glob(name+'.*')):raise SystemExit('Refusing overwrite: '+name)
 args=[str(R/'check.exe'),str(R/'inputs'/f'{name}.txt'),str(R/'runs'/name)]
 with (R/'runs'/f'{name}.log').open('w') as f:r=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT)
 prov['cases'].append(dict(id=name,command=args,exit_code=r.returncode,raw_hashes={str(p.relative_to(R)):sha(p) for p in (R/'runs').glob(name+'.*')}));pv.write_text(json.dumps(prov,indent=2));print(name,'exit',r.returncode,flush=True)
