"""Verify completed outputs, provenance, conservation and presentation files."""
from pathlib import Path
import hashlib,json
import numpy as np
from PIL import Image
from analyze import R,P,load,gap
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
checks=[]
for c in P['cases']:
    name=c.get('run_id',c['id']);a,t,status=load(name)
    geometry=[json.loads(l) for l in (R/'runs'/f'{name}.geometry.jsonl').read_text().splitlines()]
    execution=json.loads((R/'derived'/f'{name}-execution.json').read_text())
    q=dict(case=name,complete=status['completed_steps']==status['requested_steps'] and not status['error'],
        reaches_requested_time=bool(abs(t[-1]-c['duration_s'])<1e-12),expected_frames=len(t)==c['steps']//c['stride']+1,
        monotone_times=bool((np.diff(t)>0).all()),geometry_times_match=np.array_equal(t,[g['time'] for g in geometry]),
        finite=bool(np.isfinite(a).all()),constant_particle_mass=bool((a[:,:,33]==a[0,:,33]).all()),
        all_liquid=bool((a[:,:,35]==1).all()),enthalpy_unchanged=bool((a[:,:,36]==3000).all()),
        positive_detF=bool((np.linalg.det(a[:,:,6:15].reshape(*a.shape[:2],3,3))>0).all()),
        initial_x_symmetry_error_m=abs(float(np.average(a[0,:,0],weights=a[0,:,33]))-.5),
        initial_z_symmetry_error_m=abs(float(np.average(a[0,:,2],weights=a[0,:,33]))-.5),
        minimum_footprint_gap_m=min(float(gap(f[:,:3],f[:,34],c['variant']).min()) for f in a),
        executable_and_sources_match=all(sha(R/p)==h for p,h in execution['source_hashes'].items()),
        exit_code=execution['exit_code'])
    assert all(q[k] for k in ['complete','reaches_requested_time','expected_frames','monotone_times','geometry_times_match','finite','constant_particle_mass','all_liquid','enthalpy_unchanged','positive_detF','executable_and_sources_match']),q
    assert q['minimum_footprint_gap_m']>=-1.01e-8 and q['initial_x_symmetry_error_m']<1e-12 and q['initial_z_symmetry_error_m']<1e-12 and q['exit_code']==0,q
    checks.append(q)
initial=[load(c.get('run_id',c['id']))[0][0] for c in P['cases']]
mass_difference=abs(float(initial[0][:,33].sum()-initial[1][:,33].sum()))
assert mass_difference<1e-10
report=all(sha(Path(p))==h for p,h in P['protected_hashes'].items())
baseline=all(sha(R.parent/'application-showcase'/p)==h for p,h in P['baseline_hashes'].items())
changed=[p.replace('\\','/') for p,h in P['baseline_hashes'].items() if p.replace('\\','/').startswith('src/') and sha(R/p)!=h]
assert report and baseline and changed==['src/objects.cuh'],changed
media={}
for style in ['surface','points']:
    with Image.open(R/'media'/f'comparison-{style}.gif') as im:
        media[style]=dict(frames=im.n_frames,size=im.size)
        assert im.n_frames>1 and im.size==(1440,540)
        im.seek(im.n_frames-1);im.load()
result=dict(cases=checks,equal_mass_difference_kg=mass_difference,report_sources_unchanged=report,
    baseline_sources_unchanged=baseline,modified_snapshot_headers=changed,media=media,
    incomplete_attempts=P.get('preserved_incomplete_attempts',[]),geometry_test_log='contact-stress-v3.log')
(R/'derived/verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
