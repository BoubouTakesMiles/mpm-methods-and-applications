"""Publish the bounce version alongside the retained melting scene."""
from pathlib import Path
import argparse,json,hashlib,shutil
STAGE=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,required=True);p.add_argument('--allow-partial',action='store_true');a=p.parse_args();ROOT=a.destination.resolve()
UNIT='09_boubou_bounce';REL=Path('experiments/applications')/UNIT;DEST=ROOT/REL;BUILD=ROOT/'software/builds/boubou_bounce';MAIN='soft-bounce-5s'
assert ROOT.name=='capstone_final' and not DEST.exists() and not BUILD.exists()
summary=json.loads((STAGE/'cases'/MAIN/'derived/summary.json').read_text());assert summary['completed_requested_duration'] or a.allow_partial
duration=summary['simulated_time_s'];partial=not summary['completed_requested_duration'];movie='BOUBOU-bouncing-partial.mp4' if partial else 'BOUBOU-bouncing-5s.mp4'
assert summary['enthalpy_unchanged_every_saved_frame'] and summary['all_particles_remain_solid'] and summary['maximum_Fp_identity_error']==0
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
report_hashes={name:sha(ROOT/name) for name in ['report/main.tex','report/capstone-report.pdf']}
DEST.mkdir(parents=True);BUILD.mkdir(parents=True)
for name in ['cases','inputs','methods']:shutil.copytree(STAGE/name,DEST/name,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copytree(STAGE/'software/source',BUILD/'source')
for name in ['solver.exe','build.cmd','build.log','cuda-version.txt','gpu-version.txt']:shutil.copy2(STAGE/'software'/name,BUILD/name)
catalog=json.loads((ROOT/'catalog.json').read_text());cases=[]
for C in sorted((DEST/'cases').iterdir()):
 if not C.is_dir():continue
 rec=json.loads((C/'record.json').read_text());main=C.name==MAIN
 same_build=rec['executable_sha256']==sha(BUILD/'solver.exe')
 bid='boubou_bounce' if same_build else 'boubou_bounce_apic_check'
 exe=BUILD/'solver.exe' if same_build else C/'raw/solver.exe';src=BUILD/'source/scene.cu' if same_build else C/'raw/source/scene.cu'
 catalog['builds'][bid]={'id':bid,'executable':exe.relative_to(ROOT).as_posix(),'entry':src.relative_to(ROOT).as_posix(),'source_files':sum(f.is_file() for f in src.parent.rglob('*')),'original_executable_sha256':sha(exe),'flags':['-std=c++17','-arch=sm_89','--fmad=false','-O2'],'original_path':rec['command'][0]}
 entry={'id':UNIT+'/'+C.name,'name':C.name,'unit':UNIT,'path':C.relative_to(ROOT).as_posix(),'role':('presentation_partial' if partial else 'presentation') if main else 'setup_check',
 'report_locator':'Presentation introduction; outside the unchanged report','inclusion_reason':'User-requested soft elastic BOUBOU drop and bounce without heat transfer' if main else 'Retained damping/stiffness setup check, stopped by AM during tuning',
 'build':bid,'command':['{root}/'+exe.relative_to(ROOT).as_posix(),'{root}/'+(C/'inputs/boubou.particles.txt').relative_to(ROOT).as_posix(),'{output}/simulation']+rec['command'][3:],
 'environment':{},'output_prefix':'simulation','inputs':[f.relative_to(ROOT).as_posix() for f in (C/'inputs').iterdir() if f.is_file()],
 'raw':[f.relative_to(ROOT).as_posix() for f in (C/'raw').rglob('*') if f.is_file()],'fields':38,'recorded_exit_code':rec.get('exit_code'),'original_record':(C/'record.json').relative_to(ROOT).as_posix()}
 (C/'replay.json').write_text(json.dumps(entry,indent=2));cases.append(entry)
catalog['cases'].extend(cases);catalog['units'].append({'id':UNIT,'title':'BOUBOU: elastic drop and bounce','path':REL.as_posix(),'report_locator':'Presentation introduction; outside the unchanged report','reason':'User-requested soft elastic drop, no heat transfer; user subsequently requested stopping and saving at the current time','figures':[],'notes':f'9,950 particles; {duration:g} s saved from a 5 s target, stopped by user. Purely elastic material and stability-limited time steps.','cases':[c['id'] for c in cases],'sources':['boubou-intro/bounce-20261202']})
(ROOT/'catalog.json').write_text(json.dumps(catalog,indent=2))
media=f'cases/{MAIN}/derived/'
trial_rows=''.join(f'<tr><td><a href="cases/{c["name"]}/record.json">{c["name"]}</a></td><td>{c["role"]}</td><td>{c["recorded_exit_code"]}</td></tr>' for c in cases)
(DEST/'index.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BOUBOU — elastic bounce</title><style>body{{font:16px/1.55 system-ui;background:#111c29;color:#e3e9f0;max-width:1200px;margin:auto;padding:30px}}a{{color:#8fceef}}video,img{{width:100%;border-radius:8px}}td,th{{padding:10px;text-align:left}}</style>
<nav><a href="../../../index.html">Project home</a> · <a href="../08_boubou_intro/index.html">Melting version</a> · <a href="README.md">Instructions</a></nav>
<h1>BOUBOU: elastic drop and bounce</h1><p><strong>9,950 particles · {duration:g} simulated seconds · {summary['wall_seconds']/60:.1f} minutes wall time.</strong></p>
<p>Stopped at the user's request after the main rebounds and settling. The original 5 s target was not completed. The run stopped at a saved frame without a numerical failure.</p>
<video controls loop playsinline preload="metadata" poster="{media}frame-0.000s.png"><source src="{media}{movie}" type="video/mp4"></video>
<p>The word starts 0.06 m above the floor. The soft letters deform and rebound under gravity. Heat transfer is disabled, enthalpy is unchanged, all particles remain solid, and plastic deformation is disabled. Rebounds come from the elastic model, not animation keyframes. Numerical and contact losses can reduce successive rebounds.</p>
<h2>Saved states</h2><img src="{media}sequence.png" alt="BOUBOU elastic drop sequence">
<h2>Measured motion</h2><img src="{media}response.png" alt="Letter centre heights and vertical velocities">
<p><a href="{media}summary.json">Verified results and rebound peaks</a> · <a href="{media}letter-response.csv">Measurements</a> · <a href="cases/{MAIN}/inputs/scene.json">Parameters</a> · <a href="../../../software/builds/boubou_bounce/source/scene.cu">CUDA driver</a> · <a href="cases/{MAIN}/raw/simulation.timesteps.csv">Actual time steps</a></p>
<h2>Run records</h2><table><tr><th>Case</th><th>Role</th><th>Exit code</th></tr>{trial_rows}</table><p>Two initial transfer/stiffness checks were stopped by AM during setup. Their raw records remain separate. This is a presentation demonstration, not calibrated rubber. The original report and the melting version remain unchanged.</p></html>''',encoding='utf-8')
(DEST/'README.md').write_text(f'''# BOUBOU elastic bounce

Requested 2 December 2026: soft elastic letters lifted slightly above the floor, bounce, no heat transfer, initially a 5 s target. The user later chose the existing contact model and then requested stopping at the current time. The saved result ends at {duration:g} s, after {summary['wall_seconds']/60:.1f} minutes wall time. This was a requested stop, not a numerical failure. Open `index.html` for the result.

The retained case `{MAIN}` keeps 9,950 particles. The initial lift is 0.06 m. Density is 1,000 kg/m³; shear modulus is 5,000 Pa; bulk modulus is 25,000 Pa. Gravity is 9.81 m/s². Plastic projection is explicitly bypassed in this separate build. The initial solid phase and enthalpy remain unchanged because the driver calls `step(dt, true, false)`. Conductivity and viscosity are zero. No restitution kicks, prescribed bouncing trajectories, or thermal solve are added. Rebounds lose amplitude and settle; the user chose to retain this contact model.

The mechanical grid has 64 cells per axis. Solid velocity transfer uses 99.5% FLIP and 0.5% PIC. The maximum step is 0.0025 s; the driver also limits each step to 80% of the solver's native speed limit and aligns output to 0.025 s intervals. A rejected step rolls particle state back and halves the step; every attempt is recorded. Solver time is explicitly kept consistent with the variable step size. The unused thermal-grid allocation has 8 cells per axis.

The floor is y = 0.1875 m. The retaining planes are x = 0.08/0.92 m and z = 0.25/0.75 m. Their visible sections extend to y = 0.45 m. Sphere glyphs show saved material-point centres and are not physical grains. Rebound peaks in `derived/summary.json` are measured centre-height peaks with 0.002 m prominence, not an exact analytic bounce count.

`cases/{MAIN}/inputs` holds the exact scene. `raw` holds binary frames, actual step sizes, diagnostics, retry records, and the source/executable snapshot. `derived` holds the movie, images, plots, and checks. Setup checks remain in their own case folders. Shared build source is in `../../../software/builds/boubou_bounce`.

From the project root:

```powershell
python tools/run_case.py {UNIT}/{MAIN} --output reruns/boubou-bounce-repeat
powershell -File tools/build.ps1 -Build boubou_bounce -CudaRoot C:/path/to/CUDA/v12.6
```

Python analysis requires NumPy, SciPy, and Matplotlib. Rendering uses VTK, NumPy, Pillow, and FFmpeg. The original build command retains staging paths; the package build tool provides portable rebuilding. The preceding melting scene and report evidence are preserved.

ALLIED MASTERCOMPUTER
''',encoding='utf-8')
for file,prefix in [('index.html',''),('experiments/index.html','../')]:
 f=ROOT/file;s=f.read_text(encoding='utf-8');card=f'<article class="card"><a href="{prefix}{REL.as_posix()}/index.html"><img loading="lazy" src="{prefix}{REL.as_posix()}/{media}frame-0.000s.png" alt="BOUBOU elastic drop"><h3>BOUBOU: elastic drop and bounce</h3></a><p>9,950 particles · {duration:g} seconds · No heat transfer · Stopped at user request.</p></article>'
 assert '<h2>Basic showcases</h2>' in s;s=s.replace('<h2>Basic showcases</h2>',card+'<h2>Basic showcases</h2>',1);f.write_text(s,encoding='utf-8')
with (ROOT/'README.md').open('a',encoding='utf-8') as f:f.write(f'\n## Elastic bounce version — 2 December 2026\n\n[BOUBOU elastic drop and bounce]({REL.as_posix()}/index.html) saves {duration:g} s of the 9,950-particle version with no heat transfer. The user requested stopping before the original 5 s target. Code, inputs, raw results, actual time steps, measurements and video are included. The earlier partial melting result remains unchanged.\n')
with (ROOT/'manifests/report-path-map.md').open('a',encoding='utf-8') as f:f.write(f'\n`boubou-intro/bounce-20261202` → [BOUBOU elastic bounce](../{REL.as_posix()}/index.html). Presentation-only addition; no report text or figures were changed.\n')
assert report_hashes=={k:sha(ROOT/k) for k in report_hashes}
v=json.loads((ROOT/'manifests/validation.json').read_text());v['boubou_bounce_20261202']={'scope':'Saved-state and delivery checks, not physical calibration','result':summary,'report_hashes_unchanged':report_hashes};(ROOT/'manifests/validation.json').write_text(json.dumps(v,indent=2))
m=json.loads((ROOT/'manifests/files.json').read_text());m['last_updated']='2026-12-02';m['policy']+=' User-authorized elastic BOUBOU bounce version added on 2 December 2026.'
lookup={r['destination']:r for r in m['files']}
touched=[ROOT/x for x in ['catalog.json','index.html','experiments/index.html','README.md','manifests/report-path-map.md','manifests/validation.json']]+[f for parent in [DEST,BUILD] for f in parent.rglob('*') if f.is_file()]
for f in touched:
 key=f.relative_to(ROOT).as_posix();row=lookup.get(key)
 if row:row.update(bytes=f.stat().st_size,sha256=sha(f))
 else:m['files'].append({'source':str(STAGE),'destination':key,'bytes':f.stat().st_size,'sha256':sha(f),'role':'User-requested BOUBOU elastic bounce: source, scene, raw evidence, or derived media'})
(ROOT/'manifests/files.json').write_text(json.dumps(m,indent=2));print(json.dumps({'destination':str(DEST),'saved_time_s':summary['simulated_time_s'],'wall_seconds':summary['wall_seconds'],'report_unchanged':True}))
