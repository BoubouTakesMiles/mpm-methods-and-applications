"""Add the requested BOUBOU presentation scene to capstone_final; preserve report evidence."""
from pathlib import Path
import argparse,hashlib,json,shutil

STAGE=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,required=True);p.add_argument('--main',default='tray-gradient-5s');p.add_argument('--allow-partial',action='store_true');args=p.parse_args()
ROOT=args.destination.resolve();UNIT='08_boubou_intro';REL=Path('experiments/applications')/UNIT;DEST=ROOT/REL
assert ROOT.name=='capstone_final' and (ROOT/'catalog.json').exists()
assert not DEST.exists(),'Refuse to overwrite an existing BOUBOU delivery'
summary=json.loads((STAGE/'cases'/args.main/'derived/summary.json').read_text())
assert summary['completed_requested_duration'] or args.allow_partial,'Partial publication requires explicit selection'
partial=not summary['completed_requested_duration']
movie='BOUBOU-melting-partial.mp4' if partial else 'BOUBOU-melting-5s.mp4'
digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
report_before={f:digest(ROOT/f) for f in ['report/main.tex','report/capstone-report.pdf']}
DEST.mkdir(parents=True)
for name in ['cases','inputs','methods']:shutil.copytree(STAGE/name,DEST/name,ignore=shutil.ignore_patterns('__pycache__'))
BUILD=ROOT/'software/builds/boubou_intro';BUILD.mkdir()
shutil.copytree(STAGE/'software/source',BUILD/'source')
for name in ['solver.exe','build.cmd','build.log','cuda-version.txt','gpu-version.txt']:shutil.copy2(STAGE/'software'/name,BUILD/name)
catalog=json.loads((ROOT/'catalog.json').read_text());new_cases=[];new_builds={}
for case in sorted((DEST/'cases').iterdir()):
    if not case.is_dir():continue
    record=json.loads((case/'record.json').read_text());name=case.name;is_main=name==args.main
    build_id='boubou_intro' if is_main else ('boubou_intro_initial' if name=='gradient-5s' else 'boubou_intro_open')
    exe=(BUILD/'solver.exe') if is_main else case/'raw/solver.exe'
    source=(BUILD/'source/scene.cu') if is_main else case/'raw/source/scene.cu'
    new_builds[build_id]={'id':build_id,'executable':exe.relative_to(ROOT).as_posix(),'entry':source.relative_to(ROOT).as_posix(),
        'source_files':sum(1 for f in source.parent.rglob('*') if f.is_file()),'original_executable_sha256':digest(exe),
        'flags':['-std=c++17','-arch=sm_89','--fmad=false','-O2'],'original_path':record['command'][0]}
    # Capture the original numerical arguments, even for unsuccessful setup checks.
    command=['{root}/'+exe.relative_to(ROOT).as_posix(),'{root}/'+(case/'inputs/boubou.particles.txt').relative_to(ROOT).as_posix(),'{output}/simulation']+record['command'][3:]
    entry={'id':UNIT+'/'+name,'name':name,'unit':UNIT,'path':case.relative_to(ROOT).as_posix(),
        'role':('presentation_partial' if partial else 'presentation') if is_main else 'setup_check','report_locator':'Presentation introduction; not included in the unchanged report',
        'inclusion_reason':'User-requested BOUBOU scene; partial result retained at user request after validation failure' if is_main else 'Retained setup/timing trial, including its failure or interruption',
        'build':build_id,'command':command,'environment':{},'output_prefix':'simulation',
        'inputs':[f.relative_to(ROOT).as_posix() for f in (case/'inputs').iterdir() if f.is_file()],
        'raw':[f.relative_to(ROOT).as_posix() for f in (case/'raw').rglob('*') if f.is_file()],
        'fields':38,'recorded_exit_code':record.get('exit_code'),'original_record':(case/'record.json').relative_to(ROOT).as_posix()}
    (case/'replay.json').write_text(json.dumps(entry,indent=2));new_cases.append(entry)
catalog['builds'].update(new_builds);catalog['cases'].extend(new_cases)
catalog['units'].append({'id':UNIT,'title':'BOUBOU: heated-floor presentation intro','path':REL.as_posix(),
    'report_locator':'Presentation introduction; not included in the unchanged report','reason':'Requested 2 December 2026; 9,950 particles, hot-right floor and retaining walls; user requested saving the partial result',
    'figures':[],'notes':'Partial: target 5 s; run reached 1.3175 s and saved frames through 1.3 s. Archived report evidence is unchanged.',
    'cases':[c['id'] for c in new_cases],'sources':['boubou-intro/simulation-20261202']})
(ROOT/'catalog.json').write_text(json.dumps(catalog,indent=2))
main='cases/'+args.main+'/derived/'
row_html=''.join(f'<tr><td><a href="cases/{c["name"]}/record.json">{c["name"]}</a></td><td>{c["role"]}</td><td>{c["recorded_exit_code"]}</td><td><a href="cases/{c["name"]}/replay.json">Replay record</a></td></tr>' for c in new_cases)
limitations=''.join('<li>'+x+'</li>' for x in summary['limitations'])
html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BOUBOU — heated-floor introduction</title><style>body{{font:16px/1.55 system-ui;background:#111c29;color:#e3e9f0;max-width:1200px;margin:auto;padding:30px}}a{{color:#8fceef}}video,img{{width:100%;border-radius:8px}}td,th{{padding:10px;text-align:left}}table{{border-collapse:collapse}}tr{{border-bottom:1px solid #405062}}code{{overflow-wrap:anywhere}}</style>
<nav><a href="../../../index.html">Project home</a> · <a href="../../../experiments/index.html">Experiments</a> · <a href="README.md">Scene instructions</a></nav>
<h1>BOUBOU: melting from right to left</h1><p>Presentation scene added 2 December 2026. The report and its original application evidence remain unchanged.</p>
<p><strong>PARTIAL RESULT · 9,950 particles · saved frames through {summary['simulated_time_s']:.1f} s · {summary['wall_seconds']/60:.1f} minutes wall time.</strong></p>
<p>The 5 s target was not completed. The solver stopped at 1.3175 s with state/stencil validation error 2. The user requested stopping and saving this partial result. No continuation was run.</p>
<video controls loop playsinline preload="metadata" poster="{main}frame-0.000s.png"><source src="{main}{movie}" type="video/mp4"></video>
<p>The floor is 305 K at the left and 350 K at the right. The material starts at 290 K and melts at 300 K. Stationary retaining walls contain spreading material. This uses the simplified demonstration material; the copper appearance is graphical.</p>
<h2>Saved-frame sequence</h2><img src="{main}sequence.png" alt="Saved particle views over five seconds">
<h2>Measured response</h2><img src="{main}response.png" alt="Melt fraction and vertical response for each letter">
<p><a href="{main}summary.json">Verified result summary</a> · <a href="{main}letter-response.csv">Per-letter measurements</a> · <a href="cases/{args.main}/inputs/scene.json">Scene parameters</a> · <a href="../../../software/builds/boubou_intro/source/scene.cu">CUDA driver</a> · <a href="methods/render.py">Renderer</a></p>
<h2>Interpretation and limits</h2><ul>{limitations}</ul>
<h2>Run records</h2><table><tr><th>Case</th><th>Role</th><th>Exit code</th><th>Replay</th></tr>{row_html}</table>
<p>Initial heating was too fast. A 0.005 s time step was rejected immediately. The open-floor 0.0025 s trial lost particles beyond the domain. The retaining-wall trial subsequently stopped at 1.3175 s. Every trial is retained separately.</p></html>'''
(DEST/'index.html').write_text(html,encoding='utf-8')
(DEST/'README.md').write_text(f'''# BOUBOU heated-floor presentation intro

This addition was requested on 2 December 2026. It is separate from the unchanged report evidence.

The retained partial case is `{args.main}`: 9,950 particles, 53 complete saved frames through 1.3 s, and 16.4 minutes of runtime. The 5 s target was not completed. The solver reached 1.3175 s and stopped with state/stencil validation error 2. The user then requested stopping and saving the partial result. Open `index.html` for the movie, saved-frame sequence, measurements, and all run records.

## Scene and method

The six letter volumes use the approved 9,950-point sample, uniformly scaled by 0.125. Density is 1,000 kg/m³. The floor is at y = 0.1875 m. Its prescribed temperature increases linearly from 305 K at x = 0.14 m to 350 K at x = 0.86 m and is clamped outside that interval. The exposed material surfaces and retaining walls have no prescribed heat input.

The existing mould demonstration supplies the phase-change material: melting temperature 300 K, heat capacity 100 J/(kg K), latent heat 2,000 J/kg, conductivity 30 W/(m K), shear modulus 10,000 Pa, bulk modulus 50,000 Pa, and liquid viscosity 5 Pa s. The initial temperature is 290 K. Gravity is 9.81 m/s² downward. The mechanical and thermal grids each use 64 cells per axis. Thermal beta = 1 transfers enthalpy increments. The mechanical field choice matches the mould driver. These are demonstration parameters, not a calibrated copper model.

The floor-gradient extension is confined to this build. The baseline build remains unchanged. The retaining planes are x = 0.08/0.92 m and z = 0.25/0.75 m. Their visible lower sections cover the word height. The time step is 0.0025 s; 2,000 steps were requested, but only 527 completed. Frames were saved every 10 steps, through step 520. The movie shows these saved frames at 40 fps and is approximately 1.3 seconds long; it is not stretched to imply a completed 5 s simulation.

## Files and replay

- `cases/{args.main}/inputs`: exact particle input, labels, and scene parameters.
- `cases/{args.main}/raw`: immutable binary frames, diagnostics, console log, and source/executable snapshots.
- `cases/{args.main}/derived`: video, images, measured responses, and checks.
- `methods`: preparation, launch, analysis, rendering, and delivery scripts.
- `../../../software/builds/boubou_intro`: CUDA source snapshot, executable, and original build log.

From the project root, replay into a new directory:

```powershell
python tools/run_case.py {UNIT}/{args.main} --output reruns/boubou-repeat
```

Use `tools/build.ps1 -Build boubou_intro -CudaRoot C:/path/to/CUDA/v12.6` to rebuild. The original build command is retained as a record; it contains its staging paths. Analysis and rendering use NumPy, Matplotlib, Pillow, and VTK; the renderer accepts `--ffmpeg` for MP4 encoding. Each sphere marks a saved material point. The display does not invent motion between states.

All runs remain in separate case folders. None completed the 5 s target. The saved partial states are finite and preserve all particle masses. Particle temperatures reach about 398 K despite the maximum prescribed floor temperature of 350 K; this numerical overshoot is retained and disclosed. Read the retained case's `derived/summary.json` for executed checks and limitations. Replay retains the requested 5 s arguments and may reproduce the original failure; it is not a repaired or adaptive solver.

ALLIED MASTERCOMPUTER
''',encoding='utf-8')
for rel,prefix in [('index.html',''),('experiments/index.html','../')]:
    file=ROOT/rel;text=file.read_text(encoding='utf-8')
    text=text.replace('This package contains only the applications, showcases and supporting checks used or named in the current report.','The original report evidence is retained below. A separately labelled presentation scene was added on 2 December 2026.')
    card=f'<h2>Presentation introduction</h2><article class="card"><a href="{prefix}{REL.as_posix()}/index.html"><img loading="lazy" src="{prefix}{REL.as_posix()}/{main}frame-0.000s.png" alt="BOUBOU material letters"><h3>BOUBOU: heated-floor melting — partial</h3></a><p>9,950 particles · Saved frames through 1.3 s of a 5 s target · New presentation scene, outside the unchanged report.</p></article>'
    assert '<h2>Basic showcases</h2>' in text;text=text.replace('<h2>Basic showcases</h2>',card+'<h2>Basic showcases</h2>',1)
    file.write_text(text,encoding='utf-8')
with (ROOT/'README.md').open('a',encoding='utf-8') as f:f.write(f'\n## Presentation addition — 2 December 2026\n\nThe user-requested [BOUBOU heated-floor introduction]({REL.as_posix()}/index.html) retains a partial 9,950-particle result: saved frames through 1.3 s of a 5 s target. The run stopped at 1.3175 s; the user requested saving the partial result without continuation. Code, inputs, raw results, setup checks, measurements and media are retained. This is a presentation addition to the original report-only delivery. The report and original application evidence remain unchanged.\n')
with (ROOT/'manifests/report-path-map.md').open('a',encoding='utf-8') as f:f.write(f'\n## Presentation addition — outside the report\n\n`boubou-intro/simulation-20261202` → [{REL.as_posix()}](../{REL.as_posix()}/index.html). Added 2 December 2026 at the user’s request; no report path or report text was changed.\n')
assert report_before=={f:digest(ROOT/f) for f in report_before}
validation=json.loads((ROOT/'manifests/validation.json').read_text())
validation['boubou_addition_20261202']={'scope':'Saved-output checks for the requested presentation scene; not physical validation','result':summary,'report_hashes_unchanged':report_before}
(ROOT/'manifests/validation.json').write_text(json.dumps(validation,indent=2))
manifest=json.loads((ROOT/'manifests/files.json').read_text());manifest['last_updated']='2026-12-02'
manifest['policy']+=' User-authorized exception on 2 December 2026: BOUBOU presentation scene with new simulation results, separately identified.'
existing={row['destination']:row for row in manifest['files']}
touched=[ROOT/x for x in ['catalog.json','README.md','index.html','experiments/index.html','manifests/report-path-map.md','manifests/validation.json']]
touched += [f for parent in [DEST,BUILD] for f in parent.rglob('*') if f.is_file()]
for f in touched:
    key=f.relative_to(ROOT).as_posix();row=existing.get(key)
    if row:
        row.setdefault('previous_sha256',row['sha256']);row.update(bytes=f.stat().st_size,sha256=digest(f),role='Package navigation/verification updated for authorized BOUBOU addition')
    else:
        row={'source':str(STAGE),'destination':key,'bytes':f.stat().st_size,'sha256':digest(f),'role':'User-requested BOUBOU presentation scene, source or retained simulation evidence'}
        manifest['files'].append(row)
(ROOT/'manifests/files.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({'destination':str(DEST),'main_case':args.main,'report_unchanged':True,'added_cases':len(new_cases),'main_result':summary},indent=2))
