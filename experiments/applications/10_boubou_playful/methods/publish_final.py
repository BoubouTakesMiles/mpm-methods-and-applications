"""Publish the two approved animations; retain unsuccessful MPM attempts separately."""
from pathlib import Path
import hashlib,json,shutil,subprocess,re
R=Path(__file__).resolve().parent;ROOT=Path('C:/Users/Lenovo/Desktop/capstone_final')
UNIT='10_boubou_playful';REL=Path('experiments/applications')/UNIT;DEST=ROOT/REL
SPECS=[('rolling-rigid-1p25s','rolling','Rolling O’s',1.25,'animate_rolling.py'),('bowling-rigid-2s','bowling','Letter bowling',2.,'animate_bowling.py')]
ffmpeg='C:/Users/Lenovo/AppData/Local/Programs/youtube-dl-gui/resources/app.asar.unpacked/binaries/ffmpeg.exe'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
assert not DEST.exists()
checks=[]
for name,kind,title,duration,code in SPECS:
    path=R/'animations'/name;summary=json.loads((path/'derived/summary.json').read_text())
    render=json.loads((path/'derived/render-summary.json').read_text())
    assert summary['completed_requested_duration'] and summary['animation_time_s']==duration
    assert summary['maximum_rotation_orthogonality_error']<1e-12 and summary['minimum_sample_floor_gap_m']>=-1e-12
    movie=path/'derived'/render['video']
    decoded=subprocess.run([ffmpeg,'-v','error','-i',str(movie),'-progress','pipe:1','-f','null','-'],capture_output=True,text=True,creationflags=0x08000000)
    assert decoded.returncode==0 and not decoded.stderr,decoded.stderr
    count=int(re.findall(r'^frame=(\d+)$',decoded.stdout,re.M)[-1]);assert count==summary['saved_frames']==render['saved_frames']
    for filename,digest in render['source_hashes'].items():assert sha(path/'raw'/filename)==digest
    check={'name':name,'result_type':summary['result_type'],'frames_decoded':count,'video_decoded_without_errors':True,'render_source_hashes_verified':True,'video_sha256':sha(movie),'animation_duration_s':duration}
    (path/'derived/verification.json').write_text(json.dumps(check,indent=2));checks.append(check)
report_hashes={name:sha(ROOT/name) for name in ['report/main.tex','report/capstone-report.pdf']}
DEST.mkdir(parents=True);methods=DEST/'methods';methods.mkdir()
for name in ['setup.py','prepare_firm.py','clear_lane.py','prepare_coupled.py','run.py','animate_rolling.py','animate_bowling.py','analyse.py','render.py','publish_final.py']:
    shutil.copy2(R/name,methods/name)
shutil.copytree(R/'animations',DEST/'animations')
catalog=json.loads((ROOT/'catalog.json').read_text(encoding='utf-8'));builds=[]
for folder,bid in [('software','boubou_playful'),('software-coupled','boubou_playful_coupled')]:
    build=ROOT/'software/builds'/bid;assert not build.exists();build.mkdir()
    shutil.copytree(R/folder/'source',build/'source')
    for name in ['solver.exe','build.cmd','build.log','cuda-version.txt','gpu-version.txt']:shutil.copy2(R/folder/name,build/name)
    catalog['builds'][bid]={'id':bid,'executable':(build/'solver.exe').relative_to(ROOT).as_posix(),'entry':(build/'source/scene.cu').relative_to(ROOT).as_posix(),'source_files':sum(p.is_file() for p in (build/'source').rglob('*')),'original_executable_sha256':sha(build/'solver.exe'),'flags':['-std=c++17','-arch=sm_89','--fmad=false','-O2'],'original_path':str(R/folder/'solver.exe')}
    builds.append(build)
reasons={
 'rolling-2s':'Soft letters flattened; stopped by AM during setup.',
 'rolling-firm-1p25s':'Firmer O letters rocked and reversed direction; stopped by AM.',
 'rolling-clear-lane-1p25s':'Wider O lane still produced reversal; stopped by AM.',
 'bowling-firm-2s':'Original-contact bowling failed near 0.446 s; saved frames end at 0.425 s.',
 'bowling-coupled-2s':'Coupled contact repeatedly failed at time zero; AM terminated the exact process after three rejected steps. Initial frame only.'}
entries=[]
for C in sorted((R/'cases').iterdir()):
    if not (C/'record.json').exists():continue
    rec=json.loads((C/'record.json').read_text());assert rec['status']!='running'
    dest=DEST/'cases'/C.name;shutil.copytree(C,dest)
    chosen=[p for p in builds if rec['executable_sha256']==catalog['builds'][p.name]['original_executable_sha256']];assert len(chosen)==1;build=chosen[0]
    assert sha(dest/'inputs/boubou.particles.txt')==rec['input_sha256']
    for source,digest in rec['source_hashes'].items():assert sha(dest/'raw'/source)==digest
    entry={'id':UNIT+'/'+C.name,'name':C.name,'unit':UNIT,'path':dest.relative_to(ROOT).as_posix(),'role':'setup_check','report_locator':'Presentation development; outside the unchanged report','inclusion_reason':reasons[C.name]+' Not a successful rolling or bowling simulation.','build':build.name,'command':['{root}/'+(build/'solver.exe').relative_to(ROOT).as_posix(),'{root}/'+(dest/'inputs/boubou.particles.txt').relative_to(ROOT).as_posix(),'{output}/simulation']+rec['command'][3:],'environment':{},'output_prefix':'simulation','inputs':[p.relative_to(ROOT).as_posix() for p in (dest/'inputs').iterdir() if p.is_file()],'raw':[p.relative_to(ROOT).as_posix() for p in (dest/'raw').rglob('*') if p.is_file()],'fields':38,'recorded_exit_code':rec['exit_code'],'original_record':(dest/'record.json').relative_to(ROOT).as_posix()}
    (dest/'replay.json').write_text(json.dumps(entry,indent=2));entries.append(entry)
catalog['cases'].extend(entries)
animations=[]
for name,kind,title,duration,code in SPECS:
    p=DEST/'animations'/name
    animations.append({'id':UNIT+'/'+name,'unit':UNIT,'title':title,'path':p.relative_to(ROOT).as_posix(),'result_type':'User-approved prescribed rigid animation, not MPM simulation','duration_s':duration,'fields':38,'source':(methods/code).relative_to(ROOT).as_posix(),'video':(p/'derived'/f'BOUBOU-{kind}-white-surface.mp4').relative_to(ROOT).as_posix()})
catalog.setdefault('animations',[]).extend(animations)
catalog['units'].append({'id':UNIT,'title':'BOUBOU: rolling O’s and bowling','path':REL.as_posix(),'report_locator':'Presentation animations; outside the unchanged report','reason':'User-requested scenes; user approved prescribed rolling and knockdown after unsuccessful MPM setup attempts','figures':[],'notes':'Both delivered clips are prescribed rigid animations. Failed MPM checks are stored separately and are not shown as successful simulations.','cases':[e['id'] for e in entries],'animations':[e['id'] for e in animations],'sources':[str(R)]})
(ROOT/'catalog.json').write_text(json.dumps(catalog,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
sections=[]
for name,kind,title,duration,code in SPECS:
    media=f'animations/{name}/derived/'
    detail='The O’s begin behind the other letters, travel right, and rotate clockwise. The remaining letters stay fixed.' if kind=='rolling' else 'Six letters begin in a 1–2–3 triangle. The ball follows its set path; the letters topple in a prescribed sequence and scatter.'
    sections.append(f'<h2>{title} — {duration:g} s</h2><p>{detail} This is a user-approved prescribed animation, not a successful MPM simulation.</p><video controls loop playsinline preload="metadata" poster="{media}poster.png"><source src="{media}BOUBOU-{kind}-white-surface.mp4" type="video/mp4"></video><p><a href="{media}summary.json">Animation checks</a> · <a href="{media}verification.json">Video verification</a> · <a href="animations/{name}/inputs/scene.json">Scene parameters</a> · <a href="methods/{code}">Animation code</a> · <a href="{media}render-summary.json">Render parameters</a></p><img src="{media}sequence.png" alt="{title} animation sequence">')
rows=''.join(f'<tr><td><a href="cases/{e["name"]}/record.json">{e["name"]}</a></td><td>{reasons[e["name"]]}</td><td><a href="cases/{e["name"]}/derived/summary.json">Saved-state checks</a></td></tr>' for e in entries)
page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BOUBOU: rolling O’s and bowling</title><style>body{font:16px/1.55 system-ui;max-width:1200px;margin:auto;padding:30px;background:#f6f7f9;color:#1b2531}a{color:#125a90}video,img{width:100%;border-radius:10px;background:white}td,th{padding:10px;text-align:left}</style><nav><a href="../../../index.html">Project home</a> · <a href="../../../experiments/index.html">Experiments</a> · <a href="README.md">Instructions</a></nav><h1>BOUBOU: rolling O’s and bowling</h1><p>Presentation animations requested 7 December 2026. White backgrounds, smooth reconstructed surfaces, no visible walls. Both final clips use user-approved prescribed motion. The original report is unchanged.</p>'''+''.join(sections)+f'<h2>Method</h2><p>Each letter is moved by a rigid transform of the original 9,950-point BOUBOU geometry. The surface renderer reconstructs continuous material geometry. These generated states do not record simulated forces or contact response. <a href="methods/render.py">Renderer source</a>.</p><h2>Retained MPM setup attempts</h2><p>These attempts did not produce the requested successful rolling or knockdown. Their raw states, inputs, source, executable and diagnostics are retained separately.</p><table><tr><th>Case</th><th>Outcome</th><th>Checks</th></tr>{rows}</table><p><a href="cases/bowling-firm-2s/derived/BOUBOU-bowling-white-surface.mp4">Original-contact partial bowling video, through 0.425 s</a> · <a href="cases/bowling-coupled-2s/termination.json">Coupled-contact termination record</a></p></html>'
(DEST/'index.html').write_text(page,encoding='utf-8')
readme='''# BOUBOU: rolling O’s and bowling

Open [index.html](index.html). The two final clips are **prescribed animations, not successful MPM simulations**. The user approved this change separately for rolling and bowling after the simulation setup attempts did not produce the requested motion.

Both clips use white backgrounds, continuous reconstructed surfaces and hidden walls. The geometry uses the original 9,950 material sample points. Each letter undergoes a rigid transform; no elastic material or contact equation is evaluated for the delivered animations. They are suitable as presentation visuals, not as evidence of simulated rolling or bowling.

## Rolling

`animations/rolling-rigid-1p25s`: 1.25 s, 51 saved states, 40 fps. The O’s start 0.12 m behind the other letters. They travel right at 0.14 m/s and rotate clockwise at 2.35454545 rad/s. Their centre height follows the rotating sampled outline above the floor. Other letters remain fixed. The nominal radius links translation and spin; this is not a no-slip dynamics prediction.

## Bowling

`animations/bowling-rigid-2s`: 2 s, 81 saved states, 40 fps. Six letters form triangular rows of 1, 2 and 3. The sphere has radius 0.06 m and starts at (0.5, 0.2475, 0.83) m. It moves at (0, 0, -0.44) m/s from 0.1 to 1.6 s. Letter fall times, directions, scatter and settling poses are explicit in `inputs/scene.json`. All six letters end lying down. The letter response is prescribed, not computed from impacts.

## Data and reproduction

`raw/animation.bin` stores generated states in the 38-field render format. It is not solver output. `animation.frames.csv` records times; `animation.transforms.csv` records prescribed transforms. Bowling also records the ball in `animation.objects.csv`. Each animation has its own input, record, summary, rendering parameters and video verification. Velocities in these files describe generated trajectories, not a momentum solve.

From this experiment directory, use new output folders:

```powershell
python methods/animate_rolling.py rolling-repeat --input-case cases/rolling-clear-lane-1p25s
python methods/animate_bowling.py bowling-repeat --input-case cases/bowling-firm-2s
pvpython --no-mpi methods/render.py rolling-repeat rolling-repeat/derived --kind rolling --ffmpeg C:/path/to/ffmpeg.exe
pvpython --no-mpi methods/render.py bowling-repeat bowling-repeat/derived --kind bowling --ffmpeg C:/path/to/ffmpeg.exe
```

Animation generation requires NumPy. Rendering requires VTK, NumPy, SciPy, Pillow and FFmpeg. The render uses a volume-weighted Gaussian density reconstruction at half a particle spacing, a fixed 0.32 isovalue and windowed-sinc smoothing. Exact settings and library versions are recorded beside each movie. There is no temporal interpolation. The last pose is displayed for one frame interval. No random sampling is used.

## Retained simulation attempts

- `rolling-2s`: soft elastic O’s flattened. AM stopped the check.
- `rolling-firm-1p25s`: firmer material held its shape but rocked and reversed. AM stopped the check.
- `rolling-clear-lane-1p25s`: a wider rear lane still reversed. AM stopped the check.
- `bowling-firm-2s`: the original contact sweep failed near 0.446 s, despite reduced steps. Last saved frame: 0.425 s.
- `bowling-coupled-2s`: the user-approved coupled solid-contact mode rejected steps of 0.0025, 0.00125 and 0.000625 s at time zero. AM stopped the exact solver process after repeated failures and slow retries. Initial frame only. `termination.json` explains why the raw status file predates termination.

The MPM attempts retain 9,950 particles, a 64-cell grid, no heat transfer, no plasticity, 99.5% FLIP/0.5% PIC, and a maximum 0.0025 s step with stability limits and retries. The first rolling trial uses shear modulus 5,000 Pa and bulk modulus 25,000 Pa. Later trials use the user-approved firmer values 50,000 Pa and 250,000 Pa. Density is 1,000 kg/m³. Floor y is 0.1875 m; retaining planes are x = 0.05/0.95 and z = 0.07/0.94 m. All letters share one mechanical field. These attempts are setup evidence, not final successful simulation results.

The original and coupled builds are `software/builds/boubou_playful` and `software/builds/boubou_playful_coupled` at project root. Each trial also retains its exact source and executable. Portable replay records are available through `tools/run_case.py`, but replaying them is expected to reproduce setup limitations. Do not treat them as the source of the delivered motion. Development setup scripts preserve their original paths; use the commands above for the final animations.

ALLIED MASTERCOMPUTER
'''
(DEST/'README.md').write_text(readme,encoding='utf-8')
poster=f'{REL.as_posix()}/animations/bowling-rigid-2s/derived/poster.png'
for name,prefix in [('index.html',''),('experiments/index.html','../')]:
    p=ROOT/name;text=p.read_text(encoding='utf-8');assert '<h2>Basic showcases</h2>' in text
    card=f'<article class="card"><a href="{prefix}{REL.as_posix()}/index.html"><img loading="lazy" src="{prefix}{poster}" alt="BOUBOU letter bowling"><h3>BOUBOU: rolling O’s and bowling</h3></a><p>User-approved prescribed animations · White-background surfaces · Simulation attempts retained separately.</p></article>'
    p.write_text(text.replace('<h2>Basic showcases</h2>',card+'<h2>Basic showcases</h2>',1),encoding='utf-8')
with (ROOT/'README.md').open('a',encoding='utf-8') as f:f.write(f'\n## Rolling O’s and bowling — 7 December 2026\n\n[BOUBOU rolling and bowling]({REL.as_posix()}/index.html) provides two user-approved prescribed animations (1.25 s and 2 s). They are presentation visuals, not successful MPM simulation results. The unsuccessful simulation checks, source, inputs and diagnostics remain separate.\n')
with (ROOT/'manifests/report-path-map.md').open('a',encoding='utf-8') as f:f.write(f'\n`boubou-intro/playful-20261207` → `{REL.as_posix()}`. Presentation-only prescribed animations and separately retained MPM setup attempts. Report assets unchanged.\n')
assert report_hashes=={name:sha(ROOT/name) for name in report_hashes}
validation=json.loads((ROOT/'manifests/validation.json').read_text(encoding='utf-8'))
validation['boubou_playful_20261207']={'final_result_type':'Two user-approved prescribed rigid animations, not MPM simulation results','animation_video_checks':checks,'simulation_setup_outcomes':reasons,'report_hashes_unchanged':report_hashes,'baseline_package_issues':['Changed report/main.tex','Missing AGENTS.md']}
(ROOT/'manifests/validation.json').write_text(json.dumps(validation,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
manifest=json.loads((ROOT/'manifests/files.json').read_text(encoding='utf-8'));lookup={x['destination']:x for x in manifest['files']}
manifest['last_updated']='2026-12-07';manifest['policy']+=' User-authorized prescribed BOUBOU rolling and bowling animations added 7 December 2026; unsuccessful simulation attempts retained separately.'
touched=[ROOT/x for x in ['catalog.json','index.html','experiments/index.html','README.md','manifests/report-path-map.md','manifests/validation.json']]+[p for parent in [DEST,*builds] for p in parent.rglob('*') if p.is_file()]
for p in touched:
    key=p.relative_to(ROOT).as_posix();row=lookup.get(key)
    if row:row.update(bytes=p.stat().st_size,sha256=sha(p))
    else:manifest['files'].append({'source':str(R),'destination':key,'bytes':p.stat().st_size,'sha256':sha(p),'role':'User-approved BOUBOU prescribed animations and separately identified unsuccessful simulation setup evidence'})
(ROOT/'manifests/files.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
(R/'publication.json').write_text(json.dumps({'destination':str(DEST),'checks':checks,'report_unchanged':True},indent=2))
print(json.dumps({'destination':str(DEST),'animation_checks':checks,'report_unchanged':True},indent=2))
