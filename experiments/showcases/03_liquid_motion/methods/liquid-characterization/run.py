from pathlib import Path
import sys,json,hashlib,subprocess,shutil,platform
R=Path(__file__).resolve().parent;LIVE=Path('C:/Users/Lenovo/Desktop/capstone3/mpm/src');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
if not (R/'snapshot').exists():shutil.copytree(LIVE,R/'snapshot')
assert all(sha(p)==sha(R/'snapshot'/p.name) for p in LIVE.iterdir() if p.is_file())
for d in ('inputs','runs','temp','derived'):(R/d).mkdir(exist_ok=True)
cases=[]
def add(name,mode=0,n=32,dt=.0005,transfer=1,pic=.05,viscosity=0):
 duration=.3 if mode<2 else .12
 cases.append(dict(id=name,mode=mode,n=n,dt=dt,steps=round(duration/dt),stride=max(1,round(.002/dt)),transfer=transfer,pic=pic,viscosity=viscosity))
add('column-baseline');add('column-halfdt',dt=.00025);add('column-refined',n=64,dt=.00025);add('column-apic',transfer=0,pic=0);add('column-viscous',viscosity=5)
add('layer-rest',mode=1);add('wall-oblique',mode=2);add('liquid-solid',mode=3);add('liquid-solid-halfdt',mode=3,dt=.00025)
protocol=dict(source=str(LIVE),cases=cases,rho=1000,bulk=555555.5555555556,solid_mu=416666.6666666667,spacing='h/2; eight particles per reference grid cell',liquid_state='phase=1, enthalpy=30000, Fe=Fp=I; zero affine velocity',solid_state='phase=0, enthalpy=-1000, Fe=Fp=I',heat=False,randomness='None',column='0.125 x 0.25 x 0.125 m column, bottom y=.25, centred x=z=.5; 0.5m square basin bounded by free-slip planes x,z=.25,.75 and floor y=.25; gravity -9.81 y; zero initial velocity',layer='Same basin completely covered by a .0625m-deep layer initially at rest with Fe=I; initial pressure not hydrostatic, so transient adjustment expected; not an exact discrete-equilibrium initial state',wall='0.125m cube, lower corner (.4375,.28125,.4375), initial velocity (.5,-1,0) m/s, floor .25, zero gravity; free-slip tangential momentum reference xCOM=xCOM0+.5t',mixed='Two 0.125m cubes with reference-surface gap .03125m: solid lower x=.359375, liquid lower x=.515625; y,z lower=.4375. Liquid velocity -1 x, solid zero. No gravity or walls. Momentum exchange and no-external-force COM reference; not a calibrated impact-restitution reference.',baseline='Default 5% PIC/FLIP liquid transfer, APIC comparison explicit; default compressible bulk and expansion projection retained, phaseDensity/incompressibleWater/brittle false. No solver source modifications.',measurements=['Represented volume sum(Vref detFe detFp) separately from mass and occupied particle extents','Column height/width and late RMS speed/kinetic energy, volume projection activity and spray fraction','Reference-footprint boundary gaps, tangential centre-of-mass trajectory on wall, mixed-body momentum exchange and total momentum/COM conservation','Native connection/mixed residuals, completion and failures; saved particle-state images for every case'],limitations='Resolution comparison refines particles and grid jointly; compare against coarse halfdt at same timestep. No calibrated water viscosity/material identity, surface tension, exact column-collapse benchmark, or physical impact restitution is assumed.',failure_policy='Keep every outcome and last completed saved state; do not change solver, loosen tolerances or silently replace failed configurations.',frame_layout='little-endian FP64 x3 v3 Fe9 Fp9 C9 mass Vref phase enthalpy spray = 38 per particle; frames.csv times; stages are full Solver.step mechanics only')
pp=R/'protocol.json';encoded=json.dumps(protocol,indent=2)
if pp.exists():assert pp.read_text()==encoded
else:pp.write_text(encoded)
for c in cases:(R/'inputs'/f'{c["id"]}.txt').write_text(' '.join(str(c[k]) for k in ('mode','n','dt','steps','stride','transfer','pic','viscosity')))
nvcc=R.parent/'cuda-toolkit-12.6/bin/nvcc.exe'
(R/'build.cmd').write_text('\n'.join(['@echo off','call "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat"','if errorlevel 1 exit /b 1',f'set "TEMP={R / "temp"}"',f'set "TMP={R / "temp"}"',f'"{nvcc}" -std=c++17 -arch=sm_89 --fmad=false -O2 "{R / "check.cu"}" -o "{R / "check.exe"}"','exit /b %errorlevel%']))
if '--setup' in sys.argv:print('Prepared',len(cases),'cases');raise SystemExit
pv=R/'provenance.json'
if pv.exists():prov=json.loads(pv.read_text());assert prov['executable_sha256']==sha(R/'check.exe')
else:prov=dict(source_hashes={p.name:sha(p) for p in LIVE.iterdir() if p.is_file()},harness_sha256=sha(R/'check.cu'),driver_sha256=sha(Path(__file__)),executable_sha256=sha(R/'check.exe'),protocol_sha256=sha(pp),python=sys.version,platform=platform.platform(),nvcc=subprocess.check_output([str(nvcc),'--version'],text=True),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True),cases=[])
for name in (sys.argv[1:] or [c['id'] for c in cases]):
 assert name in [c['id'] for c in cases]
 if any((R/'runs').glob(name+'.*')):raise SystemExit('Refusing overwrite: '+name)
 args=[str(R/'check.exe'),str(R/'inputs'/f'{name}.txt'),str(R/'runs'/name)]
 with (R/'runs'/f'{name}.log').open('w') as f:r=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT)
 prov['cases'].append(dict(id=name,command=args,exit_code=r.returncode,raw_hashes={str(p.relative_to(R)):sha(p) for p in (R/'runs').glob(name+'.*')}));prov['live_source_unchanged']=all(sha(LIVE/n)==v for n,v in prov['source_hashes'].items());pv.write_text(json.dumps(prov,indent=2));print(name,'exit',r.returncode,flush=True)
