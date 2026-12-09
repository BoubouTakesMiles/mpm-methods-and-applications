"""Freeze the current main solver and run the explicitly isolated first two test families."""
from pathlib import Path
import hashlib,json,shutil,subprocess,sys,platform
ROOT=Path(__file__).resolve().parent
LIVE=Path('C:/Users/Lenovo/Desktop/capstone3/mpm/src')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
resume='--use-built-empty' in sys.argv
if (ROOT/'runs').exists() and (not resume or any((ROOT/'runs').iterdir())):raise SystemExit('Refusing to overwrite raw runs')
if resume:
    assert (ROOT/'check.exe').exists()
    assert all(digest(p)==digest(ROOT/'snapshot'/p.name) for p in LIVE.iterdir() if p.is_file())
else:shutil.copytree(LIVE,ROOT/'snapshot')
(ROOT/'runs').mkdir(exist_ok=True);(ROOT/'temp').mkdir(exist_ok=True)
cases=[]
for nx in (4,8,12):
    for shift in (0,.25,.5):
        cases.append(dict(id=f'representation-n{nx}-s{shift:g}',family='representation',nx=nx,shift=shift,field='stationary',transfer=1,fraction=1,cycles=1))
for field in ('translation','rotation','shear'):
    for mode,transfer,fraction in [('PIC',1,1),('FLIP',1,0),('blend05',1,.05),('APIC',0,0)]:
        cases.append(dict(id=f'transfer-{field}-{mode}',family='transfer',nx=8,shift=.25,field=field,mode=mode,transfer=transfer,fraction=fraction,cycles=100))
protocol=dict(source=str(LIVE),scope='Main baseline, solid particles only; actual prepare/raster/normalize/gather kernels. No full mechanics timestep.',grid_n=32,width_m=.125,origin_m=[.4375]*3,rho=1000,dt=0,forces=False,heat=False,initial_F='identity',initial_Fp='identity',randomness='None; deterministic lattices',transfer_fields={'translation':[.2,-.1,.05],'rotation':'omega=(0,0,2) s^-1 about block center','shear':'vx=2*(y-center_y), vy=vz=0'},APIC_initial_C='Exact prescribed affine gradient; other methods start C=0',samples_saved=[0,1,10,100],planned_measurements=['particle and cell/face mass','partition of unity and first moment','cell mass/grid-cell-volume density, COM, occupied support','particle velocity RMS error, translational kinetic energy, linear momentum','orbital and APIC generalized angular momentum','independent B-spline mass deposition reference'],interpretation_limits=['Interior block only, no wall or clipped stencil','dt=0: projection cycles, not simulated time or advection','FLIP identity with zero grid increment is a control, not evidence of noisy-flow quality','No complete solid or liquid dynamics validation','Density is a deposited representation, not a pressure-derived state'],cases=cases)
(ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
nvcc=ROOT.parent/'cuda-toolkit-12.6/bin/nvcc.exe'
cmd='\n'.join(['@echo off','call "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat"','if errorlevel 1 exit /b 1',f'set "TEMP={ROOT / "temp"}"',f'set "TMP={ROOT / "temp"}"',f'"{nvcc}" -std=c++17 -arch=sm_89 --fmad=false -O2 "{ROOT / "check.cu"}" -o "{ROOT / "check.exe"}"','exit /b %errorlevel%'])
(ROOT/'build.cmd').write_text(cmd)
if not resume:
    with (ROOT/'build.log').open('w') as out:subprocess.run(['cmd.exe','/d','/c',str(ROOT/'build.cmd')],stdout=out,stderr=subprocess.STDOUT,check=True)
provenance=dict(python=sys.version,platform=platform.platform(),source_hashes={p.name:digest(p) for p in LIVE.iterdir() if p.is_file()},harness_sha256=digest(ROOT/'check.cu'),driver_sha256=digest(Path(__file__)),executable_sha256=digest(ROOT/'check.exe'),nvcc=subprocess.check_output([str(nvcc),'--version'],text=True),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True),commands=[])
for c in cases:
    args=[str(ROOT/'check.exe'),str(ROOT/'runs'/c['id']),str(c['nx']),str(c['shift']),c['field'],str(c['transfer']),str(c['fraction']),str(c['cycles'])]
    with (ROOT/'runs'/f'{c["id"]}.log').open('w') as out:subprocess.run(args,stdout=out,stderr=subprocess.STDOUT,check=True)
    provenance['commands'].append(args);print(c['id'],flush=True)
provenance['live_source_unchanged']=all(digest(LIVE/name)==h for name,h in provenance['source_hashes'].items())
provenance['raw_hashes']={p.name:digest(p) for p in (ROOT/'runs').iterdir()}
(ROOT/'provenance.json').write_text(json.dumps(provenance,indent=2))
