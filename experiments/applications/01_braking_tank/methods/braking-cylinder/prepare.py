"""Prepare an isolated, matched-mass tank experiment. Never overwrite raw runs."""
from pathlib import Path
import hashlib, json, shutil, subprocess, sys, platform
import numpy as np

R = Path(__file__).resolve().parent
W = R.parent
B = W / 'application-showcase'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
for name in ('inputs', 'runs', 'derived', 'media', 'temp'):
    (R / name).mkdir(exist_ok=True)
if (R / 'src').exists():
    raise SystemExit('Source snapshot already exists; refusing to replace it.')
shutil.copytree(B / 'src', R / 'src')
p = R / 'src/objects.cuh'
s = p.read_text()
s = s.replace('CONTACT_HD Distance localDistance', '#include "../tank_geometry.cuh"\nCONTACT_HD Distance localDistance')
s = s.replace('    if(o.kind==4){', '    if(o.kind==5 || o.kind==6) return tankDistance(o,p);\n    if(o.kind==4){', 1)
s = s.replace('    double speed = length(delta);', '    if(o.kind==5 || o.kind==6) return tankSweep(o,start,delta,radius,fraction,normal);\n    double speed = length(delta);', 1)
p.write_text(s)
cases = [dict(id='unbaffled', variant=0), dict(id='disk-baffles', variant=1)]
for c in cases:
    c.update(n=32, dt=0.0005, duration_s=3.0, steps=6000, stride=40)
    (R/'inputs'/f'{c["id"]}.txt').write_text(f'{c["variant"]} 32 0.0005 6000 40\n')
protocol = dict(
    purpose='Test the sign and size of the model response to two perforated disks under braking. No predetermined winner; no report changes.',
    authorization='User selected equal liquid mass, near half full.', cases=cases,
    geometry=dict(axis='x', centre_m=[0.5,0.4375,0.5], length_m=0.625, radius_m=0.1875,
        baffle_x_m=[0.390625,0.609375], baffle_thickness_m=0.03125, hole_radius_m=0.0625,
        facets=64, circular_dimensions='Radii are polygon apothems. Maximum radial excess is sec(pi/64)-1 = 0.1206%. Flat end caps.',
        contact='Same 64-sided geometry in pressure, particle collision and display. Annular contact uses planar offsets (mitered footprint at corners), not rounded spherical offsets.'),
    liquid=dict(density_kg_m3=1000, bulk_Pa=555555.5555555556, viscosity_Pa_s=0,
        transfer='Existing liquid ASFLIP/PIC blend: transfer[1]=1, picFraction[1]=0.05; other parameters inherited from frozen application-showcase source.',
        heat=False, phase='liquid throughout', grid_spacing_m=1/32, particle_spacing_m=1/64),
    forcing=dict(gravity_m_s2=[0,-9.81,0], frame='Translating, nonrotating tank frame',
        braking_acceleration_x_m_s2=-2, inertial_acceleration_x_m_s2=2, pulse_start_s=0.4,pulse_end_s=0.9),
    fill='Unbaffled half-height lattice determines common mass. Baffled liquid is packed in complete symmetric horizontal layers. If the last layer would exceed the target, all its particles receive the same fractional reference volume and mass at unchanged density. Equal mass, different initial height and particle count. No random selection.',
    metrics=dict(window_s=[0.9,3.0], primary=['Peak-to-peak mass-centre x excursion','Time-mean total particle kinetic energy in the tank frame'],
        secondary=['Maximum absolute end-to-end height proxy: q95(y)+h/2 in first and last 15% of tank length', 'Peak axial RMS velocity'],
        checks=['Completion','Finite states','Constant mass','All liquid','Positive det(F)','Particle wall clearances','Pre-braking motion','Stored volume ratio']),
    limitations=['Illustrative uncalibrated material and coarse pressure grid.', 'Known premature grid-wall damping can contribute to differences; this experiment cannot isolate physical baffle dissipation from numerical damping.', 'No tank force or stopping-distance claim: tank motion is prescribed.', 'Single numerical pair, not a convergence study or statistical replication.'],
    randomness='None: deterministic symmetric lattice. GPU reductions may differ at roundoff.',
    frame_layout='38 little-endian FP64: x3 v3 Fe9 Fp9 C9 mass Vref phase enthalpy spray',
    runtime_limit_seconds_per_case=1800,
    baseline_hashes={str(p.relative_to(B)):sha(p) for p in [B/'scene.cu',*(B/'src').glob('*')] if p.is_file()},
    protected_hashes={str(p):sha(p) for folder in (W/'report-draft',Path('C:/Users/Lenovo/Desktop/capstone3/docs')) if folder.exists() for p in folder.rglob('*') if p.is_file() and p.suffix in ('.tex','.bib')})
(R/'protocol.json').write_text(json.dumps(protocol,indent=2))
lines=['@echo off','call "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat"','if errorlevel 1 exit /b 1',f'set "TEMP={R / "temp"}"',f'set "TMP={R / "temp"}"',f'"{W / "cuda-toolkit-12.6/bin/nvcc.exe"}" -std=c++17 -arch=sm_89 --fmad=false -O2 "{R / "scene.cu"}" -o "{R / "scene.exe"}"','exit /b %errorlevel%']
(R/'build.cmd').write_text('\n'.join(lines))
env=dict(python=sys.version,numpy=np.__version__,platform=platform.platform())
for key,args in [('gpu',['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader']),('cuda',[str(W/'cuda-toolkit-12.6/bin/nvcc.exe'),'--version'])]:
    env[key]=subprocess.check_output(args,text=True).strip()
(R/'environment.json').write_text(json.dumps(env,indent=2))
print('Prepared isolated cylindrical tank comparison.')
