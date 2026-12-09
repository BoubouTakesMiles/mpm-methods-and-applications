from pathlib import Path
import json,hashlib,shutil,subprocess,sys,platform
import numpy as np
from scipy.spatial.transform import Rotation
R=Path(__file__).resolve().parent;LIVE=Path('C:/Users/Lenovo/Desktop/capstone3/mpm/src')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
resume='--use-built-empty' in sys.argv
if (R/'runs').exists() and (not resume or any((R/'runs').iterdir())):raise SystemExit('Refusing raw overwrite')
if not resume:shutil.copytree(LIVE,R/'snapshot')
else:assert all(sha(p)==sha(R/'snapshot'/p.name) for p in LIVE.iterdir() if p.is_file())
for d in ('runs','inputs','temp'): (R/d).mkdir(exist_ok=True)
fields={'translation':(np.zeros((3,3)),[.2,-.1,.05]),'rotation':(np.array([[0,-2,0],[2,0,0],[0,0,0]]),[0,0,0]),'stretch':(np.diag([.5,-.25,0]),[0,0,0]),'shear':(np.array([[0,1,0],[0,0,0],[0,0,0]]),[0,0,0])}
cases=[]
for field,(L,b) in fields.items():
 for dt in (.01,.005,.0025):
  c=dict(id=f'{field}-dt{dt:g}',field=field,dt=dt,steps=round(.2/dt),L=L.tolist(),base=b);cases.append(c)
  (R/'inputs'/f'{c["id"]}.txt').write_text(' '.join(map(str,[dt,c['steps'],*L.flat,*b])))
Q=Rotation.from_euler('z',30,degrees=True).as_matrix();Q90=Rotation.from_euler('z',90,degrees=True).as_matrix()
shear=np.eye(3);shear[0,1]=.1;negative=np.eye(3);negative[0,1]=-.1
base={'identity':np.eye(3),'rotation30':Q,'rotation90':Q90,'isotropic095':.95*np.eye(3),'isotropic105':1.05*np.eye(3),'axial090':np.diag([.9,1,1]),'axial110':np.diag([1.1,1,1]),'shear-negative':negative,'shear-positive':shear,'rotated-axial110':Q@np.diag([1.1,1,1]),'rotated-shear-positive':Q@shear}
states=[]
for name,F in base.items():
 states.append(dict(id=len(states),name=name,kind='base',F=F.tolist()))
 for eps in (1e-4,1e-5,1e-6):
  for j in range(9):
   for sign in (-1,1):
    f=F.copy();f.flat[j]+=sign*eps;states.append(dict(id=len(states),name=name,kind='perturbation',epsilon=eps,component=j,sign=sign,F=f.tolist()))
(R/'inputs/stress.txt').write_text(str(len(states))+'\n'+'\n'.join(' '.join(map(str,np.array(c['F']).flat)) for c in states))
protocol=dict(scope='Unchanged main baseline kernels; isolated prescribed-grid kinematics and local solid constitutive response. Not a full mechanics solve.',grid_n=32,rho=1000,block_origin=[.4375]*3,block_width=.125,particle_sampling=[8]*3,duration=.2,mu=416666.6666666667,bulk=555555.5555555556,thetaC=.2,thetaS=.2,phase='solid',Fp='identity',gravity=False,contact=False,heat=False,source=str(LIVE),motion=cases,stress=states,stress_volume=1e-6,stress_pressure='Direct particleBulkState helper at zero trial time increment; not a validation of the global pressure solve.',measurement_plan=['F and position vs exact exponential flow and separate Euler discrete oracle','determinant, Fp and spatial uniformity','shape stress vs independent polar-decomposition oracle','bulk pressure vs K(1-det F)','objectivity under left rigid rotation','tangent vs central finite differences of both independent and native Piola shape stress; epsilon sweep'],images='Actual saved positions for motion; reference cube transformed by each saved constitutive F for static states; static diagrams are prescribed geometry, not integrated trajectories',randomness='None',saved_motion_steps='0, N/2, N')
(R/'protocol.json').write_text(json.dumps(protocol,indent=2))
nvcc=R.parent/'cuda-toolkit-12.6/bin/nvcc.exe'
command='\n'.join(['@echo off','call "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat"','if errorlevel 1 exit /b 1',f'set "TEMP={R / "temp"}"',f'set "TMP={R / "temp"}"',f'"{nvcc}" -std=c++17 -arch=sm_89 --fmad=false -O2 "{R / "check.cu"}" -o "{R / "check.exe"}"','exit /b %errorlevel%'])
(R/'build.cmd').write_text(command)
if not resume:
 with (R/'build.log').open('w') as f:subprocess.run(['cmd.exe','/d','/c',str(R/'build.cmd')],stdout=f,stderr=subprocess.STDOUT,check=True)
provenance=dict(source_hashes={p.name:sha(p) for p in LIVE.iterdir() if p.is_file()},python=sys.version,platform=platform.platform(),nvcc=subprocess.check_output([str(nvcc),'--version'],text=True),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True),harness_sha256=sha(R/'check.cu'),driver_sha256=sha(Path(__file__)),executable_sha256=sha(R/'check.exe'),commands=[])
for mode,name in [('motion',c['id']) for c in cases]+[('stress','stress')]:
 args=[str(R/'check.exe'),mode,str(R/'inputs'/f'{name}.txt'),str(R/'runs'/name)]
 with (R/'runs'/f'{name}.log').open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
 provenance['commands'].append(args);print(name,flush=True)
provenance['live_source_unchanged']=all(sha(LIVE/n)==v for n,v in provenance['source_hashes'].items())
provenance['raw_hashes']={str(p.relative_to(R)):sha(p) for d in ('inputs','runs') for p in (R/d).iterdir()}
(R/'provenance.json').write_text(json.dumps(provenance,indent=2))
