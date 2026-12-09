from pathlib import Path
import json,hashlib,sys,platform
R=Path(__file__).resolve().parents[1]; W=R.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source=(W/'solid-recovery-characterization/check.cu').read_text()
source=source.replace('int n,np,steps,stride,transfer;double stretch,dt,pic;', 'int n,np,steps,stride,transfer,mode;double stretch,dt,pic;')
source=source.replace('>>transfer>>pic;', '>>transfer>>pic>>mode;')
source=source.replace('a.enthalpy=-1000;p.push_back(a);','''a.enthalpy=-1000;
  if(mode==1){a.v=V{{-8*X[1],8*X[0],0}};if(transfer==0){a.affine(0,1)=-8;a.affine(1,0)=8;}}
  p.push_back(a);''')
(R/'solid.cu').write_text(source)
cases=[]
for name,transfer,pic in [('PIC',1,1),('FLIP',1,0),('blend05',1,.05),('APIC',0,0)]:
 for motion,mode,stretch,duration in [('rotation',1,1,.3),('release',0,1.1,.04)]:
  c=dict(id=f'{motion}-{name}',family=motion,exe=str(R/'solid.exe'),n=32,particles=512,dt=.0001,duration=duration,transfer=transfer,pic=pic,fields=37)
  c['input']=[32,8,stretch,c['dt'],round(duration/c['dt']),max(1,round(duration/c['dt']/100)),transfer,pic,mode];cases.append(c)
for viscosity in (0,5,50,200):
 c=dict(id=f'viscosity-{viscosity}',family='viscosity',exe=str(W/'liquid-characterization/check.exe'),n=32,particles=1024,dt=.00025,duration=1.,transfer=1,pic=.05,viscosity=viscosity,fields=38)
 c['input']=[0,32,c['dt'],4000,40,1,.05,viscosity];cases.append(c)
for c in cases:(R/'inputs'/f"{c['id']}.txt").write_text(' '.join(map(str,c['input'])))
protocol=dict(cases=cases,randomness='None; deterministic regular samples',solid='0.125m cube, rho1000, centre(0.5,0.5,0.5); no gravity, heat, contact or added viscosity. Rotation omega8/s; APIC initialized with exact affine gradient. Release diag(1.1,1/sqrt(1.1),1/sqrt(1.1)), initial velocity zero. Default solid model.',liquid='Same initial column and basin as liquid-characterization; viscosity only changes; same dt/grid/transfer; not calibrated substances.',limits=dict(case_wall_seconds=1800,batch_wall_seconds=14400,max_retries_after_diagnosed_fix=2,timeout_retry=False),policy='No automatic parameter changes. Retain failures. Fix harness or runtime errors only; scientific model changes require author review. Source frozen; main solver untouched.',source_hashes={p.name:sha(p) for p in (R/'snapshot').iterdir() if p.is_file()},python=sys.version,platform=platform.platform())
(R/'protocol.json').write_text(json.dumps(protocol,indent=2))
nvcc=W/'cuda-toolkit-12.6/bin/nvcc.exe'
(R/'build.cmd').write_text('\n'.join(['@echo off','call "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat"','if errorlevel 1 exit /b 1',f'set "TEMP={R / "temp"}"',f'set "TMP={R / "temp"}"',f'"{nvcc}" -std=c++17 -arch=sm_89 --fmad=false -O2 "{R / "solid.cu"}" -o "{R / "solid.exe"}"','exit /b %errorlevel%']))
print('Prepared',len(cases),'cases')
