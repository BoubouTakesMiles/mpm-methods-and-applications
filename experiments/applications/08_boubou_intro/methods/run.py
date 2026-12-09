"""Launch a recorded, immutable five-second BOUBOU case."""
from pathlib import Path
import hashlib,json,os,subprocess,time,argparse,shutil
ROOT=Path(__file__).resolve().parents[1]
SOFTWARE=ROOT/'software'
if not SOFTWARE.exists():SOFTWARE=ROOT.parents[2]/'software/builds/boubou_intro'
p=argparse.ArgumentParser();p.add_argument('--case',default='tray-gradient-5s');p.add_argument('--dt',type=float,default=.0025)
p.add_argument('--steps',type=int,default=2000);p.add_argument('--stride',type=int,default=10)
a=p.parse_args();case=ROOT/'cases'/a.case;raw=case/'raw';raw.mkdir(parents=True,exist_ok=False)
inputs=case/'inputs';shutil.copytree(ROOT/'inputs',inputs)
scene=json.loads((inputs/'scene.json').read_text());scene.update(dt_s=a.dt,steps=a.steps,duration_s=a.dt*a.steps,output_stride=a.stride,conductivity_W_mK=30)
scene['floor_temperature'].update(left_K=305,right_K=350)
scene['retaining_walls']={'x_min':.08,'x_max':.92,'z_min':.25,'z_max':.75,'type':'Stationary free-slip mechanical halfspaces; thermally insulated; user approved after open-floor escape'}
scene['changes_from_mould']='Flat heated floor with spatial gradient; insulated exposed boundaries; original conductivity 30; beta=1 enthalpy-increment transfer; scaled BOUBOU geometry; grid 64; larger time step approved for presentation trial'
(inputs/'scene.json').write_text(json.dumps(scene,indent=2))
command=[str(SOFTWARE/'solver.exe'),str(inputs/'boubou.particles.txt'),str(raw/'simulation'),str(a.dt),str(a.steps),str(a.stride),'64','30','305','350']
shutil.copytree(SOFTWARE/'source',raw/'source')
shutil.copy2(SOFTWARE/'solver.exe',raw/'solver.exe')
digest=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
record={'case':a.case,'command':command,'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
 'particle_count':9950,'source_hashes':{str(f.relative_to(SOFTWARE)):digest(f) for f in (SOFTWARE/'source').rglob('*') if f.is_file()},
 'executable_sha256':digest(SOFTWARE/'solver.exe'),'input_sha256':digest(inputs/'boubou.particles.txt'),
 'environment':{},'parameters':scene,'status':'running'}
(case/'record.json').write_text(json.dumps(record,indent=2))
env={k:v for k,v in os.environ.items() if not k.startswith(('CAPSTONE_','EXP2_'))}
start=time.monotonic()
with (raw/'console.log').open('w') as log:
 run=subprocess.run(command,cwd=raw,env=env,stdout=log,stderr=subprocess.STDOUT)
record.update(exit_code=run.returncode,wall_seconds=time.monotonic()-start,status='completed' if run.returncode==0 else 'failed')
(case/'record.json').write_text(json.dumps(record,indent=2))
print(json.dumps({'case':a.case,'exit_code':run.returncode,'wall_seconds':record['wall_seconds']}))
raise SystemExit(run.returncode)
