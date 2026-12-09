from pathlib import Path
import argparse,json,hashlib,subprocess,time,os,shutil
R=Path(__file__).resolve().parents[1];S=R/'software'
if not S.exists():S=R.parents[2]/'software/builds/boubou_bounce'
p=argparse.ArgumentParser();p.add_argument('--case',default='soft-bounce-5s');p.add_argument('--mu',type=float,default=5000);a=p.parse_args()
C=R/'cases'/a.case;raw=C/'raw';raw.mkdir(parents=True,exist_ok=False);shutil.copytree(R/'inputs',C/'inputs')
shutil.copytree(S/'source',raw/'source');shutil.copy2(S/'solver.exe',raw/'solver.exe')
scene=json.loads((C/'inputs/scene.json').read_text());scene.update(transfer='99.5% FLIP / 0.5% PIC',dt_cap_s=.0025,shear_modulus_Pa=a.mu,bulk_modulus_Pa=5*a.mu)
(C/'inputs/scene.json').write_text(json.dumps(scene,indent=2))
cmd=[str(S/'solver.exe'),str(C/'inputs/boubou.particles.txt'),str(raw/'simulation'),'5','.0025',str(a.mu),'1']
h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
record={'case':a.case,'command':cmd,'status':'running','started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'particle_count':9950,
 'executable_sha256':h(S/'solver.exe'),'input_sha256':h(C/'inputs/boubou.particles.txt'),
 'source_hashes':{f.relative_to(S).as_posix():h(f) for f in (S/'source').rglob('*') if f.is_file()},'parameters':json.loads((C/'inputs/scene.json').read_text()),'environment':{}}
(C/'record.json').write_text(json.dumps(record,indent=2));start=time.monotonic();env={k:v for k,v in os.environ.items() if not k.startswith(('CAPSTONE_','EXP2_'))}
with (raw/'console.log').open('w') as log:run=subprocess.run(cmd,cwd=raw,env=env,stdout=log,stderr=subprocess.STDOUT)
record.update(exit_code=run.returncode,wall_seconds=time.monotonic()-start,status='completed' if run.returncode==0 else 'failed');(C/'record.json').write_text(json.dumps(record,indent=2));print(json.dumps({'exit_code':run.returncode,'wall_seconds':record['wall_seconds']}));raise SystemExit(run.returncode)
