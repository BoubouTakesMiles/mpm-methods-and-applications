from pathlib import Path
import argparse,json,hashlib,subprocess,time,os,shutil
R=Path(__file__).resolve().parent
if R.name=='methods':R=R.parent
S=R/'software'
if not S.exists():S=R.parents[2]/'software/builds/boubou_playful'
p=argparse.ArgumentParser();p.add_argument('kind',choices=['rolling','bowling']);p.add_argument('--case');p.add_argument('--software',type=Path);a=p.parse_args()
if a.software:S=a.software.resolve()
C=R/'cases'/(a.case or f'{a.kind}-2s');raw=C/'raw'
assert not (raw/'simulation.bin').exists(),'Never overwrite an existing simulation'
shutil.copytree(S/'source',raw/'source');shutil.copy2(S/'solver.exe',raw/'solver.exe')
scene=json.loads((C/'inputs/scene.json').read_text())
cmd=[str(S/'solver.exe'),str(C/'inputs/boubou.particles.txt'),str(raw/'simulation'),str(scene['duration_s']),str(scene['dt_cap_s']),str(scene['shear_modulus_Pa']),'1',a.kind]
h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
record={'case':C.name,'command':cmd,'status':'running','started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'particle_count':9950,'executable_sha256':h(S/'solver.exe'),'input_sha256':h(C/'inputs/boubou.particles.txt'),'source_hashes':{f.relative_to(S).as_posix():h(f) for f in (S/'source').rglob('*') if f.is_file()},'parameters':scene,'environment':{}}
(C/'record.json').write_text(json.dumps(record,indent=2));start=time.monotonic()
env={k:v for k,v in os.environ.items() if not k.startswith(('CAPSTONE_','EXP2_'))}
with (raw/'console.log').open('w') as log:
    run=subprocess.run(cmd,cwd=raw,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=0x08000000)
record.update(exit_code=run.returncode,wall_seconds=time.monotonic()-start,status='completed' if run.returncode==0 else 'stopped_or_failed')
(C/'record.json').write_text(json.dumps(record,indent=2))
print(json.dumps({'case':C.name,'exit_code':run.returncode,'wall_seconds':record['wall_seconds']}),flush=True)
raise SystemExit(run.returncode)
