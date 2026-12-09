"""Replay one catalogued case into a new directory. Never overwrite evidence."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, time

ROOT=Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',nargs='?')
    parser.add_argument('--list',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--executable',type=Path,help='Optional rebuilt executable; original evidence remains unchanged')
    args=parser.parse_args()
    catalog=json.loads((ROOT/'catalog.json').read_text(encoding='utf-8'))
    if args.list:
        for c in catalog['cases']:print(c['id']+' ['+c['role']+']')
        return
    found=[c for c in catalog['cases'] if c['id']==args.case]
    if len(found)!=1:parser.error('Choose an exact case ID from --list')
    case=found[0]
    if not args.output and not args.dry_run:parser.error('--output is required; choose a new folder')
    output=(args.output or ROOT/'reruns'/'EXAMPLE').resolve()
    for protected in ['experiments','report','software','manifests','tools']:
        if output.is_relative_to(ROOT/protected):parser.error('Output must be outside archived evidence, software, tools and report folders')
    command=[s.replace('{root}',str(ROOT)).replace('{output}',str(output)) for s in case['command']]
    if args.executable:command[0]=str(args.executable.resolve())
    assert Path(command[0]).is_file(),command[0]
    file_manifest=json.loads((ROOT/'manifests/files.json').read_text(encoding='utf-8'))
    hashes={r['destination']:r['sha256'] for r in file_manifest['files']}
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for path in case['inputs']:
        assert digest(ROOT/path)==hashes[path],f'Changed input: {path}'
    if not args.executable:
        expected=catalog['builds'][case['build']]['original_executable_sha256']
        assert digest(Path(command[0]))==expected,'Original executable hash mismatch'
    info={'case':case['id'],'command':command,'environment_flags':case['environment'],'original_recorded_exit_code':case['recorded_exit_code'],'output':str(output),'executable_sha256':digest(Path(command[0]))}
    if args.dry_run:print(json.dumps(info,indent=2));return
    output.mkdir(parents=True,exist_ok=False)
    env={k:v for k,v in os.environ.items() if not k.startswith(('CAPSTONE_','EXP2_'))}
    env.update({str(k):str(v) for k,v in case['environment'].items()})
    info['started_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    record=output/'replay-record.json'
    record.write_text(json.dumps(info,indent=2),encoding='utf-8')
    started=time.monotonic()
    with (output/'console.log').open('w',encoding='utf-8') as log:
        run=subprocess.run(command,cwd=output,env=env,stdout=log,stderr=subprocess.STDOUT)
    info.update(exit_code=run.returncode,wall_seconds=time.monotonic()-started)
    record.write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(json.dumps(info,indent=2))
    raise SystemExit(run.returncode)
if __name__=='__main__':main()
