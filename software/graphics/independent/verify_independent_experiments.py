from pathlib import Path
import sys,json,hashlib
import numpy as np
R=Path(__file__).resolve().parent
args=sys.argv[1:];allow_stopped='--allow-stopped' in args
if allow_stopped:args.remove('--allow-stopped')
family,*names=args;p=R/family;prov=json.loads((p/'provenance.json').read_text());out={};selected_inputs=[]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
reports={path:dict(before=h,after=sha(Path(path))) for path,h in prov['reports_before'].items()}
assert all(v['before']==v['after'] for v in reports.values()),'Report changed'
for name in names:
 d=p/'runs'/name;rec=json.loads((d/'run.json').read_text());q=np.loadtxt(p/'inputs'/f'{rec["case"]}.particles.txt');status=dict(line.split('=',1) for line in (d/'simulation.status.txt').read_text().splitlines())
 complete=int(status['completed_steps'])==int(status['requested_steps']) and not status['error']
 assert complete or allow_stopped,(name,status)
 selected_inputs.append(q)
 valid_end=int(status['completed_steps'])*float(rec['arguments'][0])
 frames=np.loadtxt(d/'simulation.frames.csv',delimiter=',',skiprows=1,ndmin=2);state=np.memmap(d/'simulation.bin',dtype='<f8',mode='r').reshape(-1,len(q),38)
 assert len(frames)==len(state)==int(status['saved_frames']);assert np.all(np.isfinite(state));assert np.array_equal(state[:,:,33],np.broadcast_to(q[:,4],state[:,:,33].shape));assert np.array_equal(state[:,:,34],np.broadcast_to(q[:,3],state[:,:,34].shape))
 checks={};attempted_step_checks=[]
 for file in d.glob('simulation*.mixed.jsonl'):
  for line in file.read_text().splitlines():
   a=json.loads(line)
   if a['time']>=valid_end-1e-12:
    attempted_step_checks.append(a);continue
   ratio=a['residual']/a['target'];checks['max_mixed_residual_ratio']=max(ratio,checks.get('max_mixed_residual_ratio',0))
   assert ratio<=1.000001,(file,a)
   assert a['contact_residual']<=1.000001e-8,(file,a)
 if (d/'simulation.heat.csv').exists():
  heat=np.genfromtxt(d/'simulation.heat.csv',delimiter=',',names=True);checks['max_heat_residual_ratio']=float(np.max(heat['residual']/heat['target']));assert checks['max_heat_residual_ratio']<=1.000001
 if family=='bridge-supports':
  labels=np.memmap(d/'simulation.labels.bin',dtype='<i4',mode='r').reshape(-1,len(q));deck=q[:,5]==0
  assert all(len(np.unique(l[deck]))==1 for l in labels),'Deck fragmented'
  checks['deck_connected_every_saved_frame']=True
  if (d/'simulation.links.csv').exists():
   links=np.genfromtxt(d/'simulation.links.csv',delimiter=',',names=True);assert not np.any(links['broken'][links['unbreakable']>0]);checks['protected_deck_links_unbroken']=True
  else:checks['final_link_export']='Not available because the run stopped before the final export; saved deck connectivity was checked.'
 out[name]=dict(completed=bool(complete),completed_steps=int(status['completed_steps']),requested_steps=int(status['requested_steps']),valid_end_s=valid_end,stop_error=status['error'],finite_every_saved_frame=True,mass_and_reference_volume_preserved=True,frames=len(frames),particles=len(q),accepted_step_solver_checks=checks,attempted_step_checks=attempted_step_checks,raw_hashes={f.name:sha(f) for f in d.glob('simulation.*') if f.is_file()})
if family=='bridge-supports' and len(selected_inputs)==2:
 a,b=selected_inputs;decka=a[a[:,5]==0];deckb=b[b[:,5]==0];assert np.array_equal(decka,deckb)
 out['matched_deck']=True;out['extra_brace_material_kg']=float(b[:,4].sum()-a[:,4].sum())
out['report_files_unchanged']=reports;out['current_driver_sha256']=sha(p/'scene.cu');out['current_source_hashes']={str(f.relative_to(p/'snapshot/src')):sha(f) for f in (p/'snapshot/src').rglob('*') if f.is_file()}
(p/'derived'/('verification-'+'__'.join(names)+'.json')).write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k not in ['current_source_hashes','report_files_unchanged']},indent=2))
