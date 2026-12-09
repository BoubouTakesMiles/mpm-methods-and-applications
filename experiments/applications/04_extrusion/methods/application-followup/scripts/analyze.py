"""Measurements from saved particles, never from rendered surfaces."""
from pathlib import Path
import json,csv,sys,hashlib
import numpy as np
R=Path(__file__).resolve().parents[1]
P=json.loads((R/'protocol.json').read_text())

def select_main(results):
 """Keep each pair under the same completed setup; retain all raw attempts."""
 selected={}
 for base in dict.fromkeys(r['configuration']['id'] for r in results):
  attempts=[r for r in results if r['configuration']['id']==base];completed=[r for r in attempts if r['complete']]
  selected[base]=(completed or attempts)[-1]
 for family in range(5):
  for suffix in ['-retry2','-retry1','']:
   pair=[r for r in results if r['configuration']['family']==family and r['id']==r['configuration']['id']+suffix]
   if len(pair)==2 and all(r['complete'] for r in pair):
    for r in pair:selected[r['configuration']['id']]=r
    break
 return list(selected.values())

def load(name):
 p=R/'runs'/name
 status=dict(l.split('=',1) for l in p.with_suffix('.status.txt').read_text().splitlines())
 meta=np.loadtxt(p.with_suffix('.frames.csv'),delimiter=',',skiprows=1,ndmin=2)
 count=int(status['particles']);data=np.memmap(p.with_suffix('.bin'),dtype='<f8',mode='r')
 assert data.size==len(meta)*count*38,(name,data.size,len(meta),count)
 a=data.reshape(len(meta),count,38)
 geometry=[json.loads(l) for l in p.with_suffix('.geometry.jsonl').read_text().splitlines()]
 assert len(geometry)==len(meta)
 return a,meta[:,1],geometry,status

def distance(x,o):
 q=x-np.array(o['center']);kind=o['kind'];size=np.array(o['size'])
 if kind==0:return q@np.array(o['normal'])
 if kind==1:
  excess=np.abs(q)-size
  return np.linalg.norm(np.maximum(excess,0),axis=1)+np.minimum(excess.max(1),0)
 if kind==2:return np.linalg.norm(q,axis=1)-size[0]
 axis=2 if kind==4 else 1;radial=[i for i in range(3) if i!=axis]
 excess=np.column_stack([np.linalg.norm(q[:,radial],axis=1)-size[0],np.abs(q[:,axis])-size[1]])
 return np.linalg.norm(np.maximum(excess,0),axis=1)+np.minimum(excess.max(1),0)

def analyze(c,name):
 c=c.copy()
 inp=R/'inputs'/f'{name}.txt'
 if inp.exists():
  values=inp.read_text().split()
  c.update(n=int(values[2]),dt=float(values[3]),steps=int(values[4]),stride=int(values[5]),duration=float(values[3])*int(values[4]),domain_scale=1.)
 if '-retry' in name and c['family'] in (1,2):c['geometry_revision']='Blade flush with floor' if c['family']==1 else 'Receiving tray added'
 if c['family']==4:c['support_condition']='sticking floor' if name.endswith('-retry2') else 'free-slip floor'
 if c['family']==0:c['geometry_revision']='square cavity without notch' if c.get('geometry')==1 else 'compact L cavity'
 a,t,g,status=load(name);assert np.isfinite(a).all(),name
 h=float(np.cbrt(a[0,0,34]));mass=a[:,:,33];m0=float(mass[0].sum());rows=[]
 if c['family']==0:
  walls=g[0]['objects'];origin=np.array([next(o['center'][axis] for o in walls if o['kind']==0 and o['normal'][axis]>0) for axis in [0,2]])
  upper=np.array([next(o['center'][axis] for o in walls if o['kind']==0 and o['normal'][axis]<0) for axis in [0,2]])
  bins_shape=np.rint((upper-origin)/h).astype(int);notch=next((o for o in walls if o['kind']==1),None)
  notch_start=np.rint((np.array(notch['center'])[[0,2]]-np.array(notch['size'])[[0,2]]-origin)/h).astype(int) if notch else bins_shape.copy()
  cavity_bins=int(np.prod(bins_shape)-np.prod(bins_shape-notch_start))
 for f,time,geom in zip(a,t,g):
  x=f[:,:3];speed=np.linalg.norm(f[:,3:6],axis=1);com=np.average(x,axis=0,weights=f[:,33]);extent=np.ptp(x,axis=0)+h
  r=dict(time_s=float(time),mass_kg=float(f[:,33].sum()),com_x=float(com[0]),com_y=float(com[1]),com_z=float(com[2]),extent_x=float(extent[0]),extent_y=float(extent[1]),extent_z=float(extent[2]),speed_rms=float(np.sqrt(np.average(speed**2,weights=f[:,33]))),speed_max=float(speed.max()),kinetic_J=float(.5*np.sum(f[:,33]*speed**2)),liquid_phase_fraction=float(np.mean(f[:,35])),mean_liquid_fraction=float(np.clip(f[:,36]/2000,0,1).mean()),temperature_min_K=float((300+np.minimum(f[:,36],0)/100+np.maximum(f[:,36]-2000,0)/100).min()),temperature_max_K=float((300+np.minimum(f[:,36],0)/100+np.maximum(f[:,36]-2000,0)/100).max()),plastic_changed_fraction=float(np.mean(np.linalg.norm(f[:,15:24]-np.eye(3).ravel(),axis=1)>1e-6)))
  gap=x[:,1]-.25-h/2
  for o in geom['objects']:gap=np.minimum(gap,distance(x,o)-h/2)
  r['minimum_footprint_gap_m']=float(gap.min())
  if c['family']==0:
   # Occupied horizontal particle-spacing bins in the L-shaped mould.
   bins=np.floor((x[:,[0,2]]-origin)/h).astype(int)
   valid=(bins>=0).all(1)&(bins<bins_shape).all(1)&~((bins[:,0]>=notch_start[0])&(bins[:,1]>=notch_start[1]))
   r['mould_footprint_bin_coverage']=len(set(map(tuple,bins[valid])))/cavity_bins
   r['outside_mould_footprint_fraction']=float(np.mean(~valid))
  if c['family']==1:
   d=np.array([.14*np.clip((time-.4)/.8,0,1)-.14*np.clip((time-1.8)/.8,0,1),.20*np.clip((time-1.2)/.6,0,1),0])
   q=x-d
   bottom=geom['objects'][0]['center'][1]+geom['objects'][0]['size'][1]-d[1]
   inside=(q[:,0]>.17)&(q[:,0]<.32)&(q[:,1]>bottom)&(q[:,1]<.385)&(q[:,2]>.405)&(q[:,2]<.595)
   r['inside_bucket_fraction']=float(inside.mean());r['above_045_fraction']=float(np.mean(x[:,1]>.45))
   r['pile_height_q99_m']=float(np.quantile(x[:,1],.99)+h/2-.25)
  if c['family']==2:
   r['past_nozzle_fraction']=float(np.mean(x[:,0]>.65+h/2));r['front_x_m']=float(np.quantile(x[:,0],.99)+h/2)
  if c['family']==3:
   for label,mask in [('left',x[:,0]<.28125),('right',x[:,0]>.71875)]:
    r[label+'_height_m']=float(np.quantile(x[mask,1],.95)+h/2-.25) if mask.any() else None
   r['right_minus_left_height_m']=r['right_height_m']-r['left_height_m'] if r['left_height_m'] is not None and r['right_height_m'] is not None else None
   r['height_q99_m']=float(np.quantile(x[:,1],.99)+h/2-.25)
  if c['family']==4:
   r['height_q95_m']=float(np.quantile(x[:,1],.95)+h/2-.25)
   r['com_displacement_x_m']=float(com[0]-a[0,:,0].mean())
  rows.append(r)
 out=R/'derived'/f'{name}.csv'
 with out.open('w',newline='') as file:
  w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 stages={}
 selected=([0,.4,1.2,1.8,2.6,3] if c['family']==1 else [0,.4,.9,1.5,3] if c['family']==3 else [0,1,3,5.9,6,6.5] if c['family']==0 else [0,.2,1,2.2,2.5] if c['family']==2 else [0,.2,1.4,2.6,2.8])
 for target in selected:
  if target<=t[-1]+1e-10:stages[str(target)]=rows[int(np.argmin(abs(t-target)))]
 result=dict(id=name,configuration=c,status=status,complete=int(status['completed_steps'])==int(status['requested_steps']) and not status['error'],last_time_s=float(t[-1]),frames=len(t),particles=a.shape[1],mass_initial_kg=m0,mass_max_absolute_change_kg=float(np.max(np.abs(mass.sum(1)-m0))),minimum_footprint_gap_m=min(r['minimum_footprint_gap_m'] for r in rows),max_liquid_phase_fraction=max(r['liquid_phase_fraction'] for r in rows),max_mean_liquid_fraction=max(r['mean_liquid_fraction'] for r in rows),stages=stages,final=rows[-1])
 result['temperature_max_K']=max(r['temperature_max_K'] for r in rows)
 result['temperature_min_K']=min(r['temperature_min_K'] for r in rows)
 if c['family']==3:
  after=[r for r in rows if r['time_s']>=.9]
  result['after_braking']=dict(com_x_excursion_m=max(r['com_x'] for r in after)-min(r['com_x'] for r in after),maximum_height_difference_m=max(abs(r['right_minus_left_height_m']) for r in after if r['right_minus_left_height_m'] is not None),mean_kinetic_J=float(np.mean([r['kinetic_J'] for r in after]))) if after else None
 return result

if __name__=='__main__':
 wanted=sys.argv[1:];results=[]
 for c in P['cases']:
  names=[c['id']]
  for name in names:
   if wanted and name not in wanted:continue
   if not (R/'runs'/f'{name}.status.txt').exists():continue
   result=analyze(c,name);results.append(result);print(name,result['complete'],result['last_time_s'],result['status']['error'],flush=True)
 (R/'derived/results.json').write_text(json.dumps(results,indent=2))
