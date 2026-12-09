from pathlib import Path
import json,csv,itertools,sys
import numpy as np
from scipy.spatial import cKDTree
from analyze import R,P,load,analyze
def grid_density(f,n):
 f=f[f[:,37]==0]  # Match the solver's exclusion of saved ballistic-spray samples.
 q=f[:,:3]*n-.5;base=np.floor(q).astype(int)-1;rho=np.zeros((n,n,n))
 for off in itertools.product(range(4),repeat=3):
  node=base+np.array(off);r=abs(q-node);w=np.where(r<1,.5*r**3-r*r+2/3,np.where(r<2,(2-r)**3/6,0)).prod(1)
  keep=((node>=0)&(node<n)).all(1);np.add.at(rho,tuple(node[keep].T),w[keep]*f[keep,33]*n**3)
 return rho
def extra(c,name):
 a,t,g,s=load(name);h=np.cbrt(a[0,0,34]);rows=[]
 for j,f in enumerate(a):
  x=f[:,:3];vol=f[:,34]*np.linalg.det(f[:,6:15].reshape(-1,3,3))*np.linalg.det(f[:,15:24].reshape(-1,3,3))
  nearest=cKDTree(x).query(x,k=2)[0][:,1]/h
  r=dict(time=float(t[j]),height95=float(np.quantile(x[:,1],.95)+h/2-.25),height99=float(np.quantile(x[:,1],.99)+h/2-.25),width_x=float(np.ptp(x[:,0])+h),width_z=float(np.ptp(x[:,2])+h),rms_speed=float(np.sqrt(np.mean(np.sum(f[:,3:6]**2,axis=1)))),nearest_q10=float(np.quantile(nearest,.1)),nearest_median=float(np.median(nearest)),nearest_q90=float(np.quantile(nearest,.9)),volume_ratio=float(vol.sum()/f[:,34].sum()),spray_fraction=float(f[:,37].mean()))
  if c['family']==0:
   notch=c.get('geometry')!=1
   intended=(x[:,0]>=.3125)&(x[:,0]<=.53125)&(x[:,2]>=.3125)&(x[:,2]<=.53125)
   if notch:intended&=~((x[:,0]>=.4375)&(x[:,2]>=.4375))
   r['on_notch_fraction']=float(np.mean((x[:,0]>=.4375)&(x[:,2]>=.4375)&(x[:,1]>=.4375))) if notch else 0.
   r['inside_cavity_fraction']=float(intended.mean());r['inside_height95']=float(np.quantile(x[intended,1],.95)+h/2-.25) if intended.any() else None
   depth=a[0,:,34].sum()/(.21875**2-(.09375**2 if notch else 0))
   r['expected_uniform_fill_depth']=float(depth)
   r['high_above_expected_fill_fraction']=float(np.mean(x[:,1]>.25+depth+2/c['n']))
  if c['family']==2:
   jet=x[x[:,0]>.65+h/2]
   r['extrudate_width_z90_m']=float(np.quantile(jet[:,2],.95)-np.quantile(jet[:,2],.05)+h) if len(jet)>1 else 0.
   r['extrudate_samples']=len(jet)
  if j in [0,len(a)-1]:r['grid_density_max_kg_m3']=float(grid_density(f,c['n']).max())
  rows.append(r)
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with (R/'derived'/f'{name}-diagnostics.csv').open('w',newline='') as file:
  w=csv.DictWriter(file,fieldnames=keys);w.writeheader();w.writerows(rows)
 result=dict(initial=rows[0],final=rows[-1],stages={str(v):rows[np.argmin(abs(t-v))] for v in [.4,1.2,1.8,2.6,3,6] if v<=t[-1]})
 stress=R/'runs'/f'{name}.stress.csv'
 if stress.exists():
  v=np.genfromtxt(stress,names=True,delimiter=',',ndmin=1);mask=(v['time']>=.2)&(v['time']<=2.2)
  result['stress']=dict(sampled_viscous_work_J=float(np.trapezoid(v['viscous_power_W'],v['time'])),max_pressure_Pa=float(v['max_pressure_Pa'].max()),mean_pressure_during_stroke_Pa=float(v['mean_pressure_Pa'][mask].mean()) if mask.any() else None,mean_viscous_power_during_stroke_W=float(v['viscous_power_W'][mask].mean()) if mask.any() else None,mean_piston_layer_stress_during_stroke_Pa=float(v['piston_layer_compressive_x_stress_Pa'][mask&(v['piston_layer_volume']>0)].mean()) if (mask&(v['piston_layer_volume']>0)).any() else None)
 return result
if __name__=='__main__':
 results=[]
 for c in P['cases']:
  if sys.argv[1:] and c['id'] not in sys.argv[1:]:continue
  name=c['id']
  if not (R/'runs'/f'{name}.status.txt').exists():continue
  r=analyze(c,name);r['diagnostics']=extra(c,name);results.append(r)
  print(name,r['complete'],r['diagnostics']['final'],r['diagnostics'].get('stress'),flush=True)
 (R/'derived/results.json').write_text(json.dumps(results,indent=2))
