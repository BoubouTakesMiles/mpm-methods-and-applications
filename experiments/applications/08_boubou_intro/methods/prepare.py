"""Create the 9950-particle scene and record all chosen parameters."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'inputs/preview-points-9950.npz'
d=np.load(source);p=d['positions'].copy();scale=.125
h=float(d['spacing'])*scale
xs=np.unique(p[:,0]);gaps=np.where(np.diff(xs)>1.5*float(d['spacing']))[0]
assert len(gaps)==5
cuts=(xs[gaps]+xs[gaps+1])/2
labels=np.searchsorted(cuts,p[:,0])
p[:,0]=.5+(p[:,0]-(p[:,0].min()+p[:,0].max())/2)*scale
p[:,1]=.1875+h/2+(p[:,1]-p[:,1].min())*scale
p[:,2]=.5+(p[:,2]-(p[:,2].min()+p[:,2].max())/2)*scale
out=ROOT/'inputs';out.mkdir(exist_ok=True)
q=np.column_stack([p,np.full(len(p),h**3),np.full(len(p),1000*h**3),labels])
np.savetxt(out/'boubou.particles.txt',q,fmt=['%.17g']*5+['%d'])
np.savez_compressed(out/'initial-points.npz',positions=p,labels=labels,spacing=h)
scene={'word':'BOUBOU','particle_count':len(p),'letter_counts':np.bincount(labels).tolist(),
 'particle_spacing_m':h,'preview_to_simulation_scale':scale,'density_kg_m3':1000,
 'floor_y_m':.1875,'floor_temperature':{'type':'clamped linear spatial gradient','left_x_m':.14,'right_x_m':.86,'left_K':305,'right_K':350},
 'initial_temperature_K':290,'melting_temperature_K':300,'specific_heat_J_kgK':100,'latent_heat_J_kg':2000,
 'conductivity_W_mK':30,'solid_shear_modulus_Pa':10000,'bulk_modulus_Pa':50000,'liquid_viscosity_Pa_s':5,
 'gravity_m_s2':[0,-9.81,0],'mechanical_grid':64,'thermal_grid':64,'dt_s':.0025,'duration_s':5,'steps':2000,'output_stride':10,
 'thermal_transfer_beta':1,'ambient':'insulated; no ambient heating','mechanical_fields':'one shared field, matching mould driver',
 'retaining_walls':{'x_min':.08,'x_max':.92,'z_min':.25,'z_max':.75,'type':'Stationary free-slip mechanical halfspaces; thermally insulated; user approved after open-floor escape'},
 'purpose':'Presentation introduction using the existing simplified phase-change material; not physical copper',
 'changes_from_mould':'Flat heated floor with spatial gradient; insulated exposed boundaries; original conductivity 30; beta=1 enthalpy-increment transfer; scaled BOUBOU geometry; grid 64; larger time step approved for presentation trial',
 'simulation_executed':False}
(out/'scene.json').write_text(json.dumps(scene,indent=2))
print(json.dumps(scene,indent=2))
