from pathlib import Path
import numpy as np,json,hashlib,sys
R=Path(__file__).resolve().parent;D=R/'derived';D.mkdir(exist_ok=True);records=[]
for n in (512,1024):
 dx=.25/n;x=(np.arange(n)+.5)*dx+.375;rho=1000.;cp=100.;latent=2000.;k=100.;alpha=k/(rho*cp);e=np.where(x<.5,4000.,-500.);times=np.linspace(0,2,101);profiles=[e.copy()];energy0=e.sum()*rho*dx
 substeps=int(np.ceil(.02/(.4*dx*dx/alpha)));dt=.02/substeps;de=np.empty(n);temp=np.empty(n)
 for j in range(100):
  for step in range(substeps):
   temp=300+np.minimum(e,0)/cp+np.maximum(e-latent,0)/cp;flux=k*np.diff(temp)/dx;de[0]=flux[0];de[-1]=-flux[-1];de[1:-1]=flux[1:]-flux[:-1];e+=dt/(rho*dx)*de
  profiles.append(e.copy())
 profiles=np.array(profiles);fraction=np.clip(profiles/latent,0,1);depth=fraction[:,x>=.5].sum(axis=1)*dx;energy=profiles.sum(axis=1)*rho*dx
 np.savez(D/f'reference-{n}.npz',x=x,time=times,enthalpy=profiles,melted_depth=depth,energy_per_area=energy)
 records.append(dict(cells=n,dx=dx,substeps_per_output=substeps,dt=dt,max_energy_drift_per_area=float(np.max(abs(energy-energy0))),final_equivalent_melted_depth=float(depth[-1])))
 print(records[-1],flush=True)
a=np.load(D/'reference-512.npz');b=np.load(D/'reference-1024.npz');out=dict(equation='rho de/dt = k d2T(e)/dx2',boundary='zero flux at both ends',initial='e=4000 left half, -500 right half',scheme='Conservative finite-volume fluxes with forward Euler; dt <= .4 dx^2/alpha; uniform cross-section, no mechanics',records=records,max_depth_difference=float(np.max(abs(a['melted_depth']-b['melted_depth']))),final_depth_difference=float(abs(a['melted_depth'][-1]-b['melted_depth'][-1])),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),python=sys.version,numpy=np.__version__)
(D/'reference.json').write_text(json.dumps(out,indent=2))
