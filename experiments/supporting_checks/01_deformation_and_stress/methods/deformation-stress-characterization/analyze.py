from pathlib import Path
import json, hashlib, sys
import numpy as np
import scipy
from scipy.linalg import expm, polar

R=Path(__file__).resolve().parent
D=R/'derived';D.mkdir(exist_ok=True)
cfg=json.loads((R/'protocol.json').read_text())
prov=json.loads((R/'provenance.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert all(sha(R/p)==h for p,h in prov['raw_hashes'].items())
mu=cfg['mu'];K=cfg['bulk'];I=np.eye(3)
def read(p): return np.loadtxt(p,delimiter=',',skiprows=1)
def stress(F):
 S=F/np.cbrt(np.linalg.det(F));Q=polar(S)[0];A=(S-Q)@S.T
 return 2*mu*(A-np.trace(A)*I/3)
def piola(F):return stress(F)@np.linalg.inv(F).T
def fro(A):return np.linalg.norm(A,axis=(-2,-1))
motion=[]
for c in cfg['motion']:
 a0=read(R/'runs'/f'{c["id"]}-0.csv');L=np.array(c['L']);b=np.array(c['base']);snapshots=[]
 for n in (0,c['steps']//2,c['steps']):
  a=read(R/'runs'/f'{c["id"]}-{n}.csv');F=a[:,9:18].reshape(-1,3,3);Fp=a[:,18:27].reshape(-1,3,3);tau=a[:,27:36].reshape(-1,3,3)
  t=n*c['dt'];E=expm(L*t);G=np.linalg.matrix_power(I+c['dt']*L,n)
  xe=.5+(a0[:,1:4]-.5)@E.T+b*t;xd=.5+(a0[:,1:4]-.5)@G.T+b*t
  oracle=np.array([stress(f) for f in F]);J=np.linalg.det(F)
  snapshots.append(dict(step=n,time=t,F_mean=F.mean(0).tolist(),J_mean=float(J.mean()),J_min=float(J.min()),J_max=float(J.max()),F_exact_relative_max=float(max(fro(F-E))/fro(E)),F_discrete_relative_max=float(max(fro(F-G))/fro(G)),position_exact_max=float(max(np.linalg.norm(a[:,1:4]-xe,axis=1))),position_discrete_max=float(max(np.linalg.norm(a[:,1:4]-xd,axis=1))),F_spatial_max=float(max(fro(F-F.mean(0)))),Fp_identity_max=float(max(fro(Fp-I))),tau_oracle_abs_max=float(max(fro(tau-oracle))),tau_norm_max=float(max(fro(tau))),pressure_mean=float(a[:,36].mean()),pressure_oracle_abs_max=float(max(abs(a[:,36]-K*(1-J))))))
 motion.append(dict(**c,snapshots=snapshots))
a=read(R/'runs/stress-0.csv');F=a[:,9:18].reshape(-1,3,3);Fp=a[:,18:27].reshape(-1,3,3);tau=a[:,27:36].reshape(-1,3,3)
T=np.fromfile(R/'runs/stress-tangent.bin',dtype='<f8').reshape(-1,9,9)/cfg['stress_volume']
assert len(a)==len(cfg['stress'])==len(T)
stress_results=[]
for c in cfg['stress']:
 if c['kind']!='base':continue
 k=c['id'];f=F[k];p=tau[k]@np.linalg.inv(f).T;fd=[]
 for eps in (1e-4,1e-5,1e-6):
  natives=np.zeros((9,9));oracles=np.zeros((9,9))
  for j in range(9):
   ids=[s['id'] for s in cfg['stress'] if s['name']==c['name'] and s['kind']=='perturbation' and s['epsilon']==eps and s['component']==j]
   assert len(ids)==2
   km,kp=ids
   natives[:,j]=((tau[kp]@np.linalg.inv(F[kp]).T-tau[km]@np.linalg.inv(F[km]).T)/(2*eps)).flatten()
   oracles[:,j]=((piola(np.array(cfg['stress'][kp]['F']))-piola(np.array(cfg['stress'][km]['F'])))/(2*eps)).flatten()
  fd.append(dict(epsilon=eps,native_relative=float(np.linalg.norm(T[k]-natives)/np.linalg.norm(T[k])),independent_relative=float(np.linalg.norm(T[k]-oracles)/np.linalg.norm(T[k]))))
 stress_results.append(dict(name=c['name'],id=k,F=f.tolist(),J=float(np.linalg.det(f)),tau=tau[k].tolist(),tau_norm=float(fro(tau[k])),pressure=float(a[k,36]),tau_oracle_abs=float(fro(tau[k]-stress(f))),tau_trace_abs=float(abs(np.trace(tau[k]))),tau_asymmetry=float(fro(tau[k]-tau[k].T)),tangent_asymmetry_relative=float(np.linalg.norm(T[k]-T[k].T)/np.linalg.norm(T[k])),tangent=fd))
by={s['name']:s for s in stress_results};Q=np.array(by['rotation30']['F']);obj=[]
for name in ('axial110','shear-positive'):
 s=by[name];r=by['rotated-'+name];expected=Q@np.array(s['tau'])@Q.T
 obj.append(dict(base=name,tau_absolute=float(fro(np.array(r['tau'])-expected)),tau_relative=float(fro(np.array(r['tau'])-expected)/fro(expected)),pressure_difference=float(abs(r['pressure']-s['pressure']))))
all_oracles=np.array([stress(f) for f in F]);requested=np.array([s['F'] for s in cfg['stress']])
out=dict(scope=cfg['scope'],motion=motion,stress=stress_results,objectivity=obj,all_stress_evaluations=dict(count=len(a),F_input_error_max=float(max(fro(F-requested))),Fp_identity_max=float(max(fro(Fp-I))),tau_oracle_abs_max=float(max(fro(tau-all_oracles))),pressure_oracle_abs_max=float(max(abs(a[:,36]-K*(1-np.linalg.det(F)))))),software=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__),analysis_sha256=sha(Path(__file__)),raw_hashes_verified=True)
(D/'results.json').write_text(json.dumps(out,indent=2))
for c in motion:
 s=c['snapshots'][-1];print(c['id'],{k:s[k] for k in ('F_exact_relative_max','F_discrete_relative_max','position_exact_max','J_mean','pressure_mean','tau_norm_max')})
print('all stress:',out['all_stress_evaluations']);print('objectivity:',obj)
for s in stress_results:print(s['name'],'tau',s['tau_norm'],'p',s['pressure'],'fd',s['tangent'])
