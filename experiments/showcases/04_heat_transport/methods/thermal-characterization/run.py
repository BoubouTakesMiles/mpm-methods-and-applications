from pathlib import Path
import os, sys, json, hashlib, shutil, subprocess, time, platform
import numpy as np

R=Path(__file__).resolve().parent
LIVE=Path('C:/Users/Lenovo/Desktop/capstone3')
CP=100.; RHO=1000.; K=100.; TM=300.; ALPHA=K/(RHO*CP)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,indent=2),encoding='utf-8')
def snapshot():
    files={}
    for name,sub,exe in [('grid','experiments/experiment1','capstone_mpm_experiment1.exe'),('pair','experiments/experiment2','capstone_mpm_experiment2.exe')]:
        dst=R/'snapshot'/name; dst.mkdir(parents=True,exist_ok=False)
        shutil.copytree(LIVE/sub/'mpm/src',dst/'src')
        shutil.copy2(LIVE/'build'/exe,dst/'solver.exe')
        for p in (LIVE/sub/'mpm/src').iterdir():
            if p.is_file(): files[str(p)]=sha(p)
        files[str(LIVE/'build'/exe)]=sha(LIVE/'build'/exe)
    save(R/'provenance.json',dict(live_hashes=files,python=sys.version,numpy=np.__version__,platform=platform.platform(),seed=20261114,driver_sha256=sha(Path(__file__))))

def run(name,variant,x,T,h,grid,dt,end,kind,extra=None,k=K):
    d=R/'runs'/name; d.mkdir(parents=True,exist_ok=False)
    n=len(x); mass=RHO*h**3; steps=round(end/dt); stride=max(1,steps//100)
    head=['MPM1',n,8,grid,-1,10000,10000,0,.2,.2,CP,TM,20000,k,1,-1,-1,0,0,0]
    rows=[]
    for pos,temp in zip(x,T): rows.append([*pos,0,0,0,mass,h**3,*np.eye(3).ravel(),*np.eye(3).ravel(),CP*(temp-TM),0])
    inp=d/'input.txt';inp.write_text(' '.join(map(str,head))+'\n'+'\n'.join(' '.join(format(float(v),'.17g') for v in row) for row in rows)+'\n')
    env={a:b for a,b in os.environ.items() if not a.startswith(('CAPSTONE_','EXP2_'))}
    flags={'EXP2_PARTICLE_HEAT':'1'} if variant=='pair' else {};env.update(flags)
    cmd=list(map(str,[R/'snapshot'/variant/'solver.exe',inp,d/'simulation',steps,dt,stride,'heat','free-slip']))
    meta=dict(name=name,variant=variant,kind=kind,n=n,h=h,grid=grid,dt=dt,end=end,steps=steps,stride=stride,mass=mass,cp=CP,rho=RHO,k=k,tm=TM,flags=flags,command=cmd,input_sha256=sha(inp),extra=extra or {})
    save(d/'run.json',meta); print('START',name,flush=True); start=time.perf_counter()
    with (d/'stdout.txt').open('w') as f: result=subprocess.run(cmd,cwd=d,env=env,stdout=f,stderr=subprocess.STDOUT)
    meta.update(exit_code=result.returncode,wall_seconds=time.perf_counter()-start);save(d/'run.json',meta)
    print('END',name,result.returncode,round(meta['wall_seconds'],2),flush=True)

def pair(variant,ratio,dt=.02,k=K,coincident=False):
    h=.025;dist=ratio*h;x=np.array([[.5-dist/2,.5,.5],[.5+dist/2,.5,.5]])
    run(f'1A-{variant}-r{ratio:g}-dt{dt:g}-k{k:g}',variant,x,np.array([255.,265.]),h,32,dt,2.,'pair',dict(ratio=ratio),k=k)

def slab(variant,n,grid,dt=.02,jitter=False):
    L=.25;h=L/n;origin=np.array([.375,.4375,.4375])
    x=np.array(np.meshgrid((np.arange(n)+.5)*h,(np.arange(n//2)+.5)*h,(np.arange(n//2)+.5)*h,indexing='ij')).reshape(3,-1).T+origin
    if jitter: x+=np.random.default_rng(20261114).uniform(-.1,.1,x.shape)*h
    T=260+5*np.cos(np.pi*(x[:,0]-origin[0])/L)
    run(f'1B-{variant}-n{n}-g{grid}-dt{dt:g}-j{int(jitter)}',variant,x,T,h,grid,dt,4.,'slab',dict(L=L,origin=origin.tolist(),jitter=jitter))

if __name__=='__main__':
    snapshot()
    save(R/'protocol.json',dict(purpose='Tests 1A and 1B only; existing binaries in heat-only mode; no solver edits',pair='Two equal masses at 255/265 K; continuum equilibrium 260 K when connected; exact two-body exponential only for pair operator',slab='Insulated rectangular slab 0.25 x 0.125 x 0.125 m; T=260+5*cos(pi*(x-.375)/.25); exact T(t)=260+5*cos(...)*exp(-alpha*pi^2*t/L^2)',alpha=ALPHA,metrics='RMS and max temperature error, mode amplitude, energy drift, bounds, stationary geometry, solver residuals',criteria='No arbitrary accuracy pass threshold: report measured errors and refinement trends; energy relative to initial temperature-variation energy; phase and position must remain unchanged',jitter='Seed 20261114, uniform +/-0.1 particle spacing per coordinate, equal masses/volumes; same continuous initial temperature sampled at moved centers. Quadrature changes are reported.'))
    for variant in ['grid','pair']:
        for ratio in [0.,.5,1.,1.1,1.24,1.26,2.]: pair(variant,ratio)
        for dt in [.01,.005]: pair(variant,1.,dt)
        pair(variant,1.,k=0)
        for n in [4,8,12,16]: slab(variant,n,4*n,dt=.01)
        for dt in [.04,.02]: slab(variant,8,32,dt=dt)
        slab(variant,8,32,dt=.01,jitter=True)
        if variant=='grid':
            for grid in [16,48]: slab(variant,8,grid,dt=.01)
            for n in [4,12]: slab(variant,n,32,dt=.01)
    prov=json.loads((R/'provenance.json').read_text());save(R/'unchanged.json',{p:sha(Path(p))==v for p,v in prov['live_hashes'].items()})
