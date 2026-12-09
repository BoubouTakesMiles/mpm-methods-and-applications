from pathlib import Path
import json,hashlib,sys
import numpy as np
import scipy
from scipy.interpolate import BSpline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'derived';OUT.mkdir(exist_ok=True)
protocol=json.loads((ROOT/'protocol.json').read_text());n=protocol['grid_n'];h=1/n
basis=BSpline.basis_element([-2,-1,0,1,2],extrapolate=False)
def weights(x):return np.nan_to_num(basis(x))
def particles(case,step):return np.loadtxt(ROOT/'runs'/f'{case["id"]}-p{step}.csv',delimiter=',',skiprows=1)
def binary(case,name):return np.fromfile(ROOT/'runs'/f'{case["id"]}-{name}.bin',dtype='<f8')
def stats(p,center,apic):
    x=p[:,:3]-center;v=p[:,3:6];m=p[:,6];C=p[:,8:].reshape(-1,3,3)
    orbital=np.sum(m[:,None]*np.cross(x,v),axis=0)
    affine=h*h/3*np.sum(m[:,None]*np.stack([C[:,2,1]-C[:,1,2],C[:,0,2]-C[:,2,0],C[:,1,0]-C[:,0,1]],axis=1),axis=0)
    return dict(momentum=np.sum(m[:,None]*v,axis=0).tolist(),orbital_angular_momentum=orbital.tolist(),represented_angular_momentum=(orbital+(affine if apic else 0)).tolist(),particle_kinetic_energy=float(.5*np.sum(m[:,None]*v*v)))
results=[]
for case in protocol['cases']:
    p0=particles(case,0);m=p0[:,6];mass=m.sum();center=np.sum(m[:,None]*p0[:,:3],axis=0)/mass
    cm=binary(case,'cell-mass').reshape(n,n,n);fm=binary(case,'face-mass').reshape(n+1,n+1,n+1,3)
    coords=(np.indices((n,n,n)).transpose(1,2,3,0)+.5)*h
    result=dict(case=case,particle_mass=float(mass),cell_mass_error=float(cm.sum()-mass),face_mass_error=(fm.sum(axis=(0,1,2))-mass).tolist(),grid_com_error_m=(np.sum(cm[...,None]*coords,axis=(0,1,2))/cm.sum()-center).tolist(),**json.loads((ROOT/'runs'/f'{case["id"]}-stencil.json').read_text()))
    # Independent SciPy spline evaluation, tensor-product midpoint quadrature.
    axis=(np.arange(n)+.5)*h;wx=weights((p0[:,0,None]-axis)/h);wy=weights((p0[:,1,None]-axis)/h);wz=weights((p0[:,2,None]-axis)/h)
    ref=np.einsum('p,pi,pj,pk->ijk',m,wx,wy,wz,optimize=True)
    result['max_mass_deposition_oracle_error_kg']=float(abs(cm-ref).max())
    if case['family']=='representation':
        lo=.4375+case['shift']*h;hi=lo+.125
        integrals=np.array([basis.integrate(max(-2,(lo-a)/h),min(2,(hi-a)/h)) if (lo-a)/h<2 and (hi-a)/h>-2 else 0 for a in axis])
        exact=1000*np.einsum('i,j,k->ijk',integrals,integrals,integrals)
        density=cm/h**3; support=(density>0)|(exact>0)
        result.update(density_rms_vs_continuous_spline_box=float(np.sqrt(np.mean((density[support]-exact[support])**2))),density_max=float(density.max()),occupied_cell_count=int((cm>0).sum()),occupied_cell_center_min=coords[cm>0].min(axis=0).tolist(),occupied_cell_center_max=coords[cm>0].max(axis=0).tolist(),stationary_max_speed=float(abs(particles(case,1)[:,3:6]).max()))
        fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained');sl=np.argmin(abs(axis-center[2]));pz=np.unique(p0[:,2]);plane=p0[p0[:,2]==pz[np.argmin(abs(pz-center[2]))]]
        axs[0].scatter(plane[:,0],plane[:,1],s=20,color='black');axs[0].set_title(f'Particle plane: {len(p0)} particles total')
        for a in axis:axs[0].axvline(a,color='.85',lw=.5);axs[0].axhline(a,color='.85',lw=.5)
        im=axs[1].imshow(density[:,:,sl].T,origin='lower',extent=[0,1,0,1],vmin=0,vmax=1050,cmap='viridis');fig.colorbar(im,ax=axs[1],label='Deposited density (kg/m³)');axs[1].set_title(f'Cell-centered density at z={axis[sl]:.4f} m')
        for ax in axs:ax.set(xlim=(lo-2*h,hi+2*h),ylim=(lo-2*h,hi+2*h),xlabel='x (m)',ylabel='y (m)',aspect='equal')
        fig.suptitle(f'Stationary block | {case["nx"]}³ samples | shift {case["shift"]}h');fig.savefig(OUT/f'{case["id"]}.png',dpi=150);plt.close(fig)
    else:
        apic=case['mode']=='APIC';initial=stats(p0,center,apic);result['initial']=initial;result['steps']={}
        for step in (1,10,100):
            p=particles(case,step);s=stats(p,center,apic)
            s['velocity_rms_error']=float(np.sqrt(np.sum(m[:,None]*(p[:,3:6]-p0[:,3:6])**2)/mass))
            s['relative_velocity_rms_error']=s['velocity_rms_error']/np.sqrt(2*initial['particle_kinetic_energy']/mass)
            s['particle_energy_ratio']=s['particle_kinetic_energy']/initial['particle_kinetic_energy']
            s['linear_momentum_error_norm']=float(np.linalg.norm(np.array(s['momentum'])-initial['momentum']))
            s['represented_angular_momentum_error_norm']=float(np.linalg.norm(np.array(s['represented_angular_momentum'])-initial['represented_angular_momentum']))
            s['max_position_change']=float(abs(p[:,:3]-p0[:,:3]).max());result['steps'][str(step)]=s
        fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained');pz=np.unique(p0[:,2]);mask=p0[:,2]==pz[3]
        for ax,step in zip(axs,(0,1,100)):
            p=particles(case,step);q=ax.quiver(p[mask,0],p[mask,1],p[mask,3],p[mask,4],angles='xy',scale_units='xy',scale=4,color='tab:blue');ax.scatter(p[mask,0],p[mask,1],s=7,color='black');ax.set(title=f'{step} transfer cycles',aspect='equal',xlim=(.4,.625),ylim=(.4,.625),xlabel='x (m)',ylabel='y (m)');ax.quiverkey(q,.6,.07,.1,'0.1 m/s',labelpos='E')
        fig.suptitle(f'{case["field"].title()} | {case["mode"]} | fixed positions; arrows use one scale');fig.savefig(OUT/f'{case["id"]}.png',dpi=150);plt.close(fig)
    results.append(result)
(OUT/'results.json').write_text(json.dumps(results,indent=2))
# Comparison assembled from the individually saved experiment states.
fig,axs=plt.subplots(2,3,figsize=(12,7),layout='constrained')
for col,field in enumerate(('translation','rotation','shear')):
    for r in results:
        c=r['case']
        if c['family']!='transfer' or c['field']!=field:continue
        axs[0,col].plot([0,1,10,100],[1]+[r['steps'][str(s)]['particle_energy_ratio'] for s in (1,10,100)],'o-',label=c['mode'])
        axs[1,col].plot([0,1,10,100],[0]+[r['steps'][str(s)]['relative_velocity_rms_error'] for s in (1,10,100)],'o-')
    axs[0,col].set(title=field,ylim=(-.03,1.03));axs[1,col].set(xlabel='Transfer cycles',ylim=(-.03,1.03))
    for ax in axs[:,col]:ax.grid(alpha=.25)
axs[0,0].set_ylabel('Particle kinetic energy / initial');axs[1,0].set_ylabel('Relative velocity RMS error');axs[0,2].legend();fig.savefig(OUT/'transfer-comparison.png',dpi=160);plt.close(fig)
(OUT/'analysis-provenance.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),density_reference='Analytic integral of the cubic B-spline over the uniform box; RMS on union of nonzero supports; not sharp-interface density error',angular_definition='sum m r cross v; APIC adds m*h²/3*(C21-C12,C02-C20,C10-C01)',image_source='Unmodified raw particle CSV and cell-mass binaries',line_plot='Lines connect saved cycles 0,1,10,100; unsaved cycles not measured'),indent=2))
for r in results:
    print(r['case']['id'],r.get('density_rms_vs_continuous_spline_box',r.get('steps',{}).get('100',{}).get('particle_energy_ratio')))
