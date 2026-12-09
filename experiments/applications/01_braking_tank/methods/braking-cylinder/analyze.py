"""Measurements from every saved state, with an independent geometry check."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parent
P=json.loads((R/'protocol.json').read_text())

def load(name):
    p=R/'runs'/name
    status=dict(line.split('=',1) for line in p.with_suffix('.status.txt').read_text().splitlines())
    meta=np.loadtxt(p.with_suffix('.frames.csv'),delimiter=',',skiprows=1,ndmin=2)
    raw=np.memmap(p.with_suffix('.bin'),dtype='<f8',mode='r')
    assert raw.size==len(meta)*int(status['particles'])*38
    return raw.reshape(len(meta),int(status['particles']),38),meta[:,1],status

def gap(x,volume,variant):
    # Independent evaluation of all 64 planes; no polar-index shortcut.
    angle=np.arange(64)*2*np.pi/64
    support=np.max((x[:,1,None]-.4375)*np.cos(angle)+(x[:,2,None]-.5)*np.sin(angle),axis=1)
    radius=.5*np.cbrt(volume)
    d=np.minimum(.1875-support,np.minimum(x[:,0]-.1875,.8125-x[:,0]))
    if variant:
        for centre in (.390625,.609375):
            ring=np.maximum.reduce([support-.1875,.0625-support,abs(x[:,0]-centre)-.015625])
            d=np.minimum(d,ring)
    return d-radius

def analyze(c):
    name=c.get('run_id',c['id']);a,t,status=load(name);mass=a[0,:,33];m0=float(mass.sum());rows=[]
    for f,time in zip(a,t):
        x=f[:,:3];v=f[:,3:6];m=f[:,33];h=np.cbrt(f[:,34]);com=np.average(x,axis=0,weights=m)
        J=np.linalg.det(f[:,6:15].reshape(-1,3,3)) * np.linalg.det(f[:,15:24].reshape(-1,3,3))
        r=dict(time_s=float(time),mass_kg=float(m.sum()),com_x_m=float(com[0]),com_y_m=float(com[1]),com_z_m=float(com[2]),
            kinetic_J=float(.5*np.sum(m*np.sum(v*v,axis=1))),axial_rms_m_s=float(np.sqrt(np.average(v[:,0]**2,weights=m))),
            max_speed_m_s=float(np.linalg.norm(v,axis=1).max()),minimum_footprint_gap_m=float(gap(x,f[:,34],c['variant']).min()),
            stored_volume_ratio=float(np.sum(f[:,34]*J)/np.sum(f[:,34])),minimum_detF=float(J.min()))
        for label,mask in [('left',x[:,0]<.1875+.625*.15),('right',x[:,0]>.8125-.625*.15)]:
            r[label+'_height_m']=float(np.quantile(x[mask,1]+h[mask]/2,.95)-.25) if mask.any() else None
        r['end_height_difference_m']=r['right_height_m']-r['left_height_m'] if r['left_height_m'] is not None and r['right_height_m'] is not None else None
        rows.append(r)
    with (R/'derived'/f'{name}.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    def metrics(mask):
        selected=[r for r,keep in zip(rows,mask) if keep];u=t[mask]
        if not selected:return None
        ke=np.array([r['kinetic_J'] for r in selected])
        return dict(window_s=[float(u[0]),float(u[-1])],com_x_excursion_m=float(np.ptp([r['com_x_m'] for r in selected])),
            mean_kinetic_J=float(np.trapezoid(ke,u)/(u[-1]-u[0])) if len(u)>1 else float(ke[0]),
            max_end_height_difference_m=max(abs(r['end_height_difference_m']) for r in selected if r['end_height_difference_m'] is not None),
            max_axial_rms_m_s=max(r['axial_rms_m_s'] for r in selected))
    result=dict(case=name,complete=status['completed_steps']==status['requested_steps'] and not status['error'],status=status,
        frames=len(t),final_time_s=float(t[-1]),particles=len(mass),mass_kg=m0,reference_volume_m3=float(a[0,:,34].sum()),
        initial_top_reference_envelope_m=float(np.max(a[0,:,1]+.5*np.cbrt(a[0,:,34]))-.25),
        initial_top_particle_y_m=float(a[0,:,1].max()),initial_com_m=np.average(a[0,:,:3],axis=0,weights=mass).tolist(),
        particle_mass_values_kg=np.unique(mass).tolist(),finite=bool(np.isfinite(a).all()),mass_exact=bool((a[:,:,33]==mass).all()),
        all_liquid=bool((a[:,:,35]==1).all()),enthalpy_unchanged=bool((a[:,:,36]==3000).all()),
        min_footprint_gap_m=min(r['minimum_footprint_gap_m'] for r in rows),min_detF=min(r['minimum_detF'] for r in rows),
        stored_volume_ratio_range=[min(r['stored_volume_ratio'] for r in rows),max(r['stored_volume_ratio'] for r in rows)],
        before_braking=metrics(t<=.4+1e-12),after_braking=metrics(t>=.9-1e-12),final=rows[-1])
    return result,rows

def main():
    results=[];all_rows={}
    for c in P['cases']:
        if not (R/'runs'/f'{c.get("run_id",c["id"])}.status.txt').exists():continue
        result,rows=analyze(c);results.append(result);all_rows[c['id']]=rows
        print(json.dumps(result,indent=2),flush=True)
    out=dict(cases=results)
    if len(results)==2 and all(r['complete'] for r in results):
        out['equal_mass']=abs(results[0]['mass_kg']-results[1]['mass_kg'])<1e-10
        out['reductions_percent']={key:100*(1-results[1]['after_braking'][key]/results[0]['after_braking'][key]) for key in ('com_x_excursion_m','mean_kinetic_J','max_end_height_difference_m','max_axial_rms_m_s')}
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    out['report_sources_unchanged']=all(sha(Path(p))==s for p,s in P['protected_hashes'].items())
    out['baseline_sources_unchanged']=all(sha(R.parent/'application-showcase'/p)==s for p,s in P['baseline_hashes'].items())
    for r in results:
        assert r['finite'] and r['mass_exact'] and r['all_liquid'] and r['enthalpy_unchanged'] and r['min_detF']>0
        assert r['min_footprint_gap_m']>=-1.01e-8,r
    (R/'derived/results.json').write_text(json.dumps(out,indent=2))
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    colors=['#1762a4','#d47a21'];labels=['No baffles','Two perforated disks']
    for (name,rows),color,label in zip(all_rows.items(),colors,labels):
        t=np.array([r['time_s'] for r in rows]);x0=rows[0]['com_x_m']
        for ax,key,scale,offset in [(axs[0,0],'com_x_m',100,x0),(axs[0,1],'kinetic_J',1,0),(axs[1,0],'end_height_difference_m',100,0),(axs[1,1],'axial_rms_m_s',1,0)]:
            values=np.array([r[key] if r[key] is not None else np.nan for r in rows]);ax.plot(t,(values-offset)*scale,color=color,label=label,lw=2)
    for ax,ylabel in zip(axs.flat,['Liquid centre-of-mass shift (cm)','Total kinetic energy (J)','Right − left height proxy (cm)','Axial RMS speed (m/s)']):
        ax.axvspan(.4,.9,color='#dde4ea',alpha=.7,label='Braking pulse');ax.axvline(.9,color='#778899',ls=':',lw=1)
        ax.set(xlabel='Simulation time (s)',ylabel=ylabel,xlim=(0,3));ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=9);fig.suptitle('Cylindrical tank braking: equal liquid mass\nMeasurements from saved particles; illustrative model',fontsize=14)
    fig.savefig(R/'media/comparison-metrics.png',dpi=160);plt.close(fig)
    print('Comparison:',json.dumps({k:v for k,v in out.items() if k!='cases'},indent=2))

if __name__=='__main__':main()
