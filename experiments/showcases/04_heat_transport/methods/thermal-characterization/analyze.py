from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
rows=[];series={}
for d in sorted((R/'runs').iterdir()):
    m=json.loads((d/'run.json').read_text())
    row={k:m[k] for k in ['name','variant','kind','n','h','grid','dt','end','exit_code','wall_seconds']}
    if m['exit_code']!=0: rows.append(row);continue
    a=np.fromfile(d/'simulation.bin',dtype=np.float64).reshape(-1,m['n'],26)
    times=np.array([0]+list(range(m['stride'],m['steps']+1,m['stride']))+([] if m['steps']%m['stride']==0 else [m['steps']]))*m['dt']
    assert len(times)==len(a)
    T=m['tm']+a[:,:,24]/m['cp']; x=a[0,:,:3]; initial=T[0]; final=T[-1]
    energy=m['mass']*a[:,:,24].sum(axis=1);scale=m['mass']*m['cp']*np.abs(initial-initial.mean()).sum()
    row.update(energy_drift_max_J=float(np.max(np.abs(energy-energy[0]))),energy_drift_relative=float(np.max(np.abs(energy-energy[0]))/scale),max_position_change_m=float(np.max(np.abs(a[:,:,:3]-x))),phase_changes=int(np.count_nonzero(a[:,:,25])),min_K=float(T.min()),max_K=float(T.max()),initial_mean_K=float(initial.mean()),final_mean_K=float(final.mean()))
    native=json.loads((d/'simulation.json').read_text());row['device']=native.get('device');row['native_mass_change']=native['final_mass_kg']-native['initial_mass_kg'];row['native_particle_mass_unchanged']=native['particle_mass_unchanged']
    log=d/('simulation.particle_heat.jsonl' if m['variant']=='pair' else 'simulation.thermal.jsonl')
    logs=[json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
    row['max_solver_ratio']=max((v.get('energy_residual_J',v.get('residual',0))/v.get('energy_target_J',v.get('target',1)) for v in logs),default=None)
    row['final_thermal_residual']=native.get('thermal_residual')
    row['final_thermal_target']=native.get('thermal_target')
    if m['kind']=='pair':
        ratio=m['extra']['ratio'];h=m['h'];g=m['k']*h*h/max(ratio*h,.1*h)*max(0,min(1,(1.25-ratio)/.25))
        exact=10*np.exp(-2*g/(m['mass']*m['cp'])*times)
        row.update(ratio=ratio,k=m['k'],final_difference_K=float(final[1]-final[0]),conductance_W_K=g)
        if m['variant']=='pair':
            row['max_difference_error_K']=float(np.max(np.abs(T[:,1]-T[:,0]-exact)))
            # Independent recurrence oracle for this two-body explicit update.
            sub=max(1,int(np.ceil(m['dt']/(.45*m['mass']*m['cp']/g)))) if g else 1
            oracle=10*(1-2*g*m['dt']/sub/(m['mass']*m['cp']))**(np.rint(times/m['dt']).astype(int)*sub)
            row['max_discrete_oracle_error_K']=float(np.max(np.abs(T[:,1]-T[:,0]-oracle)))
        series[m['name']]=(times,T[:,1]-T[:,0],exact)
    else:
        L=m['extra']['L'];c=np.cos(np.pi*(x[:,0]-m['extra']['origin'][0])/L);rate=m['k']/(m['rho']*m['cp'])*(np.pi/L)**2
        exact=260+5*np.exp(-rate*times[:,None])*c
        err=T-exact
        amplitude=(T-260)@c/(c@c)
        row.update(final_rms_error_K=float(np.sqrt(np.mean(err[-1]**2))),final_max_error_K=float(np.max(np.abs(err[-1]))),max_rms_error_K=float(np.sqrt(np.mean(err**2,axis=1)).max()),final_mode_amplitude_K=float(amplitude[-1]),exact_final_amplitude_K=float(5*np.exp(-rate*times[-1])),initial_quadrature_mean_offset_K=float(initial.mean()-260),jitter=m['extra']['jitter'])
        if m['variant']=='pair' and not m['extra']['jitter']:
            # Neumann finite-volume cosine eigenmode of regular axial particle links.
            discrete_rate=4*m['k']/(m['rho']*m['cp']*m['h']**2)*np.sin(np.pi/(2*round(L/m['h'])))**2
            substeps=np.array([v['substeps'] for v in logs]);amp=5.
            for sub in substeps:amp*= (1-discrete_rate*m['dt']/sub)**sub
            row['discrete_oracle_final_max_error_K']=float(np.max(np.abs(final-(260+amp*c))))
        series[m['name']]=(times,amplitude,5*np.exp(-rate*times))
    rows.append(row)
(R/'results.json').write_text(json.dumps(rows,indent=2))
keys=sorted(set().union(*(r.keys() for r in rows)))
with (R/'results.csv').open('w',newline='') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for variant in ['grid','pair']:
    name=f'1A-{variant}-r1-dt0.02-k100';t,v,exact=series[name];axs[0,0].plot(t,v,label=variant)
axs[0,0].plot(t,exact,'k--',label='pair ODE');axs[0,0].set(title='1A: particle spacing h',xlabel='Time (s)',ylabel='Temperature difference (K)');axs[0,0].legend()
for variant in ['grid','pair']:
    rr=sorted([r for r in rows if r['kind']=='pair' and r['variant']==variant and r['dt']==.02 and r.get('k')==100],key=lambda r:r['ratio'])
    axs[0,1].plot([r['ratio'] for r in rr],[r['final_difference_K'] for r in rr],'o-',label=variant)
axs[0,1].set(title='1A: interaction range at 2 s',xlabel='Separation / particle spacing',ylabel='Temperature difference (K)');axs[0,1].legend()
for variant in ['grid','pair']:
    rr=sorted([r for r in rows if r['kind']=='slab' and r['variant']==variant and r['dt']==.01 and not r.get('jitter') and r['grid']==round(1/r['h'])],key=lambda r:r['n'])
    axs[1,0].plot([.25/r['h'] for r in rr],[r['final_rms_error_K'] for r in rr],'o-',label=variant)
    for j,style in [(0,'-'),(1,'--')]:
        t,v,exact=series[f'1B-{variant}-n8-g32-dt0.01-j{j}'];axs[1,1].plot(t,v,style,label=f'{variant}, '+('perturbed' if j else 'regular'))
axs[1,0].set(title='1B: joint spatial refinement',xlabel='Particles along slab',ylabel='Final RMS temperature error (K)');axs[1,0].legend()
axs[1,1].plot(t,exact,'k:',label='continuum');axs[1,1].set(title='1B: cosine-mode decay',xlabel='Time (s)',ylabel='Mode amplitude (K)');axs[1,1].legend(fontsize=8)
fig.savefig(R/'results.png',dpi=180)
for r in rows:
    print(r['name'], 'dT='+str(round(r.get('final_difference_K',0),6)) if r['kind']=='pair' else 'RMS='+str(round(r.get('final_rms_error_K',0),6)), 'energy='+str(r.get('energy_drift_max_J')))
