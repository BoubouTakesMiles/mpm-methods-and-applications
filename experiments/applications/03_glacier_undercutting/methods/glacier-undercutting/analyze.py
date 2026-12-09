from pathlib import Path
import json, hashlib, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from dataio import read_states

R=Path(__file__).resolve().parent
P=json.loads((R/'protocol.json').read_text())
parser=argparse.ArgumentParser();parser.add_argument('--cases',nargs='*');args=parser.parse_args()
def lines(path):
    result=[]
    if path.exists():
        for s in path.read_text().splitlines():
            try: result.append(json.loads(s))
            except json.JSONDecodeError: pass
    return result
def load(case):
    d=R/'runs'/case['id'];n=case['particle_count'];ni=case['initial_ice_count']
    if not (d/'simulation.bin').exists():return None
    a,ph,t=read_states(d,case)
    return d,a,ph,t,ni
def panel(ax, a, ni, title, initial):
    ids=np.arange(len(a));layer=np.abs(initial[:,2]-11/24)<1/48+1e-9
    for mask,col,label,size in [(layer&(ids>=ni),'#69b7d4','Water',17),
        (layer&(ids<ni)&(a[:,25]==1),'#ef9754','Melted ice',22),
        (layer&(ids<ni)&(a[:,25]==0),'#224b77','Solid ice',26)]:
        ax.scatter(a[mask,0],a[mask,1],c=col,s=size,edgecolors='none',label=label)
    ax.add_patch(Rectangle((.375,.19),.125,.06,color='#8b9199'))
    ax.axhline(.25,color='#8b9199',lw=1.4)
    ax.plot([.375,.375],[.25,.66],color='#8b9199',lw=1.5)
    ax.plot([.75,.75],[.25,.66],color='#8b9199',lw=1.2)
    ax.plot([.5,.5],[.25,.625],color='#697684',ls=':',lw=1)
    ax.axhline(11/24,color='#75a9c4',ls='--',lw=.8)
    ax.set(xlim=(.35,.77),ylim=(.22,.66),xlabel='x (m)',ylabel='y (m)',title=title)
    ax.set_aspect('equal');ax.spines[['top','right']].set_visible(False)

results={};loaded={}
for c in P['cases']:
    if c.get('diagnostic') or (args.cases and c['id'] not in args.cases):continue
    item=load(c)
    if item is None:continue
    d,a,ph,t,ni=item
    rec=json.loads((d/'run.json').read_text());b=lines(d/'simulation.brittle.jsonl')
    mixed=lines(d/'simulation.mixed.jsonl');heat=lines(d/'simulation.particle_heat.jsonl');perf=lines(d/'simulation.performance.jsonl')
    initial=a[0];h=P['spacing_m'];fronts=[]
    for f in a:
        rows=[]
        for j in range(18):
            depths=[]
            for z in range(4):
                idx=np.array([i*72+j*4+z for i in range(6)])
                solid=idx[f[idx,25]==0]
                depths.append(.5-(float(initial[solid,0].max())+h/2 if len(solid) else .375))
            rows.append(np.median(depths))
        fronts.append(rows)
    fronts=np.array(fronts);under=np.median(fronts[:,1:9],axis=1)-np.median(fronts[:,12:18],axis=1)
    def sizes(row):return sorted(row['sizes'][1:] if row['liquid_particles'] else row['sizes'],reverse=True)
    second=[(sizes(row)+[0,0])[1] for row in b]
    substantial=next((row for row in b if len(sizes(row))>1 and sizes(row)[1]>=.05*ni),None)
    energy=(ph[:,:,0]*a[:,:,24]).sum(axis=1)
    stdout=(d/'stdout.txt').read_text().splitlines()
    results[c['id']]=dict(status=rec['status'],exit_code=rec.get('exit_code'),wall_seconds=rec.get('wall_seconds'),
        saved_time_s=float(t[-1]),completed_time_s=perf[-1]['completed_time'] if perf else 0,
        finite=bool(np.isfinite(a).all() and np.isfinite(ph).all()),mass_unchanged=bool(np.all(ph[:,:,0]==ph[0,:,0])),
        initial_ice_particles=ni,final_solid_ice_particles=int((a[-1,:ni,25]==0).sum()),
        final_melted_ice_particles=int((a[-1,:ni,25]==1).sum()),
        first_tensile_bond_loss_s=next((r['time'] for r in b if r['tension_broken']),None),
        first_melt_bond_loss_s=next((r['time'] for r in b if r['melt_broken']),None),
        first_two_substantial_solid_components=substantial,max_second_component_particles=max(second,default=0),
        final_component_sizes=sizes(b[-1]) if b else [],last_bond_record=b[-1] if b else None,
        maximum_undercut_m=float(under.max()),final_undercut_m=float(under[-1]),
        max_nonlinear_residual_ratio=max((r['residual']/r['target'] for r in mixed),default=0),
        max_contact_residual=max((r['contact_residual'] for r in mixed),default=0),
        max_heat_energy_residual_ratio=max((abs(r['energy_residual_J'])/r['energy_target_J'] for r in heat),default=0),
        thermal_energy_change_J=float(energy[-1]-energy[0]),stdout_tail=stdout[-2:])
    np.savez(R/'derived'/(c['id']+'.npz'),time=t,fronts=fronts,undercut=under,
        solid_mass=(ph[:,:ni,0]*(a[:,:ni,25]==0)).sum(axis=1),
        brittle_time=np.array([r['time'] for r in b]),second_component=np.array(second),
        tensile_bonds=np.array([r['tension_broken'] for r in b]),melt_bonds=np.array([r['melt_broken'] for r in b]))
    loaded[c['id']]=(c,a,t,ni,b,under,second)
    fig,ax=plt.subplots(figsize=(6,5.6),dpi=150)
    panel(ax,a[-1],ni,f"{c['id']} | {t[-1]:.3f} s",a[0])
    ax.legend(loc='upper right',fontsize=9);fig.tight_layout();fig.savefig(R/'media'/(c['id']+'-latest.png'));plt.close(fig)
(R/'derived/results.json').write_text(json.dumps(results,indent=2))
fig,axes=plt.subplots(2,2,figsize=(11,7.5),dpi=150)
for name,(c,a,t,ni,b,under,second) in loaded.items():
    label=name.replace('-',' ')
    axes[0,0].plot(t,100*under,label=label)
    axes[0,1].plot(t,100*(a[:,:ni,25]==0).mean(axis=1),label=label)
    axes[1,0].plot([r['time'] for r in b],second,label=label)
    axes[1,1].plot([r['time'] for r in b],[r['tension_broken'] for r in b],label=label)
for ax,y in zip(axes.flat,['Reference undercut (cm)','Original ice still solid (%)','Second-largest solid group (particles)','Cumulative tensile bond losses']):
    ax.set(xlabel='Time (s)',ylabel=y);ax.grid(alpha=.22);ax.spines[['top','right']].set_visible(False)
axes[0,0].legend(fontsize=8);fig.suptitle('Glacier scene: saved simulation measurements');fig.tight_layout();fig.savefig(R/'media/response.png');plt.close(fig)
print(json.dumps(results,indent=2))
