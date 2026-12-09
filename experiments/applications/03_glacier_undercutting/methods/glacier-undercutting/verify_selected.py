from pathlib import Path
import hashlib,json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataio import read_states
R=Path(__file__).resolve().parent;P=json.loads((R/'protocol.json').read_text())
selected=json.loads((R/'selection.json').read_text()) if (R/'selection.json').exists() else {'warm':'filled-basin-warm','control':'filled-basin-control'}
names=[selected['warm'],selected['control']];cases=[next(c for c in P['cases'] if c['id']==name) for name in names]
def jl(p):return [json.loads(s) for s in p.read_text().splitlines()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
inputs=[Path(c['input']).read_text().splitlines() for c in cases]
h0=inputs[0][0].split();h1=inputs[1][0].split();assert h0[13]=='1000' and h1[13]=='0'
h0[13]=h1[13]='K';assert h0==h1 and inputs[0][1:]==inputs[1][1:]
summaries={};loaded={}
for c in cases:
    d=R/'runs'/c['id'];record=json.loads((d/'run.json').read_text())
    assert record['status']=='completed' and record['exit_code']==0, record['status']
    native=json.loads((d/'simulation.json').read_text());a,ph,t=read_states(d,c)
    assert len(a)==c['steps']//c['stride']+1 and abs(t[-1]-c['duration_s'])<1e-10 and np.isfinite(a).all() and np.isfinite(ph).all()
    assert native['steps']==c['steps'] and native['dt']==c['dt'] and native['particles']==c['particle_count']
    assert native['phase_density'] is False and native['particle_mass_unchanged'] is True
    assert native['initial_mass_kg']==native['final_mass_kg']
    assert sha(d/'input.txt')==c['input_sha256'] and sha(R/'snapshot/solver.exe')==P['solver_sha256']
    b=jl(d/'simulation.brittle.jsonl');mix=jl(d/'simulation.mixed.jsonl');heat=jl(d/'simulation.particle_heat.jsonl')
    ratios=dict(nonlinear=max(v['residual']/v['target'] for v in mix),contact=max(v['contact_residual'] for v in mix),thermal=max(abs(v['energy_residual_J'])/v['energy_target_J'] for v in heat))
    assert ratios['nonlinear']<=1 and ratios['contact']<=1e-8 and ratios['thermal']<=1
    radius=.5*np.cbrt(ph[0,:,1]);sides=c['side_bounds_m'];gaps=np.stack([a[:,:,1]-.25-radius,a[:,:,0]-.375-radius,.75-a[:,:,0]-radius,a[:,:,2]-sides[0]-radius,sides[1]-a[:,:,2]-radius])
    min_gap=float(gaps.min());assert min_gap>=-1e-8,min_gap
    ni=c['initial_ice_count'];energy=(a[:,:,24]*ph[:,:,0]).sum(axis=1)
    second=[(sorted(v['sizes'][1:],reverse=True)+[0,0])[1] for v in b]
    event=next((i for i,v in enumerate(b) if second[i]>=.05*ni),None)
    summary=dict(completed_time_s=float(t[-1]),frames=len(a),particle_count=c['particle_count'],initial_ice_particles=ni,
        final_solid_ice_particles=int((a[-1,:ni,25]==0).sum()),first_substantial_split_s=b[event]['time'] if event is not None else None,
        max_second_solid_component_particles=max(second),max_solid_components=max(v['solid_fragments'] for v in b),
        residual_checks=ratios,minimum_wall_gap_m=min_gap,thermal_energy_change_J=float(energy[-1]-energy[0]),
        mass_verification='Native successful completion includes exact per-particle initial/final mass check. MPM2 metadata is derived from input masses and constant reference volumes.',
        native_summary=native,input_sha256=sha(d/'input.txt'),output_sha256=sha(d/'simulation.bin'))
    if event is not None:
        previous=b[event-1];current=b[event]
        summary['split_component_sizes']=sorted(current['sizes'][1:],reverse=True)
        summary['split_new_tensile_bonds']=current['tension_broken']-previous['tension_broken']
        summary['split_new_melt_bonds']=current['melt_broken']-previous['melt_broken']
        summary['tensile_bonds_before_first_split']=previous['tension_broken']
        summary['first_split_interpretation']='The native cause counts identify the links lost at separation. Earlier tensile damage and later breakup are distinct from the final link losses at this event.'
    if c['id']==names[1]:
        assert np.array_equal(a[:,:,24],np.broadcast_to(a[0,:,24],a[:,:,24].shape))
        assert np.all(a[:,:ni,25]==0) and max(v['solid_fragments'] for v in b)==1
    summaries[c['id']]=summary;loaded[c['id']]=(a,ph,t,b,second)
warm=summaries[names[0]]
assert warm['first_substantial_split_s'] is not None
assert warm['split_new_tensile_bonds']+warm['split_new_melt_bonds']>0
membership=json.loads((R/'derived/component-membership.json').read_text());split=membership['first_verified_split'];assert split is not None
groups=split['components'];front=max((g for g in groups if g['size']>=.05*cases[0]['initial_ice_count']),key=lambda g:g['initial_centroid'][0]);front_ids=front['ids']
wa,wp,wt,wb,ws=loaded[names[0]];mass=wp[0,front_ids,0];centre=(wa[:,front_ids,:3]*mass[None,:,None]).sum(1)/mass.sum()
warm.update(front_piece_particles=len(front_ids),front_piece_initial_mass_kg=float(mass.sum()),front_piece_fraction_initial_ice=len(front_ids)/432,
    maximum_front_material_centroid_descent_m=float(centre[0,1]-centre[:,1].min()),
    final_front_material_centroid_descent_m=float(centre[0,1]-centre[-1,1]))
report_checks={p:sha(Path(p))==value for p,value in P['report_files_before'].items()};assert all(report_checks.values())
source_checks={p:sha(R/'snapshot/src'/p)==value for p,value in P['source_sha256'].items()};assert all(source_checks.values())
audit=dict(selected_cases=summaries,only_difference_in_matched_inputs='Conductivity 1000 versus 0.',
    author_approved_fixed_reference_volumes=P['author_approved_fixed_reference_volumes'],
    report_unchanged=report_checks,solver_snapshot_unchanged=True,all_checks_passed=True,
    scope='Executed scene demonstration; report not edited. Prior attempts and the stopped shallow-pool setup are retained.')
(R/'derived/verification.json').write_text(json.dumps(audit,indent=2))
fig,axes=plt.subplots(2,2,figsize=(11,7.5),dpi=170)
for name,color,label in [(names[0],'#d87531','Heating'),(names[1],'#267db3','No heat transfer')]:
    a,ph,t,b,second=loaded[name];derived=np.load(R/'derived'/(name+'.npz'))
    axes[0,0].plot(t,100*derived['undercut'],color=color,label=label,lw=2)
    axes[0,1].plot(t,100*(a[:,:432,25]==0).mean(1),color=color,label=label,lw=2)
    axes[1,0].plot([v['time'] for v in b],second,color=color,label=label,lw=2)
    m=ph[0,front_ids,0];y=(a[:,front_ids,1]*m[None,:]).sum(1)/m.sum()
    axes[1,1].plot(t,100*(y[0]-y),color=color,label=label,lw=2)
for ax,y in zip(axes.flat,['Reference undercut (cm)','Initial ice still solid (%)','Second-largest solid piece (particles)','Front material: downward motion (cm)']):
    ax.set(xlabel='Time (s)',ylabel=y);ax.axvline(warm['first_substantial_split_s'],color='#777',lw=1,ls='--');ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
axes[0,0].legend();fig.suptitle('Glacier undercutting: heating versus the matched control\nDashed line: first substantial solid separation',fontsize=13)
fig.tight_layout(rect=(0,.045,1,1))
fig.text(.5,.014,'Undercut uses initial ice coordinates; descent tracks the material in the first detached front piece.',ha='center',fontsize=9,color='#526476')
fig.savefig(R/'media/selected-response.png');plt.close(fig)
print(json.dumps({name:{k:v for k,v in summary.items() if k not in ['native_summary','input_sha256','output_sha256']} for name,summary in summaries.items()},indent=2))
