from pathlib import Path
import sys,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
family,*names=sys.argv[1:];p=R/family;summary={};snapshots={}
fig,ax=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
for name in names:
    label_name=name.replace('-fine','').replace('-rigid','').replace('-slab','').replace('-load300','').replace('-',' ')
    d=p/'runs'/name;rec=json.loads((d/'run.json').read_text());q=np.loadtxt(p/'inputs'/f'{rec["case"]}.particles.txt',ndmin=2)
    frames=np.loadtxt(d/'simulation.frames.csv',delimiter=',',skiprows=1,ndmin=2)
    size=(d/'simulation.bin').stat().st_size//(q.shape[0]*38*8)
    state=np.memmap(d/'simulation.bin',dtype='<f8',mode='r',shape=(size,q.shape[0],38))
    dat=np.genfromtxt(d/'simulation.steps.csv',delimiter=',',names=True)
    dat=np.atleast_1d(dat);t=dat['time'];last=state[-1];F=last[:,6:15].reshape(-1,3,3)@last[:,15:24].reshape(-1,3,3)
    result=dict(saved_end_s=float(frames[-1,1]),steps_end_s=float(t[-1]),saved_frames=int(size),particles=q.shape[0],finite=bool(np.isfinite(state).all()),mass_initial_kg=float(q[:,4].sum()),mass_final_kg=float(last[:,33].sum()),reference_volume_m3=float(last[:,34].sum()),represented_volume_m3=float((last[:,34]*np.linalg.det(F)).sum()),minimum_det_F=float(np.linalg.det(F).min()))
    if family=='bridge-supports':
        hit=np.flatnonzero(dat['broken_links']>0);deck=q[:,5]==0
        result.update(deck_drop_m=float(np.average(q[deck,1]-last[deck,1],weights=q[deck,4])),max_support_lateral_m=float(dat['support_max_lateral_m'].max()),broken_links=int(dat['broken_links'][-1]),regions=int(dat['regions'][-1]),first_broken_link_s=float(t[hit[0]]) if len(hit) else None,force_at_first_broken_link_N=float(dat['applied_force_N'][hit[0]]) if len(hit) else None)
        if (d/'simulation.labels.bin').exists():
            labels=np.memmap(d/'simulation.labels.bin',dtype='<i4',mode='r').reshape(-1,q.shape[0]);result['deck_components_final']=int(len(np.unique(labels[-1,deck])))
            result['deck_components_max']=int(max(len(np.unique(v[deck])) for v in labels))
            support=~deck;separated_mass=[];largest_fragment_mass=[];largest_fragment_count=[];connected_lateral=[]
            for frame_index,lab in enumerate(labels):
                apart=support & ~np.isin(lab,np.unique(lab[deck]))
                connected=support & ~apart
                offset=state[frame_index,connected][:,[0,2]]-q[connected][:,[0,2]]
                connected_lateral.append(float(np.linalg.norm(offset,axis=1).max()) if len(offset) else 0.0)
                separated_mass.append(float(q[apart,4].sum()))
                ids,counts=np.unique(lab[apart],return_counts=True)
                largest_fragment_count.append(int(counts.max()) if len(counts) else 0)
                largest_fragment_mass.append(max((float(q[apart & (lab==v),4].sum()) for v in ids),default=0.0))
            result.update(support_mass_kg=float(q[support,4].sum()),support_mass_separated_from_deck_final_kg=separated_mass[-1],support_mass_separated_from_deck_max_kg=max(separated_mass),largest_separate_support_fragment_final_kg=largest_fragment_mass[-1],largest_separate_support_fragment_max_kg=max(largest_fragment_mass),largest_separate_support_fragment_final_particles=largest_fragment_count[-1])
            result.update(deck_connected_support_lateral_final_m=connected_lateral[-1],deck_connected_support_lateral_max_saved_m=max(connected_lateral))
            separated=np.flatnonzero(np.array(separated_mass)>0)
            result['first_saved_support_fragment_s']=float(frames[separated[0],1]) if len(separated) else None
            fixed=q[:,6]>0;connected=[]
            for lab in labels:connected.append(int(np.isin(lab[fixed],np.unique(lab[deck])).sum()))
            result['fixed_particles_connected_to_deck_final']=connected[-1];result['fixed_particles_total']=int(fixed.sum())
            detach=np.flatnonzero(np.array(connected)<fixed.sum());result['first_saved_foundation_disconnection_s']=float(frames[detach[0],1]) if len(detach) else None
        if (d/'simulation.links.csv').exists():
            links=np.genfromtxt(d/'simulation.links.csv',delimiter=',',names=True);protected=links['unbreakable']>0
            result['deck_protected_link_count']=int(protected.sum());result['broken_deck_internal_links']=int(links['broken'][protected].sum())
        ax[0,0].plot(t,dat['applied_force_N'],label=label_name);ax[0,1].plot(t,100*(np.average(q[deck,1],weights=q[deck,4])-dat['deck_com_y']),label=label_name)
        ax[1,0].plot(t,100*dat['support_max_lateral_m'],label=label_name);ax[1,1].plot(t,dat['broken_links'],label=label_name)
        labels_axes=[('Extra vertical load (N)','Time (s)'),('Deck centre drop (cm)','Time (s)'),('Largest support-point lateral movement (cm)\nIncludes detached fragments','Time (s)'),('Broken support/interface links','Time (s)')]
    else:
        frac=np.clip(last[:,36]/2000,0,1);mass=last[:,33];rim=.40625
        result.update(max_liquid_fraction=float(dat['liquid_fraction'].max()),final_liquid_fraction=float(np.average(frac,weights=mass)),final_liquid_phase_fraction=float(np.average(last[:,35],weights=mass)),final_above_rim_centre_mass_fraction=float(np.average(last[:,1]>rim,weights=mass)),max_y_m=float(last[:,1].max()),min_y_m=float(last[:,1].min()),final_kinetic_J=float(dat['kinetic_J'][-1]))
        ax[0,0].plot(t,dat['liquid_fraction']*100,label=name);ax[0,1].plot(t,dat['mean_temperature_K'],label=name)
        ax[1,0].plot(t,dat['above_rim_mass_fraction']*100,label=name);ax[1,1].plot(t,dat['kinetic_J'],label=name)
        labels_axes=[('Liquid fraction from enthalpy (%)','Time (s)'),('Mean temperature (K)','Time (s)'),('Mass with centre above rim (%)','Time (s)'),('Particle kinetic energy (J)','Time (s)')]
    summary[name]=result
    if family=='bridge-supports':snapshots[name]=(q,frames,state,dat,labels)
for a,(ylabel,xlabel) in zip(ax.flat,labels_axes):
    a.set(xlabel=xlabel,ylabel=ylabel);a.grid(alpha=.22);a.legend(fontsize=8)
    if family=='melt-channel':
        a.axvline(.8,color='#777777',lw=.8,ls=':');a.axvline(1.2,color='#777777',lw=.8,ls=':')
    else:
        a.axvline(.4,color='#777777',lw=.8,ls=':');a.axvline(1.4,color='#777777',lw=.8,ls=':')
title='Bridge support comparison' if family=='bridge-supports' else 'V-channel melting, movement and cooling'
if family=='bridge-supports':
    notes=[]
    for name in names:
        file=p/'runs'/name/'simulation.status.txt'
        if file.exists():
            status=dict(line.split('=',1) for line in file.read_text().splitlines())
            display=name.replace('-load300','').replace('-',' ').capitalize()
            notes.append(f'{display}: {"stopped" if status["error"] else "completed"} at {summary[name]["steps_end_s"]:.3f} s')
    if notes:title+='\n'+' | '.join(notes)
fig.suptitle(title,fontsize=14)
label='__'.join(names);fig.savefig(p/'media'/f'{label}-plots.png',dpi=160);plt.close(fig)
(p/'derived'/f'{label}-summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if family=='bridge-supports' and len(names)>1:
    shared=set(np.round(snapshots[names[0]][1][:,1],12))
    for name in names[1:]:shared.intersection_update(np.round(snapshots[name][1][:,1],12))
    common_time=max(shared);matched={'time_s':float(common_time),'cases':{}}
    for name,(q,frames,state,dat,labs) in snapshots.items():
        k=int(np.argmin(abs(frames[:,1]-common_time)));s=state[k];lab=labs[k];deck=q[:,5]==0;support=~deck
        connected=support & np.isin(lab,np.unique(lab[deck]));apart=support & ~connected
        lateral=np.linalg.norm(s[connected][:,[0,2]]-q[connected][:,[0,2]],axis=1)
        row=dat[int(np.argmin(abs(dat['time']-common_time)))];ids,counts=np.unique(lab[apart],return_counts=True)
        matched['cases'][name]=dict(applied_force_N=float(row['applied_force_N']),deck_drop_m=float(np.average(q[deck,1]-s[deck,1],weights=q[deck,4])),deck_connected_support_lateral_m=float(lateral.max()),separated_support_mass_kg=float(q[apart,4].sum()),largest_separate_support_fragment_particles=int(counts.max()) if len(counts) else 0,broken_links=int(row['broken_links']),deck_components=int(len(np.unique(lab[deck]))))
    (p/'derived'/f'{label}-matched-time.json').write_text(json.dumps(matched,indent=2));print(json.dumps(matched,indent=2))
