"""Recover component membership when saved-state links match native component counts."""
from pathlib import Path
import json
import numpy as np
from dataio import read_states
R=Path(__file__).resolve().parent;P=json.loads((R/'protocol.json').read_text())
selected=json.loads((R/'selection.json').read_text()) if (R/'selection.json').exists() else {'warm':'filled-basin-warm'}
c=next(c for c in P['cases'] if c['id']==selected['warm']);d=R/'runs'/c['id'];a,ph,t=read_states(d,c);ni=c['initial_ice_count'];x=a[0,:ni,:3]
dist=np.linalg.norm(x[:,None,:]-x[None,:,:],axis=2)
left,right=np.where(np.triu((dist>1e-12)&(dist<=1.01*P['spacing_m']),1));rest=dist[left,right];broken=np.zeros(len(left),bool)
native=[json.loads(s) for s in (d/'simulation.brittle.jsonl').read_text().splitlines() if s.endswith('}')]
times=np.array([b['time'] for b in native]);records=[];memberships={}
for i,frame in enumerate(a):
    solid=frame[:ni,25]==0
    broken|=(~solid[left])|(~solid[right])|(np.linalg.norm(frame[left,:3]-frame[right,:3],axis=1)>rest*(1+.0075))
    parent=np.arange(ni)
    def root(k):
        while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
        return k
    for u,v in zip(left[~broken],right[~broken]):parent[root(u)]=root(v)
    groups={}
    for id in np.flatnonzero(solid):groups.setdefault(int(root(id)),[]).append(int(id))
    parts=sorted(groups.values(),key=len,reverse=True)
    index=int(np.searchsorted(times,t[i]-1e-9));b=native[min(index,len(native)-1)]
    native_sizes=sorted(b['sizes'][1:] if b['liquid_particles'] else b['sizes'],reverse=True)
    sizes=list(map(len,parts));match=sizes==native_sizes and abs(b['time']-t[i])<1e-8
    if len(parts)>1 and len(parts[1])>=.05*ni and match:
        summaries=[]
        for ids in parts:
            summaries.append(dict(size=len(ids),initial_bounds=[x[ids].min(0).tolist(),x[ids].max(0).tolist()],
                current_centroid=frame[ids,:3].mean(0).tolist(),initial_centroid=x[ids].mean(0).tolist(),ids=ids))
        records.append(dict(time_s=float(t[i]),native_sizes=native_sizes,components=summaries))
        if not memberships:memberships={'time_s':float(t[i]),'components':parts}
result=dict(method='Remove links that meet the native melt/stretch rule at saved states. Retained links are a superset of native retained links. A matching component-size list at the same native time verifies membership for those frames.',
    verified_component_frames=len(records),first_verified_split=records[0] if records else None,last_verified_split=records[-1] if records else None)
(R/'derived/component-membership.json').write_text(json.dumps(result,indent=2))
if memberships:
    tracks=[]
    for ids in memberships['components']:
        m=ph[0,ids,0];centres=(a[:,ids,:3]*m[None,:,None]).sum(axis=1)/m.sum()
        solid_mass=(ph[:,ids,0]*(a[:,ids,25]==0)).sum(axis=1)
        tracks.append(dict(ids=ids,initial_mass_kg=float(m.sum()),centres_m=centres.tolist(),solid_mass_kg=solid_mass.tolist()))
    (R/'derived/component-tracks.json').write_text(json.dumps(dict(split_time_s=memberships['time_s'],time_s=t.tolist(),tracks=tracks),indent=2))
print(json.dumps({k:v for k,v in result.items() if k not in ['first_verified_split','last_verified_split']},indent=2))
if records:print(json.dumps({k:v for k,v in records[0].items() if k!='components'}));print([(g['size'],g['initial_bounds']) for g in records[0]['components']])
