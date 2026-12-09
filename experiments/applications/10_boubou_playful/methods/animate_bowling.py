"""User-approved prescribed bowling knockdown. No MPM solver is run."""
from pathlib import Path
import argparse,json,hashlib,time,sys,shutil
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('destination',type=Path);ap.add_argument('--input-case',type=Path,required=True);a=ap.parse_args()
dst=a.destination;assert not dst.exists()
for folder in ['inputs','raw','derived']:(dst/folder).mkdir(parents=True)
initial=np.loadtxt(a.input_case/'inputs/boubou.particles.txt');n=len(initial);labels=initial[:,5].astype(int)
scene=json.loads((a.input_case/'inputs/scene.json').read_text());h=scene['particle_spacing_m'];floor=scene['floor_y_m']
scene.update(kind='bowling',state_prefix='animation',result_type='prescribed rigid knockdown animation, not MPM simulation',duration_s=2.,motion='Explicit staggered letter topples, lateral scatter and settling poses; ball follows its approved set path.',approval='User approved prescribed knockdown after the original and coupled simulation contact attempts failed.',mechanical_parameters_note='Inherited parameters describe failed setup history only. No material equation, force balance or contact solver is evaluated in this animation.')
scene['contact_method']='No simulated contact; letter poses and ball path are prescribed.'
starts=np.array([.35,.60,.65,.90,1.01,.96]);falls=np.array([.46,.45,.43,.46,.43,.44])
travel=np.array([[.16,0,-.10],[-.14,0,-.12],[.15,0,-.12],[-.13,0,-.10],[-.10,0,-.16],[.12,0,-.10]])
direction=np.array([[.15,0,-1],[-.55,0,-1],[.55,0,-1],[-.6,0,-1],[-.25,0,-1],[.6,0,-1]])
direction/=np.linalg.norm(direction,axis=1)[:,None]
scene['prescribed_letter_poses']={'labels':['B1','O2','U3','B4','O5','U6'],'start_s':starts.tolist(),'fall_duration_s':falls.tolist(),'translation_m':travel.tolist(),'fall_directions':direction.tolist(),'settled_tilt_deg':90,'settling':'A small decaying angular oscillation after each fall; entirely prescribed.'}
(dst/'inputs/scene.json').write_text(json.dumps(scene,indent=2))
shutil.copy2(a.input_case/'inputs/boubou.particles.txt',dst/'inputs/boubou.particles.txt')
np.savez_compressed(dst/'inputs/initial-points.npz',positions=initial[:,:3],labels=labels,spacing=h)
def smooth(q):return q*q*(3-2*q)
centers={i:(initial[labels==i,:3].min(0)+initial[labels==i,:3].max(0))/2 for i in range(6)}
def transform(i,t):
    q=np.clip((t-starts[i])/falls[i],0,1);angle=(np.pi/2)*smooth(q)
    after=t-starts[i]-falls[i]
    if after>0:angle+=np.deg2rad(5)*np.sin(22*after)*np.exp(-after/0.12)
    axis=np.cross([0,1,0],direction[i]);x,y,z=axis;K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    rot=np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)
    pivot=centers[i].copy();pivot[1]=floor+h/2
    local=(initial[labels==i,:3]-pivot)@rot.T
    translation=travel[i]*smooth(np.clip((t-starts[i])/(falls[i]+.14),0,1))
    position=local+pivot+translation
    position[:,1]+=floor+h/2-position[:,1].min()
    return position,rot,angle,translation
times=np.arange(81)*.025;data=np.zeros((len(times),n,38),dtype='<f8');rows=[];start=time.monotonic();max_orth=0
for j,t in enumerate(times):
    state=data[j];state[:,15:24]=np.eye(3).ravel();state[:,33]=initial[:,4];state[:,34]=initial[:,3];state[:,36]=-1000
    row=[t]
    for i in range(6):
        position,rot,angle,translation=transform(i,t);mask=labels==i
        state[mask,:3]=position;state[mask,6:15]=rot.ravel()
        max_orth=max(max_orth,float(np.abs(rot.T@rot-np.eye(3)).max()))
        row.extend([angle,*translation])
    rows.append(row)
data[:,:,3:6]=np.gradient(data[:,:,:3],.025,axis=0)
assert np.isfinite(data).all();min_gap=float(data[:,:,1].min()-floor-h/2)
data.tofile(dst/'raw/animation.bin')
np.savetxt(dst/'raw/animation.frames.csv',np.column_stack([np.arange(len(times)),times]),delimiter=',',header='step,time',comments='',fmt='%.17g')
np.savetxt(dst/'raw/animation.transforms.csv',rows,delimiter=',',header='time_s,'+','.join(f'{name}_{field}' for name in ['B1','O2','U3','B4','O5','U6'] for field in ['tilt_rad','translation_x','translation_y','translation_z']),comments='',fmt='%.17g')
b=scene['ball'];elapsed=np.clip(times-b['motion_start_s'],0,b['motion_end_s']-b['motion_start_s'])
ball=np.array(b['initial_center_m'])+elapsed[:,None]*np.array(b['velocity_m_s'])
np.savetxt(dst/'raw/animation.objects.csv',np.column_stack([times,ball,np.full(len(times),b['radius_m'])]),delimiter=',',header='time,x,y,z,radius',comments='',fmt='%.17g')
summary={'result_type':scene['result_type'],'particle_count':n,'saved_frames':len(times),'simulated_time_s':None,'animation_time_s':2.,'completed_requested_duration':True,'wall_seconds':time.monotonic()-start,'all_saved_values_finite':True,'maximum_rotation_orthogonality_error':max_orth,'minimum_sample_floor_gap_m':min_gap,'motion_source':'User-approved explicit poses and ball trajectory, not simulated forces or impacts','final_letter_tilts_deg':[float(np.rad2deg(transform(i,2)[2])) for i in range(6)],'software':{'python':sys.version,'numpy':np.__version__},'limitations':['Prescribed presentation animation, not a successful MPM bowling result.','Generated states use the 38-field render format but do not record solver evolution.','No contact-based collision or energy conservation claim is made.']}
(dst/'derived/summary.json').write_text(json.dumps(summary,indent=2))
(dst/'record.json').write_text(json.dumps({'result_type':summary['result_type'],'input_case':str(a.input_case),'command':sys.argv,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'status':'completed','parameters':scene},indent=2))
print(json.dumps(summary,indent=2))
