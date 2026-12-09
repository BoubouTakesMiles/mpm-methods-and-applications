"""User-approved rigid rolling animation. This does NOT run the MPM solver."""
from pathlib import Path
import argparse,json,hashlib,time,sys
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('destination',type=Path);ap.add_argument('--input-case',type=Path,required=True);a=ap.parse_args()
dst=a.destination;assert not dst.exists(),'Preserve previous animation results'
for folder in ['inputs','raw','derived']:(dst/folder).mkdir(parents=True)
src=a.input_case;initial=np.loadtxt(src/'inputs/boubou.particles.txt')
n=len(initial);labels=initial[:,5].astype(int);h=.005405405405405406;floor=.1875;duration=1.25
scene=json.loads((src/'inputs/scene.json').read_text())
scene.update(kind='rolling',state_prefix='animation',result_type='prescribed rigid animation, not MPM simulation',motion='Non-O letters remain fixed. Each O rotates clockwise and translates right at 0.14 m/s. Its centre height follows its rotating sampled outline to remain above the floor.',duration_s=duration,approval='User approved prescribed rigid rolling after elastic setup tests reversed the motion.',random_seed='Not applicable: deterministic rigid transforms')
scene.pop('material',None)
scene['mechanical_parameters_note']='Inherited elastic parameters describe setup history only; no material equation or mechanical solver is evaluated in this animation.'
(dst/'inputs/scene.json').write_text(json.dumps(scene,indent=2))
np.savetxt(dst/'inputs/boubou.particles.txt',initial,fmt='%.17g')
np.savez_compressed(dst/'inputs/initial-points.npz',positions=initial[:,:3],labels=labels,spacing=h)
times=np.arange(51)*.025;centers={};relative={};radii={}
for label in [1,4]:
    x=initial[labels==label,:3];c=(x.min(0)+x.max(0))/2
    centers[label]=c;relative[label]=x-c;radii[label]=(np.ptp(x[:,1])+h)/2
max_orth=0.;min_gap=1.;rows=[];start=time.monotonic()
with (dst/'raw/animation.bin').open('wb') as file:
    for t in times:
        state=np.zeros((n,38),dtype='<f8');state[:,:3]=initial[:,:3]
        state[:,6:15]=np.eye(3).ravel();state[:,15:24]=np.eye(3).ravel()
        state[:,33]=initial[:,4];state[:,34]=initial[:,3];state[:,36]=-1000
        row=[t]
        for label in [1,4]:
            speed=.14;w=-speed/radii[label];angle=w*t;c,s=np.cos(angle),np.sin(angle)
            rot=np.array([[c,-s,0],[s,c,0],[0,0,1]])
            rel=relative[label]@rot.T;center=centers[label].copy();center[0]+=speed*t
            center[1]=floor+h/2-rel[:,1].min()
            spin=np.cross([0,0,w],rel);bottom=np.argmin(rel[:,1]);center_v=np.array([speed,-spin[bottom,1],0])
            mask=labels==label;state[mask,:3]=rel+center;state[mask,3:6]=spin+center_v
            state[mask,6:15]=rot.ravel();state[mask,24:33]=np.array([[0,-w,0],[w,0,0],[0,0,0]]).ravel()
            max_orth=max(max_orth,float(np.abs(rot.T@rot-np.eye(3)).max()))
            row.extend([*center,angle])
        min_gap=min(min_gap,float(state[:,1].min()-floor-h/2))
        assert np.isfinite(state).all();file.write(state.tobytes());rows.append(row)
np.savetxt(dst/'raw/animation.frames.csv',np.column_stack([np.arange(len(times)),times]),delimiter=',',header='step,time',comments='',fmt='%.17g')
np.savetxt(dst/'raw/animation.transforms.csv',rows,delimiter=',',header='time_s,O2_center_x,O2_center_y,O2_center_z,O2_angle_rad,O5_center_x,O5_center_y,O5_center_z,O5_angle_rad',comments='',fmt='%.17g')
summary={'result_type':'prescribed rigid animation, not MPM simulation','particle_count':n,'saved_frames':len(times),'simulated_time_s':None,'animation_time_s':duration,'completed_requested_duration':True,'wall_seconds':time.monotonic()-start,'all_saved_values_finite':True,'maximum_rotation_orthogonality_error':max_orth,'minimum_sample_floor_gap_m':min_gap,'O_translation_m':.14*duration,'O_clockwise_rotation_deg':float(np.rad2deg(.14/radii[1]*duration)),'background_letters':'Fixed initial geometry','motion_source':'Explicit rigid transforms approved by the user','floor_clearance':'Centre height follows lowest rotated sample plus half spacing; nominal radius sets angular speed. This is not a no-slip dynamics prediction.','software':{'python':sys.version,'numpy':np.__version__}}
(dst/'derived/summary.json').write_text(json.dumps(summary,indent=2))
(dst/'record.json').write_text(json.dumps({'result_type':summary['result_type'],'input_case':str(src),'command':sys.argv,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'status':'completed','parameters':scene},indent=2))
print(json.dumps(summary,indent=2))
