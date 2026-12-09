"""Validate saved states and measure translations and best-fit rotations."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ap=argparse.ArgumentParser();ap.add_argument('case',type=Path);args=ap.parse_args()
C=args.case;out=C/'derived';out.mkdir(exist_ok=True)
scene=json.loads((C/'inputs/scene.json').read_text());record=json.loads((C/'record.json').read_text())
table=np.loadtxt(C/'raw/simulation.frames.csv',delimiter=',',skiprows=1,ndmin=2)
n=scene['particle_count'];assert (C/'raw/simulation.bin').stat().st_size==len(table)*n*38*8
data=np.memmap(C/'raw/simulation.bin',dtype='<f8',mode='r',shape=(len(table),n,38))
labels=np.load(C/'inputs/initial-points.npz')['labels'];names=['B1','O2','U3','B4','O5','U6']
mass=data[0,:,33].copy();centers=[];rotation_z=[];tilts=[];heights=[]
finite=mass_ok=thermal_ok=solid=True;fp_error=0;min_det=1e100;maxspeed=0
for frame in data:
    finite &= bool(np.isfinite(frame).all());mass_ok &= bool(np.array_equal(frame[:,33],mass))
    thermal_ok &= bool(np.array_equal(frame[:,36],data[0,:,36]));solid &= bool((frame[:,35]==0).all())
    fp_error=max(fp_error,float(np.abs(frame[:,15:24].reshape(-1,3,3)-np.eye(3)).max()))
    min_det=min(min_det,float(np.linalg.det(frame[:,6:15].reshape(-1,3,3)).min()))
    maxspeed=max(maxspeed,float(np.linalg.norm(frame[:,3:6],axis=1).max()))
    com=[];angles=[];tilt=[];extent=[]
    for label in range(6):
        mask=labels==label;w=mass[mask];x=frame[mask,:3];x0=data[0,mask,:3]
        c=np.average(x,axis=0,weights=w);c0=np.average(x0,axis=0,weights=w)
        u,_,vt=np.linalg.svd(((x0-c0)*w[:,None]).T@(x-c))
        d=np.eye(3);d[2,2]=np.linalg.det(vt.T@u.T);rot=vt.T@d@u.T
        com.append(c);angles.append(np.arctan2(rot[1,0],rot[0,0]));tilt.append(np.arccos(np.clip(rot[1,1],-1,1)))
        extent.append(float(np.ptp(x[:,1])))
    centers.append(com);rotation_z.append(angles);tilts.append(tilt);heights.append(extent)
centers=np.array(centers);rotation_z=np.rad2deg(np.unwrap(rotation_z,axis=0));tilts=np.rad2deg(tilts);heights=np.array(heights)
np.savetxt(out/'letter-motion.csv',np.column_stack([table[:,1],centers.reshape(len(table),18),rotation_z,tilts,heights]),delimiter=',',header='time_s,'+','.join(f'{name}_com_{axis}_m' for name in names for axis in 'xyz')+','+','.join(name+'_best_fit_z_rotation_deg' for name in names)+','+','.join(name+'_upright_axis_tilt_deg' for name in names)+','+','.join(name+'_vertical_extent_m' for name in names),comments='')
fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
if scene['kind']=='rolling':
    for label in [1,4]:
        axes[0].plot(table[:,1],centers[:,label,0]-centers[0,label,0],label=names[label])
        axes[1].plot(table[:,1],rotation_z[:,label],label=names[label])
    axes[0].set(ylabel='Rightward displacement (m)',title='O letter translation')
    axes[1].set(ylabel='Best-fit rotation about z (degrees)',title='Negative rotation is clockwise')
else:
    for label in range(6):
        axes[0].plot(table[:,1],centers[:,label,2]-centers[0,label,2],label=names[label])
        axes[1].plot(table[:,1],tilts[:,label],label=names[label])
    axes[0].set(ylabel='Displacement along lane z (m)',title='Negative displacement follows the ball')
    axes[1].set(ylabel='Tilt of original upright axis (degrees)',title='Best-fit letter orientation')
for ax in axes:ax.set_xlabel('Time (s)');ax.grid(alpha=.2);ax.legend(ncol=3)
fig.savefig(out/'response.png',dpi=180);plt.close(fig)
status=dict(line.split('=',1) for line in (C/'raw/simulation.status.txt').read_text().splitlines())
result={'case':C.name,'kind':scene['kind'],'particle_count':n,'saved_frames':len(table),'simulated_time_s':float(table[-1,1]),'requested_time_s':scene['duration_s'],'completed_requested_duration':bool(record.get('exit_code')==0 and abs(table[-1,1]-scene['duration_s'])<1e-10),'wall_seconds':record.get('wall_seconds'),'all_saved_values_finite':finite,'particle_masses_unchanged':mass_ok,'enthalpy_unchanged_every_saved_frame':thermal_ok,'all_particles_remain_solid':solid,'maximum_Fp_identity_error':fp_error,'minimum_saved_elastic_determinant':min_det,'maximum_saved_speed_m_s':maxspeed,'solver_status':status,'letter_results':{name:{'final_displacement_m':(centers[-1,i]-centers[0,i]).tolist(),'final_best_fit_z_rotation_deg':float(rotation_z[-1,i]),'final_upright_axis_tilt_deg':float(tilts[-1,i]),'maximum_upright_axis_tilt_deg':float(tilts[:,i].max()),'final_vertical_extent_m':float(heights[-1,i])} for i,name in enumerate(names)},'rotation_method':'Mass-weighted proper orthogonal Procrustes fit to initial saved positions. A deformable letter is approximated by one rotation; this is not a rigid-body assumption in the simulation.','software':{'python':sys.version,'numpy':np.__version__,'matplotlib':matplotlib.__version__},'limitations':['Qualitative presentation material, not calibrated rubber.','One shared mechanical field for all letters; contacting letters can exchange momentum through that field.','Graphical surfaces reconstruct the same saved material points.','Floor and retaining planes retain the existing contact rule; no restitution change.']}
if scene['kind']=='bowling':
    ball=np.loadtxt(C/'raw/simulation.objects.csv',delimiter=',',skiprows=1,ndmin=2)
    b=scene['ball'];elapsed=np.clip(table[:,1]-b['motion_start_s'],0,b['motion_end_s']-b['motion_start_s'])
    expected=np.array(b['initial_center_m'])+elapsed[:,None]*np.array(b['velocity_m_s'])
    assert ball.shape==(len(table),5) and np.allclose(ball[:,0],table[:,1])
    result['ball_path_max_error_m']=float(np.max(np.abs(ball[:,1:4]-expected)))
    result['limitations'].append('The user-approved rigid ball follows a prescribed path and does not slow down in response to the letters.')
assert finite and mass_ok and thermal_ok and solid and fp_error==0 and min_det>0
if (C/'termination.json').exists():result['termination']=json.loads((C/'termination.json').read_text())
(out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
