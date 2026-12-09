"""Build two user-requested cold-elastic BOUBOU inputs and a shared driver."""
from pathlib import Path
import json,shutil,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
FINAL=Path('C:/Users/Lenovo/Desktop/capstone_final')
old=FINAL/'software/builds/boubou_bounce'
software=ROOT/'software';source=software/'source'
source.mkdir(parents=True,exist_ok=True)
if not (source/'snapshot').exists():shutil.copytree(old/'source/snapshot',source/'snapshot')
reference=FINAL/'experiments/applications/08_boubou_intro/cases/tray-gradient-5s/inputs'
ref=np.loadtxt(reference/'boubou.particles.txt');xyz0=ref[:,:3];labels=ref[:,5].astype(int)
h=.005405405405405406;floor=.1875
for kind in ['rolling','bowling']:
    case=ROOT/'cases'/f'{kind}-2s';inputs=case/'inputs';inputs.mkdir(parents=True,exist_ok=True)
    (case/'raw').mkdir(exist_ok=True);(case/'derived').mkdir(exist_ok=True)
    xyz=xyz0.copy();vel=np.zeros_like(xyz);omega=np.zeros_like(xyz)
    scene={'kind':kind,'word':'BOUBOU','particle_count':len(ref),'particle_spacing_m':h,'duration_s':2.0,'floor_y_m':floor,'heat_transfer':False,'purely_elastic':True,'density_kg_m3':1000,'shear_modulus_Pa':5000,'bulk_modulus_Pa':25000,'mechanical_grid':64,'transfer':'99.5% FLIP / 0.5% PIC','dt_cap_s':.0025,'output_interval_s':.025,'retaining_planes':{'x':[.05,.95],'z':[.07,.94]},'walls_visible':False,'material':'Same demonstration elastic material as BOUBOU bounce','random_seed':'Not applicable: deterministic existing lattice and prescribed initial state'}
    if kind=='rolling':
        specs=[]
        for label in [1,4]:
            mask=labels==label;xyz[mask,2]-=.08
            center=(xyz[mask].min(0)+xyz[mask].max(0))/2
            radius=(xyz[mask,1].max()-xyz[mask,1].min()+h)/2
            speed=.07;w=np.array([0,0,-speed/radius])
            vel[mask]=np.array([speed,0,0])+np.cross(w,xyz[mask]-center)
            omega[mask]=w
            specs.append({'label':int(label),'center_m':center.tolist(),'rolling_radius_m':float(radius),'initial_translation_m_s':[speed,0,0],'initial_angular_velocity_rad_s':w.tolist()})
        scene['O_initial_conditions']=specs;scene['O_backward_offset_m']=.08
        scene['motion']='Initial rightward translation plus clockwise angular velocity. No prescribed letter trajectories or continuing drive.'
        scene['camera']={'position':[.68,.52,1.8],'focal':[.5,.265,.47],'parallel_scale':.29}
    else:
        centers=[(.5,.64),(.42,.48),(.58,.48),(.34,.32),(.5,.32),(.66,.32)]
        for label,(x,z) in enumerate(centers):
            mask=labels==label;center=(xyz[mask].min(0)+xyz[mask].max(0))/2
            xyz[mask,0]+=x-center[0];xyz[mask,2]+=z-center[2]
        scene['pin_layout']={'rows':[1,2,3],'labels_front_to_back':['B','O','U','B','O','U'],'centers_xz_m':centers}
        scene['ball']={'model':'Rigid sphere on prescribed path, approved by user','radius_m':.06,'initial_center_m':[.5,.2475,.83],'velocity_m_s':[0,0,-.44],'motion_start_s':.1,'motion_end_s':1.6,'dynamic_back_reaction':False}
        scene['camera']={'position':[.98,.8,1.32],'focal':[.5,.235,.47],'parallel_scale':.39}
    full=np.column_stack([xyz,ref[:,3:6],vel,omega])
    np.savetxt(inputs/'boubou.particles.txt',full,fmt='%.17g')
    np.savez_compressed(inputs/'initial-points.npz',positions=xyz,labels=labels,velocities=vel,angular_velocities=omega,spacing=h)
    shutil.copy2(reference/'boubou.particles.txt',inputs/'reference-particles.txt')
    scene['input_columns']=['x','y','z','reference_volume','mass','letter_label','vx','vy','vz','omega_x','omega_y','omega_z']
    (inputs/'scene.json').write_text(json.dumps(scene,indent=2))
driver=(old/'source/scene.cu').read_text()
driver=driver.replace('argc!=7','argc!=8').replace('shearModulus transfer\\n','shearModulus transfer sceneKind\\n')
driver=driver.replace('add(0,.08,1);add(0,.92,-1);add(2,.25,1);add(2,.75,-1);c.objectCount=walls.size();', '''add(0,.05,1);add(0,.95,-1);add(2,.07,1);add(2,.94,-1);
 bool bowling=std::string(argv[7])=="bowling";
 if(bowling){objects::Object ball;ball.kind=2;ball.center=objects::Vec{{.5,.2475,.83}};ball.size[0]=.06;ball.velocity=objects::Vec{{0,0,-.44}};ball.motionStart=.1;ball.motionEnd=1.6;walls.push_back(ball);}
 c.objectCount=walls.size();''')
driver=driver.replace('double x,y,z,vol,m;int label;','double x,y,z,vol,m,vx,vy,vz,wx,wy,wz;int label;')
driver=driver.replace('input>>x>>y>>z>>vol>>m>>label','input>>x>>y>>z>>vol>>m>>label>>vx>>vy>>vz>>wx>>wy>>wz')
driver=driver.replace('a.mass=m;a.volume=vol;', 'a.v=V{{vx,vy,vz}};a.affine.a[0]=0;a.affine.a[1]=-wz;a.affine.a[2]=wy;a.affine.a[3]=wz;a.affine.a[4]=0;a.affine.a[5]=-wx;a.affine.a[6]=-wy;a.affine.a[7]=wx;a.affine.a[8]=0;a.mass=m;a.volume=vol;')
driver=driver.replace('frames<<"step,time\\n";', 'std::ofstream objectsLog(prefix+".objects.csv");objectsLog<<"time,x,y,z,radius\\n";\n frames<<"step,time\\n";')
driver=driver.replace('auto record=[&](){save(bin,p);', 'auto record=[&](){if(bowling){auto ball=objects::atTime(walls.back(),time);objectsLog<<std::setprecision(17)<<time<<","<<ball.center[0]<<","<<ball.center[1]<<","<<ball.center[2]<<","<<ball.size[0]<<"\\n";objectsLog.flush();}save(bin,p);')
(source/'scene.cu').write_text(driver)
temp=ROOT/'temp';temp.mkdir(exist_ok=True)
cmd=['@echo off','call "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat"','if errorlevel 1 exit /b 1',f'set "TEMP={temp}"',f'set "TMP={temp}"',f'"C:\\Users\\Lenovo\\Documents\\ChatGPT\\Capstone\\cuda-toolkit-12.6\\bin\\nvcc.exe" -std=c++17 -arch=sm_89 --fmad=false -O2 "{source / "scene.cu"}" -o "{software / "solver.exe"}"','exit /b %errorlevel%']
(software/'build.cmd').write_text('\n'.join(cmd)+'\n')
print(json.dumps({'particles':len(ref),'stage':str(ROOT),'scenes':['rolling-2s','bowling-2s']},indent=2))
