from pathlib import Path
import json,numpy as np
R=Path(__file__).resolve().parents[1];q=np.loadtxt(R/'inputs/reference-particles.txt');q[:,1]+=.06
np.savetxt(R/'inputs/boubou.particles.txt',q,fmt=['%.17g']*5+['%d'])
np.savez_compressed(R/'inputs/initial-points.npz',positions=q[:,:3],labels=q[:,5].astype(int),spacing=.005405405405405406)
scene={'word':'BOUBOU','particle_count':9950,'duration_s':5,'lift_m':.06,'floor_y_m':.1875,'particle_spacing_m':.005405405405405406,
 'heat_transfer':False,'conductivity':0,'initial_temperature_K':290,'phase':'solid','purely_elastic':True,'plastic_projection':False,
 'density_kg_m3':1000,'shear_modulus_Pa':5000,'bulk_modulus_Pa':25000,'viscosity_Pa_s':0,'gravity_m_s2':[0,-9.81,0],
 'mechanical_grid':64,'unused_thermal_grid':8,'transfer':'99.5% FLIP / 0.5% PIC','dt_cap_s':.0025,'time_step_rule':'min(cap, 0.8 * native speed limit, time to next saved frame); rejected steps halve dt with particle rollback',
 'output_interval_s':.025,'retaining_walls':{'x_min':.08,'x_max':.92,'z_min':.25,'z_max':.75},
 'purpose':'User-approved soft elastic letters, released above a floor, with substantial rebound. No heat solve or phase change. Demonstration material, not calibrated rubber.'}
(R/'inputs/scene.json').write_text(json.dumps(scene,indent=2));print(json.dumps(scene))
