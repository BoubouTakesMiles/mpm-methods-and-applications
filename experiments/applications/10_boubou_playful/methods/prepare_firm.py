"""User-approved firmer material; preserve the first soft-material trial."""
from pathlib import Path
import json,shutil
import numpy as np
r=Path(__file__).resolve().parent
for kind,name,duration in [('rolling','rolling-firm-1p25s',1.25),('bowling','bowling-firm-2s',2.)]:
    src=r/'cases'/f'{kind}-2s';dst=r/'cases'/name
    assert not dst.exists()
    shutil.copytree(src/'inputs',dst/'inputs');(dst/'raw').mkdir();(dst/'derived').mkdir()
    path=dst/'inputs/scene.json';s=json.loads(path.read_text())
    s.update(duration_s=duration,shear_modulus_Pa=50000,bulk_modulus_Pa=250000,material='Firmer version of the same elastic model; user approved after soft O letters flattened in the setup check')
    if kind=='rolling':
        p=np.loadtxt(dst/'inputs/boubou.particles.txt');p[:,6:12]*=2
        np.savetxt(dst/'inputs/boubou.particles.txt',p,fmt='%.17g')
        np.savez_compressed(dst/'inputs/initial-points.npz',positions=p[:,:3],labels=p[:,5].astype(int),velocities=p[:,6:9],angular_velocities=p[:,9:12],spacing=s['particle_spacing_m'])
        for o in s['O_initial_conditions']:
            o['initial_translation_m_s']=(np.array(o['initial_translation_m_s'])*2).tolist()
            o['initial_angular_velocity_rad_s']=(np.array(o['initial_angular_velocity_rad_s'])*2).tolist()
        s['duration_reason']='Short rolling shot; initial speed 0.14 m/s and 1.25 s target keep the right O within the existing unit simulation domain.'
    path.write_text(json.dumps(s,indent=2))
print('Prepared rolling-firm-1p25s and bowling-firm-2s')
