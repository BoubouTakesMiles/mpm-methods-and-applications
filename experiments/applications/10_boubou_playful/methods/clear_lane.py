"""Separate rear O lane from the other letters' cubic interpolation support."""
from pathlib import Path
import json,shutil
import numpy as np
r=Path(__file__).resolve().parent
src=r/'cases/rolling-firm-1p25s';dst=r/'cases/rolling-clear-lane-1p25s'
assert not dst.exists();shutil.copytree(src/'inputs',dst/'inputs');(dst/'raw').mkdir();(dst/'derived').mkdir()
p=np.loadtxt(dst/'inputs/boubou.particles.txt');mask=np.isin(p[:,5],[1,4]);p[mask,2]-=.04
np.savetxt(dst/'inputs/boubou.particles.txt',p,fmt='%.17g')
s=json.loads((dst/'inputs/scene.json').read_text());s['O_backward_offset_m']=.12
s['lane_clearance_reason']='Depth gap exceeds four mechanical grid cells, keeping initially separate letters outside each other\'s cubic interpolation support.'
for o in s['O_initial_conditions']:o['center_m'][2]-=.04
(dst/'inputs/scene.json').write_text(json.dumps(s,indent=2))
np.savez_compressed(dst/'inputs/initial-points.npz',positions=p[:,:3],labels=p[:,5].astype(int),velocities=p[:,6:9],angular_velocities=p[:,9:12],spacing=s['particle_spacing_m'])
print(dst)
