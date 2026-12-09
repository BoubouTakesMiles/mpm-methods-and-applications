"""Load native snapshots; derive constant-volume metadata for MPM2 inputs."""
from pathlib import Path
import numpy as np

def read_states(directory, case):
    d=Path(directory);n=case['particle_count']
    raw=np.fromfile(d/'simulation.bin',dtype='<f8');nf=len(raw)//(n*26)
    a=raw[:nf*n*26].reshape(nf,n,26)
    if (d/'simulation.phase.bin').exists():
        p=np.fromfile(d/'simulation.phase.bin',dtype='<f8');nf=min(nf,len(p)//(n*4))
        a=a[:nf];ph=p[:nf*n*4].reshape(nf,n,4)
    else:
        lines=(d/'input.txt').read_text().splitlines();header=lines[0].split()
        assert header[0]=='MPM2', 'Phase-volume output is missing from an MPM4 run.'
        initial=np.array([list(map(float,line.split())) for line in lines[1:n+1]])
        ph=np.empty((nf,n,4));ph[:,:,0]=initial[None,:,6];ph[:,:,1]=initial[None,:,7]
        ph[:,:,2]=ph[:,:,1]*np.linalg.det(a[:,:,6:15].reshape(nf,n,3,3))*np.linalg.det(a[:,:,15:24].reshape(nf,n,3,3))
        ph[:,:,3]=np.clip(a[:,:,24]/float(header[12]),0,1)
    t=np.arange(nf)*case['dt']*case['stride']
    return a,ph,t
