from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
h=1/128
axes=[np.arange(a+h/2,b,h) for a,b in zip([.375,.25,.4375],[.625,.375,.5625])]
xyz=np.array(np.meshgrid(*axes,indexing='ij')).reshape(3,-1).T
q=np.column_stack([xyz,np.full(len(xyz),h**3),np.full(len(xyz),1000*h**3)])
np.savetxt(R/'inputs'/'capsule-fine.particles.txt',q,fmt='%.17g')
print('Fine particles:',len(q),'mass:',q[:,4].sum())
