from pathlib import Path
import json,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;out=R.parent/'report-draft/figures'
cases=json.loads((R/'protocol.json').read_text())['cases'];h=1/32
def p(c,s):return np.loadtxt(R/'runs'/f'{c["id"]}-p{s}.csv',delimiter=',',skiprows=1)
for nx in (4,8,12):
    fig,axs=plt.subplots(3,2,figsize=(9,10),layout='constrained')
    for row,c in enumerate(c for c in cases if c['family']=='representation' and c['nx']==nx):
        a=p(c,0);zs=np.unique(a[:,2]);mask=a[:,2]==zs[len(zs)//2];lo=.4375+c['shift']*h;hi=lo+.125;axis=(np.arange(32)+.5)*h
        axs[row,0].scatter(a[mask,0],a[mask,1],s=12,color='black')
        for q in axis:axs[row,0].axvline(q,color='.85',lw=.5);axs[row,0].axhline(q,color='.85',lw=.5)
        cm=np.fromfile(R/'runs'/f'{c["id"]}-cell-mass.bin',dtype='<f8').reshape(32,32,32)/h**3
        sl=np.argmin(abs(axis-(lo+hi)/2));im=axs[row,1].imshow(cm[:,:,sl].T,origin='lower',extent=(0,1,0,1),vmin=0,vmax=1050,cmap='viridis')
        axs[row,0].set_title(f'Shift {c["shift"]}h: particle plane');axs[row,1].set_title(f'Density slice: z={axis[sl]:.4f} m')
        for ax in axs[row]:ax.set(xlim=(lo-2*h,hi+2*h),ylim=(lo-2*h,hi+2*h),xlabel='x (m)',ylabel='y (m)',aspect='equal')
    fig.colorbar(im,ax=axs[:,1],label='Deposited density (kg/m³)',shrink=.6);fig.suptitle(f'Stationary block: {nx}³ = {nx**3} particles');fig.savefig(out/f'representation-n{nx}.png',dpi=180);plt.close(fig)
for field in ('translation','rotation','shear'):
    fig,axs=plt.subplots(4,3,figsize=(9,10),layout='constrained')
    for row,c in enumerate(c for c in cases if c['family']=='transfer' and c['field']==field):
        a=p(c,0);mask=a[:,2]==np.unique(a[:,2])[3]
        for col,s in enumerate((0,1,100)):
            a=p(c,s);ax=axs[row,col];q=ax.quiver(a[mask,0],a[mask,1],a[mask,3],a[mask,4],angles='xy',scale_units='xy',scale=4,color='tab:blue');ax.scatter(a[mask,0],a[mask,1],s=5,color='black');ax.set(aspect='equal',xlim=(.4,.625),ylim=(.4,.625),xticks=(.45,.5,.55,.6),yticks=(.45,.5,.55,.6));ax.quiverkey(q,.55,.07,.1,'0.1 m/s',labelpos='E',fontproperties={'size':8})
            if row==0:ax.set_title(f'{s} cycles')
            if col==0:ax.set_ylabel(f'{c["mode"]}\ny (m)')
            if row==3:ax.set_xlabel('x (m)')
    fig.suptitle(f'{field.title()}: fixed particle positions, common arrow scale');fig.savefig(out/f'transfer-{field}.png',dpi=180);plt.close(fig)
