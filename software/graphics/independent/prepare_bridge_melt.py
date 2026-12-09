from pathlib import Path
import hashlib,json,shutil,platform,sys
import numpy as np
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
reports=[R/'report-draft/main.tex',R/'output/pdf/capstone-report.pdf',Path('C:/Users/Lenovo/Desktop/capstone3/docs/report/main.tex'),Path('C:/Users/Lenovo/Desktop/capstone3/docs/report/full-report-build/main.pdf')]
for name in ['bridge-supports','melt-channel']:
    p=R/name
    if p.exists():raise RuntimeError(f'Preserve existing folder: {p}')
    for d in ['snapshot','inputs','runs','derived','media','temp']: (p/d).mkdir(parents=True,exist_ok=True)
    shutil.copytree(R/'mould-simple/src',p/'snapshot/src')
    provenance=dict(source=str(R/'mould-simple/src'),source_hashes={str(x.relative_to(R/'mould-simple/src')):sha(x) for x in (R/'mould-simple/src').rglob('*') if x.is_file()},reports_before={str(x):sha(x) for x in reports},software=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()),randomness='None; deterministic lattice sampling',scope='Independent local experiment; no report edits')
    (p/'provenance.json').write_text(json.dumps(provenance,indent=2))
    build='@echo off\ncall "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat"\nif errorlevel 1 exit /b 1\n'
    build+=f'set "TEMP={p / "temp"}"\nset "TMP={p / "temp"}"\n"{R / "cuda-toolkit-12.6/bin/nvcc.exe"}" -std=c++17 -arch=sm_89 --fmad=false -O2 "{p / "scene.cu"}" -o "{p / "scene.exe"}"\nexit /b %errorlevel%\n'
    (p/'build.cmd').write_text(build)

# Protection only affects deck-internal fracture links. The support fracture law is unchanged.
p=R/'bridge-supports';core=p/'snapshot/src/mpm_core.cuh';s=core.read_text()
s=s.replace('bool broken = false;','bool broken = false;\n        bool unbreakable = false;')
s=s.replace('if (!e.broken && sqrt(d) > e.rest * (1 + c.brittleStretch))','if (!e.unbreakable && !e.broken && sqrt(d) > e.rest * (1 + c.brittleStretch))')
core.write_text(s)
h=1/64
for braced in [False,True]:
    cells={}
    def cub(lo,hi,tag):
        for i in range(lo[0],hi[0]):
            for j in range(lo[1],hi[1]):
                for k in range(lo[2],hi[2]):cells[i,j,k]=tag
    # Two four-legged trestles, lower ties and top caps.
    for xl in [12,43]:
        for x in [xl,xl+6]:
            for z in [21,40]:cub((x,16,z),(x+3,40,z+3),1)
        for y in [18,37]:
            for x in [xl,xl+6]:cub((x,y,21),(x+3,y+3,43),1)
            for z in [21,40]:cub((xl,y,z),(xl+9,y+3,z+3),1)
        if braced:
            for i in range(xl,xl+9):
                for j in range(20,38):
                    for k in range(21,43):
                        f=(j+.5-20)/18
                        yz= i<xl+3 or i>=xl+6
                        xy= k<24 or k>=40
                        on_yz=yz and min(abs(k+.5-(22.5+19*f)),abs(k+.5-(41.5-19*f)))<=1.5
                        on_xy=xy and min(abs(i+.5-(xl+1.5+6*f)),abs(i+.5-(xl+7.5-6*f)))<=1.25
                        if on_yz or on_xy:cells[i,j,k]=2
    cub((8,40,20),(56,44,44),0)
    rows=[]
    for (i,j,k),tag in sorted(cells.items()):
        # Same small geometric imperfection in both frames. It vanishes at the feet and deck.
        y=(j+.5)*h;imperfection=.0015*np.sin(np.pi*np.clip((y-.25)/.375,0,1)) if tag else 0
        x,z=(i+.5)*h,(k+.5)*h+imperfection
        base=int(tag!=0 and j<18)
        load=int(tag==0 and .375<x<.625 and z>.515625)
        rows.append([x,y,z,h**3,1000*h**3,tag,base,load])
    np.savetxt(p/'inputs'/('braced.particles.txt' if braced else 'unbraced.particles.txt'),rows,fmt='%.17g')
(p/'protocol.json').write_text(json.dumps(dict(grid=32,particle_spacing_m=h,density_kg_m3=1000,mu_Pa=1e6,bulk_Pa=5e6,fracture_stretch=.02,deck='Same thick elastic deck in both cases; internal bonds are unbreakable, support and support/deck bonds retain the common tensile stretch rule',foundation='Bottom two particle layers fixed to their reference positions; velocity and affine field zeroed after each step',loading='Gravity ramp 0 to 9.81 m/s2 over 0.4 s; extra downward force over an eccentric deck patch, ramped from 0.4 to 1.4 s then held',imperfection_m=.0015,comparison='Only diagonal braces differ. Bracing adds material. No timed fracture or removed support.',purpose='Qualitative support stability, fracture and intact-deck fall; model units, no real bridge calibration',sampling='Regular common lattice; shared points unchanged, plus braces',source_changes=['Optional unbreakable flag on deck-internal links; no change to support fracture threshold or native solver acceptance checks'],cases={q:dict(particle_count=int(np.loadtxt(p/'inputs'/f'{q}.particles.txt').shape[0]),mass_kg=float(np.loadtxt(p/'inputs'/f'{q}.particles.txt')[:,4].sum())) for q in ['unbraced','braced']}),indent=2))

p=R/'melt-channel'
length=.5;depth=.09375;width=.25;ramp_length=.09375
capacity=width*depth/2*(length-ramp_length+2*ramp_length/3)
lo=np.array([.265625,.40625,.390625]);hi=np.array([.671875,.453125,.609375])
rows=[]
for x in np.arange(lo[0]+h/2,hi[0],h):
    for y in np.arange(lo[1]+h/2,hi[1],h):
        for z in np.arange(lo[2]+h/2,hi[2],h):rows.append([x,y,z,h**3,1000*h**3])
np.savetxt(p/'inputs/block.particles.txt',rows,fmt='%.17g')
(p/'protocol.json').write_text(json.dumps(dict(geometry='One V-shaped channel with a ramped downstream end; confirmed by user',grid=32,spacing_m=h,channel=dict(x=[.25,.75],z=[.375,.625],bottom_y=.3125,rim_y=.40625,ramp_start_x=.65625,capacity_m3=capacity),initial_block=dict(lower=lo.tolist(),upper=hi.tolist(),particles=len(rows),volume_m3=len(rows)*h**3,capacity_fraction=len(rows)*h**3/capacity),density_kg_m3=1000,mu_Pa=10000,bulk_Pa=50000,viscosity_Pas=5,thermal=dict(cp_J_kg_K=100,latent_J_kg=2000,melting_K=300,conductivity_W_m_K=300,beta=0,phase_density=False),source='Unmodified mould-simple source snapshot; custom geometry, input and thermal schedule in driver',boundary='Analytic plane halfspaces form the V floor, ramp, and end/side walls. The side/end confinement continues above the rim. Overfill means material above rim, not escaped mass.',intent='Smaller melt-first body, hot hold then cooling; compare a matched initially liquid body if useful. Preserve all pilot runs.'),indent=2))
print('Prepared isolated snapshots and geometry inputs.')
