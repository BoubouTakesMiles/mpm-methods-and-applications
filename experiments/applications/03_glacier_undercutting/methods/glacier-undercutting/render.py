"""Render saved states; solid particle domains and reconstructed liquid surfaces."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.ndimage import gaussian_filter
import vtk
from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
from PIL import Image,ImageDraw,ImageFont
from dataio import read_states

R=Path(__file__).resolve().parent
P=json.loads((R/'protocol.json').read_text())
arg=argparse.ArgumentParser();arg.add_argument('--cases',nargs='+',default=['sliding-warm','sliding-control']);arg.add_argument('--preview',action='store_true');arg.add_argument('--end-time',type=float);arg.add_argument('--suffix',default='');args=arg.parse_args()
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
data=[]
for name in args.cases:
    c=next(c for c in P['cases'] if c['id']==name);n=c['particle_count'];d=R/'runs'/name
    a,ph,t=read_states(d,c)
    if args.end_time is not None:
        keep=t<=args.end_time+1e-10;a=a[keep];ph=ph[keep];t=t[keep]
    data.append((c,a,ph,t))
end=min(t[-1] for c,a,ph,t in data)
indices=np.unique(np.linspace(0,min(len(a) for c,a,ph,t in data)-1,61).astype(int))
if args.preview:indices=np.array([len(data[0][1])-1])

def poly(x,faces=None):
    p=vtk.vtkPolyData();pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(np.ascontiguousarray(x,dtype=float),deep=True));p.SetPoints(pts)
    if faces is not None:
        cells=vtk.vtkCellArray()
        for face in faces:
            cells.InsertNextCell(len(face))
            for i in face:cells.InsertCellPoint(int(i))
        p.SetPolys(cells)
    return p
def actor(p,color,alpha=1):
    m=vtk.vtkPolyDataMapper();m.SetInputData(p);m.ScalarVisibilityOff();a=vtk.vtkActor();a.SetMapper(m)
    a.GetProperty().SetColor(*color);a.GetProperty().SetOpacity(alpha);return a
def cubes(frame,mask):
    ids=np.flatnonzero(mask)
    corners=np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]],dtype=float)/96
    faces=np.array([[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]])
    transforms=frame[ids,6:15].reshape(-1,3,3)@frame[ids,15:24].reshape(-1,3,3)
    points=frame[ids,None,:3]+np.einsum('nij,kj->nki',transforms,corners)
    return poly(points.reshape(-1,3),(faces[None,:,:]+8*np.arange(len(ids))[:,None,None]).reshape(-1,4))
def liquid(x,vol,reference,sides):
    h=P['spacing_m'];dx=h/2;maxh=float(np.cbrt(reference).max());lo=x.min(0)-2*maxh;hi=x.max(0)+2*maxh;dims=np.ceil((hi-lo)/dx).astype(int)+1
    f=np.zeros(dims);idx=np.rint((x-lo)/dx).astype(int);scales=np.round(np.cbrt(reference),8)
    for scale in np.unique(scales):
        keep=scales==scale;part=np.zeros(dims);np.add.at(part,tuple(idx[keep].T),vol[keep]/dx**3)
        f+=gaussian_filter(part,.6*scale/dx)
    # Clip only the display reconstruction to the actual fixed basin planes.
    xx=lo[0]+np.arange(dims[0])*dx;yy=lo[1]+np.arange(dims[1])*dx;zz=lo[2]+np.arange(dims[2])*dx
    f[(xx<.375)|(xx>.75),:,:]=0;f[:,yy<.25,:]=0
    f[:,:,(zz<sides[0])|(zz>sides[1])]=0
    grid=vtk.vtkImageData();grid.SetDimensions(*map(int,dims));grid.SetOrigin(*lo);grid.SetSpacing(dx,dx,dx)
    grid.GetPointData().SetScalars(numpy_to_vtk(f.ravel(order='F'),deep=True))
    iso=vtk.vtkFlyingEdges3D();iso.SetInputData(grid);iso.SetValue(0,.32);iso.Update()
    norm=vtk.vtkPolyDataNormals();norm.SetInputData(iso.GetOutput());norm.Update()
    result=vtk.vtkPolyData();result.DeepCopy(norm.GetOutput());return result
def box(center,length,color):
    c=vtk.vtkCubeSource();c.SetCenter(*center);c.SetXLength(length[0]);c.SetYLength(length[1]);c.SetZLength(length[2]);c.Update();return actor(c.GetOutput(),color)
renderers=[]
for c,a,ph,t in data:
    ren=vtk.vtkRenderer();ren.SetBackground(.965,.976,.988);ren.SetUseDepthPeeling(1);ren.SetMaximumNumberOfPeels(100)
    win=vtk.vtkRenderWindow();win.SetOffScreenRendering(1);win.SetSize(700,620);win.SetMultiSamples(0);win.SetAlphaBitPlanes(1);win.AddRenderer(ren)
    ren.AddActor(box((.4375,.22,11/24),(.125,.06,.25),(.52,.56,.60)))
    basin_width=c.get('side_bounds_m',[5/12,.5]);width=basin_width[1]-basin_width[0]
    ren.AddActor(box((.56,.245,11/24),(.43,.01,width+.015),(.73,.76,.79)))
    cam=ren.GetActiveCamera();cam.SetFocalPoint(.55,.43,11/24);cam.SetPosition(1.05,.75,1.85);cam.SetViewUp(0,1,0);cam.ParallelProjectionOn();cam.SetParallelScale(.30)
    renderers.append((ren,win))
for style in ['particles','graphics']:
    frames=[];previous=[[] for _ in data]
    for q in indices:
        panels=[]
        for k,(c,a,ph,t) in enumerate(data):
            j=min(q,len(a)-1);f=a[j];ni=c['initial_ice_count'];ids=np.arange(len(f));ren,win=renderers[k]
            for act in previous[k]:ren.RemoveActor(act)
            acts=[]
            if style=='particles':
                for mask,color in [(ids>=ni,(.25,.64,.79)),((ids<ni)&(f[:,25]==1),(.94,.51,.22)),((ids<ni)&(f[:,25]==0),(.10,.28,.48))]:
                    if not mask.any():continue
                    sphere=vtk.vtkSphereSource();sphere.SetRadius(P['spacing_m']*.16);sphere.SetThetaResolution(8);sphere.SetPhiResolution(8)
                    m=vtk.vtkGlyph3DMapper();m.SetInputData(poly(f[mask,:3]));m.SetSourceConnection(sphere.GetOutputPort());m.ScalingOff();m.ScalarVisibilityOff()
                    act=vtk.vtkActor();act.SetMapper(m);act.GetProperty().SetColor(*color);act.GetProperty().SetAmbient(.3);acts.append(act)
            else:
                solid=f[:,25]==0;water=~solid
                if solid.any():acts.append(actor(cubes(f,solid),(.13,.33,.54)))
                if water.any():acts.append(actor(liquid(f[water,:3],ph[j,water,2],ph[j,water,1],c.get('side_bounds_m',[5/12,.5])),(.24,.64,.79),.32))
            for act in acts:ren.AddActor(act)
            previous[k]=acts;win.Render()
            capture=vtk.vtkWindowToImageFilter();capture.SetInput(win);capture.SetInputBufferTypeToRGB();capture.ReadFrontBufferOff();capture.Update()
            out=capture.GetOutput();w,h,_=out.GetDimensions();pixels=vtk_to_numpy(out.GetPointData().GetScalars()).reshape(h,w,3)[::-1]
            im=Image.fromarray(pixels.copy());draw=ImageDraw.Draw(im)
            title='Warm-water undercutting' if c['heating'] else 'Same scene: no heat transfer'
            draw.text((20,15),title,fill='#203040',font=font)
            draw.text((20,47),f't = {t[j]:.3f} s  |  solid ice: {(f[:ni,25]==0).sum()} / {ni}',fill='#34495a',font=small)
            draw.text((20,590),'Particles: navy = solid ice; orange = melted ice; blue = initial water' if style=='particles' else 'Solid particle domains; liquid surface reconstructed for display',fill='#526476',font=small)
            panels.append(im)
        image=Image.new('RGB',(700*len(panels),620),'white')
        for i,im in enumerate(panels):image.paste(im,(700*i,0))
        frames.append(image)
    suffix=('-preview' if args.preview else '')+args.suffix
    frames[-1].save(R/'media'/f'{style}{suffix}-final.png')
    if not args.preview:
        frames[0].save(R/'media'/f'{style}{suffix}.gif',save_all=True,append_images=frames[1:],duration=120,loop=0)
        chosen=[int(np.argmin(np.abs(data[0][3][indices]-time))) for time in [0,.35,.55,1.2]]
        sheet=Image.new('RGB',(700*len(data),620*len(chosen)),'white')
        for row,i in enumerate(chosen):sheet.paste(frames[i],(0,620*row))
        sheet.save(R/'media'/f'{style}{suffix}-sequence.png')
    print('Rendered',style,len(frames),flush=True)
    for k,(ren,win) in enumerate(renderers):
        for act in previous[k]:ren.RemoveActor(act)
(R/'derived/render-environment.json').write_text(json.dumps(dict(vtk=vtk.vtkVersion.GetVTKVersion(),numpy=np.__version__,scene_source='Saved simulation states',styles=['Particle centres','Deformed solid particle domains and reconstructed liquid surface']),indent=2))
