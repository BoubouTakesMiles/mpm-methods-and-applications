from pathlib import Path
import sys,json,argparse
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray,vtk_to_numpy
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parent
a=argparse.ArgumentParser();a.add_argument('family');a.add_argument('names',nargs='+');a.add_argument('--preview',action='store_true');a.add_argument('--frames',type=int,default=61);args=a.parse_args();p=R/args.family;bridge=args.family=='bridge-supports'
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',23);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
data=[];metadata={}
for name in args.names:
    d=p/'runs'/name;rec=json.loads((d/'run.json').read_text());metadata[name]=rec;q=np.loadtxt(p/'inputs'/f'{rec["case"]}.particles.txt',ndmin=2);f=np.loadtxt(d/'simulation.frames.csv',delimiter=',',skiprows=1,ndmin=2)
    size=(d/'simulation.bin').stat().st_size//(q.shape[0]*38*8);s=np.memmap(d/'simulation.bin',dtype='<f8',mode='r',shape=(size,q.shape[0],38));data.append((name,q,f[:size],s))
shared_times=set(np.round(data[0][2][:,1],12))
for name,q,f,s in data[1:]:shared_times.intersection_update(np.round(f[:,1],12))
end=max(shared_times);times=[end] if args.preview else np.linspace(0,end,args.frames)
def poly(points,faces=None,colors=None):
    obj=vtk.vtkPolyData();pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(np.ascontiguousarray(points,dtype=float),deep=True));obj.SetPoints(pts)
    if faces is not None:
        fa=np.asarray(faces,dtype=np.int64);cells=vtk.vtkCellArray();arr=np.column_stack([np.full(len(fa),fa.shape[1]),fa]).ravel();cells.SetCells(len(fa),numpy_to_vtkIdTypeArray(arr,deep=True));obj.SetPolys(cells)
    if colors is not None:obj.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(colors,dtype=np.uint8),deep=True,array_type=vtk.VTK_UNSIGNED_CHAR))
    return obj
def actor(obj,color=(.5,.5,.5),alpha=1):
    mapper=vtk.vtkPolyDataMapper();mapper.SetInputData(obj)
    if obj.GetPointData().GetScalars() is None:mapper.ScalarVisibilityOff()
    ac=vtk.vtkActor();ac.SetMapper(mapper);ac.GetProperty().SetColor(*color);ac.GetProperty().SetOpacity(alpha);return ac
def box(c,size,color):
    src=vtk.vtkCubeSource();src.SetCenter(*c);src.SetXLength(size[0]);src.SetYLength(size[1]);src.SetZLength(size[2]);src.Update();return actor(src.GetOutput(),color)
corners=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])*.5
faces=np.array([[0,1,2,3],[4,7,6,5],[0,4,5,1],[3,2,6,7],[0,3,7,4],[1,5,6,2]])
def particles(state,q,style):
    xyz=state[:,:3];N=len(xyz)
    if bridge:
        colors=np.array([[45,114,183],[220,112,47],[60,153,104]],dtype=np.uint8)[q[:,5].astype(int)];colors[q[:,6]>0]=[75,82,93]
    else:
        frac=np.clip(state[:,36]/2000,0,1)[:,None];colors=((1-frac)*np.array([71,112,208])+frac*np.array([245,137,48])).astype(np.uint8)
    if style=='particles':
        src=vtk.vtkSphereSource();src.SetRadius(.0032 if bridge else .0027);src.SetThetaResolution(6);src.SetPhiResolution(6);m=vtk.vtkGlyph3DMapper();m.SetInputData(poly(xyz,colors=colors));m.SetSourceConnection(src.GetOutputPort());m.ScalingOff();ac=vtk.vtkActor();ac.SetMapper(m);return ac
    F=state[:,6:15].reshape(-1,3,3)@state[:,15:24].reshape(-1,3,3);h=state[:,34]**(1/3)
    points=xyz[:,None,:]+np.einsum('nij,kj->nki',F,corners)*h[:,None,None]*.92
    fa=(faces[None,:,:]+np.arange(N)[:,None,None]*8).reshape(-1,4)
    return actor(poly(points.reshape(-1,3),fa,np.repeat(colors,8,axis=0)))
def mould():
    # Display exact halfspace floor inside the specified rim rectangle.
    xs=np.linspace(.25,.75,65);zs=np.linspace(.375,.625,33);points=[]
    for x in xs:
        for z in zs:points.append([x,max(.3125+.75*abs(z-.5),.3125+x-.65625),z])
    fa=[]
    for i in range(len(xs)-1):
        for j in range(len(zs)-1):k=i*len(zs)+j;fa.append([k,k+1,k+len(zs)+1,k+len(zs)])
    return actor(poly(points,fa),(.52,.57,.62),.28)
w,h=640,520;render=[]
for name,q,f,s in data:
    ren=vtk.vtkRenderer();ren.SetBackground(.965,.977,.99);ren.SetViewport(0,.13,1,.88);win=vtk.vtkRenderWindow();win.SetOffScreenRendering(1);win.SetSize(w,h);win.SetMultiSamples(0);win.AddRenderer(ren)
    cam=ren.GetActiveCamera();cam.SetViewUp(0,1,0);cam.ParallelProjectionOn()
    if bridge:
        cam.SetFocalPoint(.5,.42,.5);cam.SetPosition(1.08,.78,1.68);cam.SetParallelScale(.39)
        if (metadata[name].get('boundary_geometry') or {}).get('type')=='plane':
            height=metadata[name]['boundary_geometry']['height_y'];ren.AddActor(box((.5,height-.01,.5),(.9,.02,.65),(.74,.77,.80)))
            for x in [.2578125,.7421875]:
                pts=[[x-.0859375,height+.0001,.3125],[x+.0859375,height+.0001,.3125],[x+.0859375,height+.0001,.6875],[x-.0859375,height+.0001,.6875]]
                ren.AddActor(actor(poly(pts,[[0,1,2,3]]),(.60,.64,.70)))
        elif metadata[name]['case'].endswith('-rigid'):
            ren.AddActor(box((.5,.115,.5),(.9,.02,.65),(.74,.77,.80)))
            for x in [.2578125,.7421875]:ren.AddActor(box((x,.203125,.5),(.171875,.15625,.375),(.60,.64,.70)))
        else:
            ren.AddActor(box((.5,.24,.5),(.9,.02,.65),(.74,.77,.80)))
            for x in [.2578125,.7421875]:
                pts=[[x-.0859375,.2501,.3125],[x+.0859375,.2501,.3125],[x+.0859375,.2501,.6875],[x-.0859375,.2501,.6875]]
                ren.AddActor(actor(poly(pts,[[0,1,2,3]]),(.60,.64,.70)))
    else:
        cam.SetFocalPoint(.50,.375,.5);cam.SetPosition(1.05,.84,1.10);cam.SetParallelScale(.25);ren.AddActor(mould())
        for x in [.25,.75]:ren.AddActor(box((x,.36,.5),(.008,.10,.25),(.65,.69,.74)))
        # Rim lines locate intended maximum fill height; walls remain analytic in simulation.
        pts=[[.25,.40625,.375],[.75,.40625,.375],[.75,.40625,.625],[.25,.40625,.625]]
        pp=poly(pts);lines=vtk.vtkCellArray()
        for i in range(4):lines.InsertNextCell(2);lines.InsertCellPoint(i);lines.InsertCellPoint((i+1)%4)
        pp.SetLines(lines);ac=actor(pp,(.15,.23,.30));ac.GetProperty().SetLineWidth(2);ren.AddActor(ac)
    render.append((ren,win))
images=[]
for time in times:
    combined=Image.new('RGB',(w*len(data),2*h),'white')
    for column,(name,q,f,s) in enumerate(data):
        j=int(np.argmin(abs(f[:,1]-time)));state=s[j];ren,win=render[column]
        for row,style in enumerate(['particles','cells']):
            ac=particles(state,q,style);ren.AddActor(ac);win.Render();cap=vtk.vtkWindowToImageFilter();cap.SetInput(win);cap.SetInputBufferTypeToRGB();cap.ReadFrontBufferOff();cap.Update();im=cap.GetOutput();px=vtk_to_numpy(im.GetPointData().GetScalars()).reshape(h,w,3)[::-1].copy();panel=Image.fromarray(px);d=ImageDraw.Draw(panel);d.rectangle((0,0,w,61),fill='#f6f9fc');d.rectangle((0,h-67,w,h),fill='#f6f9fc')
            title=name.replace('-fine','').replace('-rigid','').replace('-slab','').replace('-load300','').replace('-',' ').capitalize();d.text((16,12),title,font=font,fill='#203347');d.text((16,44),f't = {f[j,1]:.3f} s',font=small,fill='#435569')
            if bridge:legend='Blue: intact deck | orange: supports | green: braces'
            else:legend='Blue: 0% melted | orange: 100% | outline: rim'
            d.text((16,h-45),legend,font=small,fill='#40536a');d.text((16,h-23),'Saved particle centres' if row==0 else 'Deformed material cells from saved F and Fp',font=small,fill='#52657a')
            combined.paste(panel,(w*column,h*row));ren.RemoveActor(ac)
    images.append(combined)
label='__'.join(args.names);images[-1].save(p/'media'/f'{label}-final.png')
if not args.preview:
    images[0].save(p/'media'/f'{label}.gif',save_all=True,append_images=images[1:],duration=90,loop=0)
    chosen=np.linspace(0,len(images)-1,4).astype(int);sheet=Image.new('RGB',(w*len(data),h*len(chosen)),'white')
    for row,k in enumerate(chosen):sheet.paste(images[k].crop((0,h,w*len(data),2*h)),(0,row*h))
    sheet.save(p/'media'/f'{label}-sequence.png')
print(f'Rendered {label} through {end:g} s; {len(times)} frames',flush=True)
