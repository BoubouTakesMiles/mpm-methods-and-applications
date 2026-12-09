"""Render the saved particles and the exact faceted contact geometry."""
from pathlib import Path
import json, sys
import numpy as np
from scipy.ndimage import gaussian_filter
import vtk
from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
from PIL import Image,ImageDraw,ImageFont

R=Path(__file__).resolve().parent
P=json.loads((R/'protocol.json').read_text())
FONT=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',21)
SMALL=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',15)

def load(name):
    p=R/'runs'/name
    s=dict(line.split('=',1) for line in p.with_suffix('.status.txt').read_text().splitlines())
    t=np.loadtxt(p.with_suffix('.frames.csv'),delimiter=',',skiprows=1,ndmin=2)[:,1]
    a=np.memmap(p.with_suffix('.bin'),dtype='<f8',mode='r').reshape(len(t),int(s['particles']),38)
    return a,t,s

def poly(points,faces=None):
    p=vtk.vtkPolyData();pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(np.asarray(points,dtype=float),deep=True));p.SetPoints(pts)
    if faces is not None:
        cells=vtk.vtkCellArray()
        for f in faces:
            cells.InsertNextCell(len(f))
            for i in f:cells.InsertCellPoint(int(i))
        p.SetPolys(cells)
    return p

def actor(p,color,opacity=1):
    m=vtk.vtkPolyDataMapper();m.SetInputData(p);m.ScalarVisibilityOff()
    a=vtk.vtkActor();a.SetMapper(m);a.GetProperty().SetColor(*color);a.GetProperty().SetOpacity(opacity)
    return a

def ring(x,r):
    angle=(np.arange(64)+.5)*2*np.pi/64
    rr=r/np.cos(np.pi/64)
    return np.column_stack([np.full(64,x),.4375+rr*np.cos(angle),.5+rr*np.sin(angle)])

def disk_geometry(x):
    points=np.concatenate([ring(x-.015625,.1875),ring(x-.015625,.0625),ring(x+.015625,.1875),ring(x+.015625,.0625)])
    faces=[]
    for i in range(64):
        j=(i+1)%64
        faces.extend([[i,j,64+j,64+i],[128+i,192+i,192+j,128+j],
                      [i,128+i,128+j,j],[64+i,64+j,192+j,192+i]])
    return poly(points,faces)

def shell_geometry():
    points=np.concatenate([ring(.1875,.1875),ring(.8125,.1875)])
    faces=[[i,(i+1)%64,64+(i+1)%64,64+i] for i in range(64)]
    return poly(points,faces)

def edge_ring(x,r):
    p=poly(ring(x,r));lines=vtk.vtkCellArray();lines.InsertNextCell(65)
    for i in range(65):lines.InsertCellPoint(i%64)
    p.SetLines(lines);a=actor(p,(.28,.34,.42),.75);a.GetProperty().SetLineWidth(1.5);return a

def fluid_surface(f):
    h=1/64;dx=h/2;x=f[:,:3];lo=x.min(0)-2*h;hi=x.max(0)+2*h;dims=np.ceil((hi-lo)/dx).astype(int)+1
    field=np.zeros(dims);ix=np.rint((x-lo)/dx).astype(int)
    np.add.at(field,tuple(ix.T),f[:,34]/dx**3)
    field=gaussian_filter(field,.85)
    grid=vtk.vtkImageData();grid.SetDimensions(*map(int,dims));grid.SetOrigin(*lo);grid.SetSpacing(dx,dx,dx)
    grid.GetPointData().SetScalars(numpy_to_vtk(field.ravel(order='F'),deep=True))
    iso=vtk.vtkFlyingEdges3D();iso.SetInputData(grid);iso.SetValue(0,.35);iso.Update()
    normals=vtk.vtkPolyDataNormals();normals.SetInputData(iso.GetOutput());normals.SetFeatureAngle(65);normals.Update()
    p=vtk.vtkPolyData();p.DeepCopy(normals.GetOutput());return p

def main():
    setup_only='--setup-only' in sys.argv
    datasets=[load(c['id']+'-v2' if setup_only else c.get('run_id',c['id'])) for c in P['cases']]
    if setup_only:datasets=[(a[:1],t[:1],s) for a,t,s in datasets]
    assert np.array_equal(datasets[0][1],datasets[1][1])
    times=datasets[0][1];indices=np.unique(np.linspace(0,len(times)-1,min(91,len(times))).astype(int))
    windows=[];renderers=[]
    for variant in (0,1):
        ren=vtk.vtkRenderer();ren.SetBackground(.955,.969,.984);ren.SetUseDepthPeeling(1)
        win=vtk.vtkRenderWindow();win.SetOffScreenRendering(1);win.SetSize(720,540);win.SetMultiSamples(0);win.SetAlphaBitPlanes(1);win.AddRenderer(ren)
        cam=ren.GetActiveCamera();cam.SetFocalPoint(.5,.4375,.5);cam.SetPosition(1.48,1.03,1.80);cam.SetViewUp(0,1,0);cam.ParallelProjectionOn();cam.SetParallelScale(.37)
        ren.AddActor(actor(shell_geometry(),(.40,.46,.52),.10))
        for x in (.1875,.8125):
            ren.AddActor(actor(poly(ring(x,.1875),[list(range(64))]),(.45,.51,.58),.08));ren.AddActor(edge_ring(x,.1875))
        if variant:
            for x in (.390625,.609375):
                ren.AddActor(actor(disk_geometry(x),(.50,.55,.59),.62))
                for xx in (x-.015625,x+.015625):ren.AddActor(edge_ring(xx,.0625))
        windows.append(win);renderers.append(ren)
    for style in ('surface','points'):
        images=[];previous=[None,None]
        for j in indices:
            panels=[]
            for variant,(a,t,status) in enumerate(datasets):
                ren=renderers[variant];win=windows[variant];f=np.asarray(a[j])
                if previous[variant]:ren.RemoveActor(previous[variant])
                if style=='surface':act=actor(fluid_surface(f),(.10,.46,.82));act.GetProperty().SetSpecular(.25);act.GetProperty().SetSpecularPower(22)
                else:
                    m=vtk.vtkPointGaussianMapper();m.SetInputData(poly(f[:,:3]));m.SetScaleFactor((1/64)*.19);m.EmissiveOff()
                    m.SetSplatShaderCode('//VTK::Color::Impl\n float d=dot(offsetVCVSOutput.xy,offsetVCVSOutput.xy); if(d>1.0){discard;} ambientColor*=0.3+0.7*sqrt(1.0-d);')
                    act=vtk.vtkActor();act.SetMapper(m);act.GetProperty().SetColor(.10,.46,.82)
                ren.AddActor(act);previous[variant]=act;ren.ResetCameraClippingRange();win.Render()
                capture=vtk.vtkWindowToImageFilter();capture.SetInput(win);capture.ReadFrontBufferOff();capture.Update()
                pixels=vtk_to_numpy(capture.GetOutput().GetPointData().GetScalars()).reshape(540,720,-1)
                im=Image.fromarray(np.flipud(pixels).copy()).convert('RGB');draw=ImageDraw.Draw(im)
                draw.rectangle((0,0,720,76),fill='#f3f7fb');draw.text((18,12),'No baffles' if variant==0 else 'Two disks with central holes',font=FONT,fill='#17314d')
                stage='Before braking' if t[j]<.4 else 'Braking: 2 m/s²  →' if t[j]<.9-1e-12 else 'After braking'
                draw.text((18,44),f't = {t[j]:.2f} s  |  {stage}',font=SMALL,fill='#37536f')
                draw.rectangle((0,480,720,540),fill='#f3f7fb')
                label='Reconstructed liquid surface; display only' if style=='surface' else 'Saved simulation particles'
                draw.text((18,490),label,font=SMALL,fill='#37536f');draw.text((18,514),'Equal liquid mass: 31.74 kg  |  Illustrative, unvalidated model',font=SMALL,fill='#37536f')
                panels.append(im)
            paired=Image.new('RGB',(1440,540),'white');paired.paste(panels[0],(0,0));paired.paste(panels[1],(720,0));images.append(paired)
        if setup_only:images[0].save(R/'media'/f'setup-{style}.png')
        else:
            images[0].save(R/'media'/f'comparison-{style}.gif',save_all=True,append_images=images[1:],duration=[90]*(len(images)-1)+[1200],loop=0,optimize=False)
            for name,target in [('initial',0),('braking-end',.9),('late',1.5),('final',3.)]:
                k=int(np.argmin(abs(times[indices]-target)));images[k].save(R/'media'/f'{style}-{name}.png')
        for ren,act in zip(renderers,previous):ren.RemoveActor(act)
        print('Rendered',style,flush=True)
    for win in windows:win.Finalize()
    manifest=dict(display_frames=len(indices),source_frames=len(times),saved_time_s=[float(times[0]),float(times[-1])],
        surface='Volume-weighted occupancy on h/2 voxels, Gaussian sigma .85 voxels, isovalue .35. Display reconstruction only.',geometry='Same 64-sided shell and disk polygons as contact. Shell and flat caps transparent for visibility.',
        playback='90 ms per displayed frame plus final hold; actual simulation time labelled.',vtk=vtk.vtkVersion.GetVTKVersion(),python=sys.version,numpy=np.__version__)
    (R/'media'/('setup-manifest.json' if setup_only else 'manifest.json')).write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
