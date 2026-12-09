"""White studio surface rendering of existing BOUBOU states; no simulation.

All material points contribute to a volume-weighted Gaussian density field.
The fixed isovalue gives a graphical surface estimate, not a solver boundary.
"""
from pathlib import Path
import argparse, hashlib, json, subprocess, time
import numpy as np
from scipy.ndimage import gaussian_filter
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from PIL import Image, ImageDraw

ap=argparse.ArgumentParser()
ap.add_argument('case',type=Path);ap.add_argument('out',type=Path)
ap.add_argument('--kind',choices=['melting','bounce'],required=True)
ap.add_argument('--preview',action='store_true');ap.add_argument('--ffmpeg')
a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
raw=a.case/'raw';n=9950;fields=38
table=np.loadtxt(raw/'simulation.frames.csv',delimiter=',',skiprows=1,ndmin=2)
count=(raw/'simulation.bin').stat().st_size//(n*fields*8)
assert count==len(table)
data=np.memmap(raw/'simulation.bin',dtype='<f8',mode='r',shape=(count,n,fields))
scene=json.loads((a.case/'inputs/scene.json').read_text())
h=scene['particle_spacing_m'];dx=h/2

def surface(s):
    x=s[:,:3];lo=np.floor((x.min(0)-3*h)/dx)*dx
    dims=np.ceil((x.max(0)+3*h-lo)/dx).astype(int)+1
    # Current volume follows the saved total deformation, as in the existing
    # glacier surface reconstruction. No input state is modified.
    deform=s[:,6:15].reshape(-1,3,3)@s[:,15:24].reshape(-1,3,3)
    volume=s[:,34]*np.linalg.det(deform)
    assert np.all(volume>0) and np.isfinite(s).all()
    f=np.zeros(dims,dtype=np.float32);q=(x-lo)/dx;i=np.floor(q).astype(int);frac=q-i
    for ox in (0,1):
        for oy in (0,1):
            for oz in (0,1):
                off=np.array([ox,oy,oz]);w=np.prod(np.where(off,frac,1-frac),axis=1)
                np.add.at(f,tuple((i+off).T),w*volume/dx**3)
    f=gaussian_filter(f,.6*h/dx)
    # Hide only the display extension below the actual contact floor.
    f[:,lo[1]+np.arange(dims[1])*dx<.1875,:]=0
    grid=vtk.vtkImageData();grid.SetDimensions(*map(int,dims))
    grid.SetOrigin(*lo);grid.SetSpacing(dx,dx,dx)
    grid.GetPointData().SetScalars(numpy_to_vtk(f.ravel(order='F'),deep=True))
    iso=vtk.vtkFlyingEdges3D();iso.SetInputData(grid);iso.SetValue(0,.32)
    smooth=vtk.vtkWindowedSincPolyDataFilter();smooth.SetInputConnection(iso.GetOutputPort())
    smooth.SetNumberOfIterations(12);smooth.SetPassBand(.15);smooth.BoundarySmoothingOff()
    smooth.NormalizeCoordinatesOn()
    normals=vtk.vtkPolyDataNormals();normals.SetInputConnection(smooth.GetOutputPort())
    normals.SplittingOff();normals.ConsistencyOn();normals.Update()
    result=vtk.vtkPolyData();result.DeepCopy(normals.GetOutput());return result

width,height=1920,1080
ren=vtk.vtkRenderer();ren.SetBackground(1,1,1)
win=vtk.vtkRenderWindow();win.SetOffScreenRendering(1);win.SetSize(width,height)
win.SetMultiSamples(0);win.AddRenderer(ren)
mapper=vtk.vtkPolyDataMapper();mapper.ScalarVisibilityOff()
actor=vtk.vtkActor();actor.SetMapper(mapper);p=actor.GetProperty()
p.SetColor(.83,.32,.105);p.SetAmbient(.22);p.SetDiffuse(.70)
p.SetSpecular(.38);p.SetSpecularPower(48);p.SetInterpolationToPhong();ren.AddActor(actor)
floor=vtk.vtkPlaneSource();floor.SetOrigin(-10,.1875,-10)
floor.SetPoint1(10,.1875,-10);floor.SetPoint2(-10,.1875,10)
fm=vtk.vtkPolyDataMapper();fm.SetInputConnection(floor.GetOutputPort())
fa=vtk.vtkActor();fa.SetMapper(fm);fa.GetProperty().SetColor(1,1,1)
fa.GetProperty().SetAmbient(1);fa.GetProperty().SetDiffuse(0);ren.AddActor(fa)
ren.AutomaticLightCreationOff()
for pos,col,intensity in [((.05,1.2,1.4),(1,.96,.90),.9),((1,.7,.4),(.85,.92,1),.65),((.5,.6,-.5),(1,1,1),.45)]:
    light=vtk.vtkLight();light.SetLightTypeToSceneLight();light.SetPosition(*pos)
    light.SetFocalPoint(.5,.25,.5);light.SetColor(*col);light.SetIntensity(intensity);ren.AddLight(light)
cam=ren.GetActiveCamera();cam.SetPosition(.66,.55,1.8)
cam.SetFocalPoint(.5,.275,.5);cam.SetViewUp(0,1,0)
cam.ParallelProjectionOn();cam.SetParallelScale(.28);cam.SetClippingRange(.1,30)
basic=vtk.vtkRenderStepsPass();ssao=vtk.vtkSSAOPass();ssao.SetDelegatePass(basic)
ssao.SetRadius(.014);ssao.SetBias(.001);ssao.SetKernelSize(64);ssao.BlurOn()
ren.SetPass(ssao);ren.UseFXAAOn()
cap=vtk.vtkWindowToImageFilter();cap.SetInput(win);cap.SetInputBufferTypeToRGB();cap.ReadFrontBufferOff()
indices=sorted(set([0,count//3,2*count//3,count-1])) if a.preview else range(count)
key=set(np.argmin(abs(table[:,1]-t)) for t in np.linspace(0,table[-1,1],6))
movie=f'BOUBOU-{a.kind}-white-surface.mp4';encoder=None;posters=[];start=time.time()
if not a.preview:
    assert a.ffmpeg
    encoder=subprocess.Popen([a.ffmpeg,'-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r','40','-i','-','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(a.out/movie)],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=(a.out/'encoding.log').open('w'),creationflags=0x08000000)
for j in indices:
    mesh=surface(np.asarray(data[j]));assert mesh.GetNumberOfCells()>0
    mapper.SetInputData(mesh);win.Render();cap.Modified();cap.Update()
    rgb=vtk_to_numpy(cap.GetOutput().GetPointData().GetScalars()).reshape(height,width,3)[::-1].copy()
    if encoder:encoder.stdin.write(rgb.tobytes())
    if a.preview or j in key:
        im=Image.fromarray(rgb);im.save(a.out/f'frame-{table[j,1]:.3f}s.png')
        thumb=im.resize((640,360));ImageDraw.Draw(thumb).text((16,16),f't = {table[j,1]:.3f} s',fill='#343434');posters.append(thumb)
        if j==0:im.save(a.out/'poster.png')
    if j%10==0 or a.preview:print(f'{a.kind}: frame {j}/{count-1}, {time.time()-start:.1f}s elapsed',flush=True)
if encoder:
    encoder.stdin.close();assert encoder.wait()==0
sheet=Image.new('RGB',(1280,360*((len(posters)+1)//2)),'white')
for i,im in enumerate(posters):sheet.paste(im,((i%2)*640,(i//2)*360))
sheet.save(a.out/('preview-sequence.png' if a.preview else 'sequence.png'))
if not a.preview:
    def digest(path):
        sha=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(4*1024*1024),b''):sha.update(block)
        return sha.hexdigest()
    summary={'kind':a.kind,'particle_count':n,'saved_frames':count,'last_saved_time_s':float(table[-1,1]),'video_fps':40,'video_frames':count,'video':movie,'resolution':[width,height],'new_simulation':False,'walls_visible':False,'background':'white','method':'All saved particles, current-volume weighted trilinear density splat; Gaussian sigma 0.6 particle spacings; isovalue 0.32; 12 windowed-sinc smoothing iterations, passband 0.15. Graphical surface estimate. Floor clips display density only. No temporal interpolation.','voxel_spacing_m':dx,'source_case':str(a.case),'source_hashes':{name:digest(raw/name) for name in ['simulation.bin','simulation.frames.csv']},'versions':{'vtk':vtk.vtkVersion.GetVTKVersion(),'numpy':np.__version__},'render_wall_seconds':time.time()-start}
    (a.out/'render-summary.json').write_text(json.dumps(summary,indent=2))
win.Finalize()
