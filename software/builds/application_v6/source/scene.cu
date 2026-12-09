#include "src/mpm_core.cuh"
using O=objects::Object;
int geometryOption=0;
double ramp(double t,double a,double b){return fmax(0.,fmin(1.,(t-a)/(b-a)));}
V scoopOffset(double t){return V{{.14*ramp(t,.4,1.2)-.14*ramp(t,1.8,2.6),.20*ramp(t,1.2,1.8),0}};}
std::vector<O> scene(int family,int variant,double t,double dt){
 std::vector<O> out;
 auto box=[&](V centre,V half){O o;o.kind=1;for(int j=0;j<3;j++){o.center[j]=centre[j];o.size[j]=half[j];}out.push_back(o);};
 auto plane=[&](int axis,double x,double normal){O o;o.center[axis]=x;o.normal[axis]=normal;out.push_back(o);};
 auto shift=[&](size_t start,V d,V end){for(size_t i=start;i<out.size();i++){for(int j=0;j<3;j++){out[i].center[j]+=d[j];out[i].velocity[j]=(end[j]-d[j])/dt;}out[i].motionStart=t;out[i].motionEnd=t+dt;}};
 if(family==0&&(variant==2||t<6)){plane(0,.3125,1);plane(0,.53125,-1);plane(2,.3125,1);plane(2,.53125,-1);box(V{{.484375,.34375,.484375}},V{{.046875,.09375,.046875}});}
 if(family==1){size_t start=out.size();box(V{{.24,.2575,.5}},V{{.08,.0075,.105}});box(V{{.165,.325,.5}},V{{.005,.06,.105}});box(V{{.24,.325,.4}},V{{.08,.06,.005}});box(V{{.24,.325,.6}},V{{.08,.06,.005}});shift(start,scoopOffset(t),scoopOffset(t+dt));}
 if(family==2){
  plane(0,.3,1);out.back().center[0]+=.10*ramp(t,.2,2.2);out.back().velocity[0]=.10*(ramp(t+dt,.2,2.2)-ramp(t,.2,2.2))/dt;out.back().motionStart=t;out.back().motionEnd=t+dt;
  box(V{{.475,.46,.5}},V{{.175,.0225,.15}});box(V{{.475,.34375,.35}},V{{.175,.09375,.025}});box(V{{.475,.34375,.65}},V{{.175,.09375,.025}});
  box(V{{.625,.40625,.5}},V{{.025,.03125,.125}});box(V{{.625,.265625,.5}},V{{.025,.015625,.125}});
  box(V{{.625,.328125,.4140625}},V{{.025,.046875,.0390625}});box(V{{.625,.328125,.5859375}},V{{.025,.046875,.0390625}});
  // Receiving tray keeps the extrudate inside this finite computational domain.
  plane(0,.9,-1);plane(2,.125,1);plane(2,.875,-1);
 }
 if(family==3){plane(0,.1875,1);plane(0,.8125,-1);plane(2,.40625,1);plane(2,.59375,-1);if(variant){box(V{{.4,.4375,.5}},V{{.015625,.125,.0625}});box(V{{.6,.4375,.5}},V{{.015625,.125,.0625}});}}
 if(family==4){O o;o.kind=4;o.center=objects::Vec{{.75-.57*ramp(t,.2,2.6),.375,.5}};o.size=objects::Vec{{.078125,.10,0}};o.velocity[0]=-.57*(ramp(t+dt,.2,2.6)-ramp(t,.2,2.6))/dt;o.motionStart=t;o.motionEnd=t+dt;out.push_back(o);}
 if(family==0&&geometryOption==1&&out.size()==5)out.pop_back();
 if(family==2&&geometryOption==3){out[0].center[0]=.3;out[0].velocity[0]=0;}
 if(family==2&&geometryOption==2)for(size_t i=1;i<8;i++)out[i].sticky=1;
 return out;
}
void save(std::ofstream&out,const std::vector<Particle>&p){for(auto&a:p){double r[38];int j=0;for(double v:a.x.a)r[j++]=v;for(double v:a.v.a)r[j++]=v;for(double v:a.f.a)r[j++]=v;for(double v:a.fp.a)r[j++]=v;for(double v:a.affine.a)r[j++]=v;r[j++]=a.mass;r[j++]=a.volume;r[j++]=a.phase;r[j++]=a.enthalpy;r[j++]=a.spray;out.write((char*)r,sizeof(r));}out.flush();}
void geometry(std::ofstream&out,const std::vector<O>&os,double t){out<<std::setprecision(17)<<"{\"time\":"<<t<<",\"objects\":[";for(size_t i=0;i<os.size();i++){if(i)out<<',';auto&o=os[i];out<<"{\"kind\":"<<o.kind<<",\"center\":["<<o.center[0]<<','<<o.center[1]<<','<<o.center[2]<<"],\"size\":["<<o.size[0]<<','<<o.size[1]<<','<<o.size[2]<<"],\"normal\":["<<o.normal[0]<<','<<o.normal[1]<<','<<o.normal[2]<<"]}";}out<<"]}\n";out.flush();}
void contactCheck(){
 O plane;plane.normal[0]=1;plane.velocity[0]=.1;plane.motionEnd=1;objects::Vec x{{.06,.5,.5}},v{};objects::Stats f{},o{};
 if(!objects::advance(x,v,1,.01,1,0,&plane,1,-1,false,f,o))throw std::runtime_error("moving plane failed");
 if(fabs(x[0]-.11)>1e-8||fabs(v[0]-.1)>1e-8)throw std::runtime_error("moving plane position/velocity mismatch");
 O staticPlane;staticPlane.normal[0]=1;x=objects::Vec{{.06,.5,.5}};v=objects::Vec{{-.1,0,0}};
 if(!objects::advance(x,v,1,.01,1,0,&staticPlane,1,-1,false,f,o)||fabs(x[0]-.01)>1e-8||fabs(v[0])>1e-8)throw std::runtime_error("static plane regression");
 O cylinder;cylinder.kind=4;cylinder.center=objects::Vec{{.5,.5,.5}};cylinder.size=objects::Vec{{.1,.2,0}};auto d=objects::distance(cylinder,objects::Vec{{.7,.5,.5}});if(fabs(d.value-.1)>1e-10||fabs(d.normal[0]-1)>1e-10)throw std::runtime_error("cylinder axis mapping failed");
 std::cout<<"Moving plane, static plane and cylinder checks passed\n";
}
int main(int argc,char**argv){
 try{contactCheck();}catch(const std::exception&e){std::cerr<<e.what();return 2;}
 if(argc==2&&std::string(argv[1])=="--check")return 0;if(argc!=3)return 2;
 int family,variant,n,steps,stride,transfer,mechanics,heatMode;double dt,viscosity,thermalBeta;std::ifstream input(argv[1]);input>>family>>variant>>n>>dt>>steps>>stride>>viscosity>>transfer>>thermalBeta>>mechanics>>heatMode>>geometryOption;if(!input)return 2;int singlePressure=0;input>>singlePressure;std::string prefix=argv[2];
 Params c;c.n=n;c.tn=n;c.floor=.25;c.mu=5000;c.bulk=50000;c.k=0;c.cp=100;c.latent=2000;c.tm=300;c.transfer[0]=0;c.transfer[1]=1;c.picFraction[1]=.05;
 if(family==0){c.k=variant?0:300;c.ambient=330;c.plate=330;c.mu=10000;}
 if(family==1){c.mu=1000;c.bulk=10000;c.viscosity=variant?50:0;}
 if(family==2){c.viscosity=variant?50:5;}
 if(family==3){c.viscosity=0;c.bulk=555555.5555555556;}
 if(family==4&&variant==0){c.thetaC=.999999;c.thetaS=1000000;}
 c.viscosity=viscosity;c.beta=thermalBeta;c.experimentTransfer=transfer;c.experimentSinglePressure=singlePressure==1;c.experimentGridOnly=singlePressure==2;c.diagnosticStride=stride;
 if(transfer>=0){c.transfer[1]=transfer==0?0:1;c.picFraction[1]=transfer==2?.03:1.;}
 // Use the existing integrated solver's default wall treatment. The optional
 // solid-only wall solve is not maintained inside its coupled bulk iterations.
 c.solidWallContact=false;c.materialGridContact=false;
 auto os=scene(family,variant,0,dt);c.objectCount=os.size();CHECK(cudaMemcpyToSymbol(sceneObjects,os.data(),os.size()*sizeof(O)));
 std::vector<Particle> p;double h=.5/n;
 auto add=[&](double x,double y,double z,int phase){Particle a{};a.x=V{{x,y,z}};a.f=eye();a.fp=eye();a.volume=h*h*h;a.mass=1000*a.volume;a.phase=phase;a.enthalpy=phase?3000:-1000;p.push_back(a);};
 auto safe=[&](V x){if(x[1]-.25<h*.5-1e-9)return false;for(auto&o:os)if(objects::distance(o,objects::Vec{{x[0],x[1],x[2]}}).value<h*.5-1e-9)return false;return true;};
 auto cuboid=[&](V lo,V hi,int phase){for(double x=lo[0]+h/2;x<hi[0]-1e-9;x+=h)for(double y=lo[1]+h/2;y<hi[1]-1e-9;y+=h)for(double z=lo[2]+h/2;z<hi[2]-1e-9;z+=h){if(!safe(V{{x,y,z}}))throw std::runtime_error("Initial geometry overlap");add(x,y,z,phase);}};
 if(family==0)cuboid(V{{.34375,.46875,.34375}},V{{.5,.625,.5}},variant==2?1:0);
 if(family==1){for(double x=.3125+h/2;x<.6875;x+=h)for(double y=.25+h/2;y<.4375;y+=h)for(double z=.3125+h/2;z<.6875;z+=h)if(hypot(x-.5,z-.5)<.18*(1-(y-.25)/.18)&&safe(V{{x,y,z}}))add(x,y,z,variant);}
 if(family==2){if(geometryOption==4)cuboid(V{{.3,.25,.375}},V{{.6,.4375,.625}},1);else cuboid(V{{.3125,.265625,.390625}},V{{.59375,.421875,.609375}},1);}
 if(family==3){int target=3840;for(double y=.25+h/2;p.size()<target&&y<.7;y+=h)for(double x=.1875+h/2;x<.8125-1e-9;x+=h)for(double z=.40625+h/2;z<.59375-1e-9;z+=h)if(p.size()<target&&safe(V{{x,y,z}}))add(x,y,z,1);if(p.size()!=target)throw std::runtime_error("Tank fill count");}
 if(family==4)cuboid(V{{.34375,.25,.4375}},V{{.625,.34375,.5625}},0);
 std::ofstream bin(prefix+".bin",std::ios::binary),times(prefix+".frames.csv"),geom(prefix+".geometry.jsonl"),diag(prefix+".steps.csv");times<<"step,time\n";diag<<"step,time,wall_seconds,regions,ambient,gravity_x\n";int done=0,saved=0,lastSaved=-1;std::string error;
 try{Solver s(c,p);s.diagnosticPrefix=prefix;
 auto record=[&](){save(bin,s.particles.download());double t=done*dt;times<<std::setprecision(17)<<done<<','<<t<<'\n';times.flush();geometry(geom,scene(family,variant,t,dt),t);lastSaved=done;saved++;};record();
 for(int k=1;k<=steps;k++){
  double t=(k-1)*dt;os=scene(family,variant,t,dt);s.c.objectCount=os.size();s.boundaryPrepared=false;if(!os.empty())CHECK(cudaMemcpyToSymbol(sceneObjects,os.data(),os.size()*sizeof(O)));
  if(family==3)s.c.gravity[0]=(t>=.4&&t<.9)?2.:0.;
  if(family==0){s.c.ambient=t<3?330:270;s.c.plate=s.c.ambient;if(t>=6){s.c.k=0;s.c.ambient=s.c.plate=-1;}}
  for(auto&w:s.regionSolvers){w->boundaryPrepared=false;w->c.objectCount=s.c.objectCount;w->c.gravity=s.c.gravity;w->c.ambient=s.c.ambient;w->c.plate=s.c.plate;w->c.k=s.c.k;}
  try{s.step(dt,mechanics!=0,family==0&&heatMode!=0&&t<6);}catch(...){if(lastSaved!=done)record();throw;}
  done=k;diag<<std::setprecision(17)<<k<<','<<k*dt<<','<<s.wallSeconds<<','<<s.regionCount<<','<<s.c.ambient<<','<<s.c.gravity[0]<<'\n';if(k%50==0)diag.flush();
  if(k%stride==0||k==steps)record();if(k%500==0)std::cout<<"completed "<<k<<'/'<<steps<<std::endl;
 }
 }catch(const std::exception&e){error=e.what();std::cerr<<error<<std::endl;}
 std::ofstream status(prefix+".status.txt");status<<"completed_steps="<<done<<"\nrequested_steps="<<steps<<"\nsaved_frames="<<saved<<"\nparticles="<<p.size()<<"\nerror="<<error<<'\n';return error.empty()?0:1;
}
