#include "snapshot/src/mpm_core.cuh"
double vdot(V a,V b){double v=0;for(int j=0;j<3;j++)v+=a[j]*b[j];return v;}
double tempOf(double e,Params c){return c.tm+fmin(e,0.)/c.cp+fmax(e-c.latent,0.)/c.cp;}
void save(std::ofstream&out,const std::vector<Particle>&p){for(const auto&a:p){double r[38];int j=0;for(double v:a.x.a)r[j++]=v;for(double v:a.v.a)r[j++]=v;for(double v:a.f.a)r[j++]=v;for(double v:a.fp.a)r[j++]=v;for(double v:a.affine.a)r[j++]=v;r[j++]=a.mass;r[j++]=a.volume;r[j++]=a.phase;r[j++]=a.enthalpy;r[j++]=a.spray;out.write((char*)r,sizeof(r));}out.flush();}
int main(int argc,char**argv){
 if(argc!=12){std::cerr<<"input prefix dt steps stride initialLiquid hotEnd coolStart viscosity mechanics conductivity\n";return 2;}
 std::ifstream input(argv[1]);std::string prefix=argv[2];double dt=atof(argv[3]);int steps=atoi(argv[4]),stride=atoi(argv[5]),liquid=atoi(argv[6]);double hotEnd=atof(argv[7]),coolStart=atof(argv[8]);
 Params c;c.n=c.tn=32;c.floor=-1;c.mu=10000;c.bulk=50000;c.viscosity=atof(argv[9]);c.cp=100;c.latent=2000;c.tm=300;c.k=atof(argv[11]);c.beta=0;c.ambient=340;c.plate=-1;c.transfer[0]=0;c.transfer[1]=1;c.picFraction[1]=.05;c.diagnosticStride=stride;
 std::vector<objects::Object> os;
 auto plane=[&](V centre,V normal){objects::Object o;double length=sqrt(vdot(normal,normal));for(int j=0;j<3;j++){o.center[j]=centre[j];o.normal[j]=normal[j]/length;}os.push_back(o);};
 plane(V{{.25,0,0}},V{{1,0,0}});plane(V{{.75,0,0}},V{{-1,0,0}});plane(V{{0,0,.375}},V{{0,0,1}});plane(V{{0,0,.625}},V{{0,0,-1}});
 plane(V{{0,.3125,.5}},V{{0,1,-.75}});plane(V{{0,.3125,.5}},V{{0,1,.75}});plane(V{{.65625,.3125,0}},V{{-1,1,0}});
 c.objectCount=os.size();CHECK(cudaMemcpyToSymbol(sceneObjects,os.data(),os.size()*sizeof(objects::Object)));
 std::vector<Particle>p;double x,y,z,vol,m;while(input>>x>>y>>z>>vol>>m){Particle a{};a.x=V{{x,y,z}};a.volume=vol;a.mass=m;a.f=a.fp=eye();a.phase=liquid;a.enthalpy=liquid?3000:-1000;for(auto&o:os)if(objects::distance(o,objects::Vec{{x,y,z}}).value<.5*cbrt(vol)-1e-10)throw std::runtime_error("Initial overlap");p.push_back(a);}
 std::ofstream bin(prefix+".bin",std::ios::binary),frames(prefix+".frames.csv"),diag(prefix+".steps.csv");frames<<"step,time\n";diag<<"step,time,ambient_K,liquid_fraction,liquid_phase_mass_fraction,mean_temperature_K,com_y,above_rim_mass_fraction,kinetic_J,wall_seconds\n";
 int done=0,saved=0,last=-1;std::string error;
 try{Solver s(c,p);s.diagnosticPrefix=prefix;s.regionInitialized=true;s.regionCount=s.maxRegionCount=1;s.regionMembership.resize(1);for(int i=0;i<int(p.size());i++)s.regionMembership[0].push_back(i);
 auto record=[&](){save(bin,p);frames<<std::setprecision(17)<<done<<','<<done*dt<<'\n';frames.flush();saved++;last=done;};record();
 for(int k=1;k<=steps;k++){
  double time=(k-1)*dt;s.c.ambient=time<hotEnd?340:time<coolStart?305:260;
  try{s.step(dt,atoi(argv[10])!=0,true);}catch(...){if(last!=done)record();throw;}
  p=s.particles.download();done=k;double mass=0,frac=0,phase=0,temp=0,com=0,above=0,kinetic=0;
  for(auto&a:p){mass+=a.mass;frac+=a.mass*liquidFraction(a.enthalpy,c);phase+=a.mass*a.phase;temp+=a.mass*tempOf(a.enthalpy,c);com+=a.mass*a.x[1];above+=a.mass*(a.x[1]>.40625);kinetic+=.5*a.mass*vdot(a.v,a.v);}
  diag<<std::setprecision(17)<<k<<','<<k*dt<<','<<s.c.ambient<<','<<frac/mass<<','<<phase/mass<<','<<temp/mass<<','<<com/mass<<','<<above/mass<<','<<kinetic<<','<<s.wallSeconds<<'\n';
  if(k%25==0)diag.flush();if(k%stride==0||k==steps)record();if(k%200==0)std::cout<<"step="<<k<<" time="<<k*dt<<" liquid="<<frac/mass<<" phase="<<phase/mass<<" above="<<above/mass<<" wall="<<s.wallSeconds<<std::endl;
 }
 }catch(const std::exception&e){error=e.what();std::cerr<<error<<std::endl;}
 std::ofstream status(prefix+".status.txt");status<<"completed_steps="<<done<<"\nrequested_steps="<<steps<<"\nsaved_frames="<<saved<<"\nparticles="<<p.size()<<"\nerror="<<error<<'\n';return error.empty()?0:1;
}
