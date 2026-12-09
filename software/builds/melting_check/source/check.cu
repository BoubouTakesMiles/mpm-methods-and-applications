#include "snapshot/mpm_core.cuh"
void save(std::ofstream& out,const std::vector<Particle>& p){for(auto&a:p){double r[38];int j=0;for(double v:a.x.a)r[j++]=v;for(double v:a.v.a)r[j++]=v;for(double v:a.f.a)r[j++]=v;for(double v:a.fp.a)r[j++]=v;for(double v:a.affine.a)r[j++]=v;r[j++]=a.mass;r[j++]=a.volume;r[j++]=a.phase;r[j++]=a.enthalpy;r[j++]=a.spray;out.write((char*)r,sizeof(r));}out.flush();}
int main(int argc,char**argv){
 if(argc!=3)return 2;std::ifstream in(argv[1]);std::string prefix=argv[2];int mode,pair,nx,tn,steps,stride;double dt,k;in>>mode>>pair>>nx>>tn>>dt>>steps>>stride>>k;if(!in)return 2;
 Params c;c.n=32;c.tn=tn;c.floor=-1;c.gravity=V{};c.k=k;c.cp=100;c.tm=300;c.latent=2000;c.particleHeat=pair;c.transfer[0]=c.transfer[1]=1;c.picFraction[0]=c.picFraction[1]=.05;
 std::vector<Particle> p;double h=.25/nx;int transverse=nx/4;
 for(int i=0;i<nx;i++)for(int j=0;j<transverse;j++)for(int l=0;l<transverse;l++){
  Particle a{};a.x=V{{.375+(i+.5)*h,.46875+(j+.5)*h,.46875+(l+.5)*h}};a.f=eye();a.fp=eye();a.volume=h*h*h;a.mass=1000*a.volume;a.phase=i<nx/2?1:0;a.enthalpy=a.phase?4000:-500;
  if(mode==2){a.phase=0;a.enthalpy=-500;a.f(0,0)=1.05;a.f(1,1)=a.f(2,2)=1/sqrt(1.05);}p.push_back(a);
 }
 std::ofstream bin(prefix+".bin",std::ios::binary),times(prefix+".frames.csv"),diag(prefix+".steps.csv");times<<"stage,step,time,imposed_enthalpy\n";diag<<std::setprecision(17)<<"stage,step,time,heat_residual,heat_target,mixed_ratio,regions,wall_seconds\n";int done=0,saved=0;std::string error;
 try{Solver s(c,p);s.diagnosticPrefix=prefix;auto record=[&](int stage,int step,double t,double imposed){save(bin,s.particles.download());times<<std::setprecision(17)<<stage<<','<<step<<','<<t<<','<<imposed<<'\n';times.flush();saved++;};record(0,0,0,-1);
  if(mode==2){double levels[]={-500,1000,2100,1000,-500};for(int q=0;q<5;q++){auto state=s.particles.download();for(auto&a:state)a.enthalpy=levels[q];s.particles.upload(state);record(2,q,q*.01,levels[q]);s.step(.01,false,true);done++;record(3,q,(q+1)*.01,levels[q]);}}
  else{
   for(int q=1;q<=steps;q++){try{s.step(dt,false,true);}catch(...){record(0,done,done*dt,-1);throw;}done=q;diag<<0<<','<<q<<','<<q*dt<<','<<s.heatInfo.residual<<','<<s.heatInfo.target<<','<<s.mixedRatioMax<<','<<s.regionCount<<','<<s.wallSeconds<<'\n';diag.flush();if(q%stride==0||q==steps)record(0,q,q*dt,-1);}
   if(mode==1){double releaseDt=.0005;int releaseSteps=400;double start=steps*dt;s.timeOrigin=start-s.completed*releaseDt;s.c.floor=.46875;s.c.gravity=V{{0,-9.81,0}};record(1,0,start,-1);
    for(int q=1;q<=releaseSteps;q++){try{s.step(releaseDt,true,true);}catch(...){record(1,q-1,start+(q-1)*releaseDt,-1);throw;}done=steps+q;diag<<1<<','<<q<<','<<start+q*releaseDt<<','<<s.heatInfo.residual<<','<<s.heatInfo.target<<','<<s.mixedRatioMax<<','<<s.regionCount<<','<<s.wallSeconds<<'\n';diag.flush();if(q%4==0||q==releaseSteps)record(1,q,start+q*releaseDt,-1);}
   }
  }
 }catch(const std::exception&e){error=e.what();std::cerr<<error<<std::endl;}
 std::ofstream status(prefix+".status.txt");status<<"completed_steps="<<done<<"\nrequested_steps="<<(mode==2?5:steps+(mode==1?400:0))<<"\nsaved_frames="<<saved<<"\nparticles="<<p.size()<<"\nerror="<<error<<'\n';return error.empty()?0:1;
}
