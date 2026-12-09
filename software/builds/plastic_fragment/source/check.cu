#include "snapshot/mpm_core.cuh"
V apply(M a,V b){V r{};for(int i=0;i<3;i++)for(int j=0;j<3;j++)r[i]+=a(i,j)*b[j];return r;}
void save(std::ofstream& out,const std::vector<Particle>& p){for(auto&a:p){double r[37];int j=0;for(double v:a.x.a)r[j++]=v;for(double v:a.v.a)r[j++]=v;for(double v:a.f.a)r[j++]=v;for(double v:a.fp.a)r[j++]=v;for(double v:a.affine.a)r[j++]=v;r[j++]=a.mass;r[j++]=a.volume;r[j++]=a.phase;r[j++]=a.enthalpy;out.write((char*)r,sizeof(r));}out.flush();}
int main(int argc,char**argv){
 if(argc!=3)return 2;std::ifstream in(argv[1]);std::string prefix=argv[2];
 int mode,n,np,steps,stride,brittle;double stretch,dt,angle,threshold,gap;
 in>>mode>>n>>np>>stretch>>dt>>steps>>stride>>brittle>>angle>>threshold>>gap;if(!in)return 2;
 Params c;c.n=n;c.tn=8;c.floor=-1;c.gravity=V{};c.transfer[0]=0;c.k=0;c.brittleFragments=brittle;c.brittleStretch=threshold;
 const double width=.125;M Q=eye();Q(0,0)=Q(1,1)=cos(angle);Q(1,0)=sin(angle);Q(0,1)=-sin(angle);
 std::vector<Particle> p;std::vector<V> X;
 for(int i=0;i<np;i++)for(int j=0;j<np;j++)for(int k=0;k<np;k++){
  Particle a{};V ref{{(i+.5)*width/np-width/2,(j+.5)*width/np-width/2,(k+.5)*width/np-width/2}};X.push_back(ref);
  V loc=ref;double sign=i<np/2?-1:1;loc[0]+=sign*gap/2;V pos=apply(Q,loc);
  for(int d=0;d<3;d++){a.x[d]=.5+pos[d];if(mode)a.v[d]=sign*Q(d,0);}
  a.f=eye();a.fp=eye();a.volume=pow(width/np,3);a.mass=1000*a.volume;a.enthalpy=-1000;p.push_back(a);
 }
 std::ofstream bin(prefix+".bin",std::ios::binary),times(prefix+".frames.csv"),diag(prefix+".steps.csv"),labels(prefix+".labels.bin",std::ios::binary);
 times<<"stage,step,time,imposed_stretch\n";diag<<std::setprecision(17)<<"step,time,shear_residual,shear_target,mixed_ratio,regions,wall_seconds\n";
 int done=0,loaded=0,saved=0;std::string error;
 try{Solver s(c,p);s.diagnosticPrefix=prefix;
  auto record=[&](int stage,int step,double t,double lam){auto st=s.particles.download();save(bin,st);times<<std::setprecision(17)<<stage<<','<<step<<','<<t<<','<<lam<<'\n';times.flush();std::vector<int> ids(p.size(),0);for(int g=0;g<(int)s.regionMembership.size();g++)for(int id:s.regionMembership[g])ids[id]=g;labels.write((char*)ids.data(),ids.size()*sizeof(int));labels.flush();saved++;};
  record(0,0,0,1);
  if(!mode){
   // Kinematic material loading: prescribe total deformation, retain Fp, and
   // invoke the ORIGINAL prepare kernel. No force-balance claim during loading.
   for(int k=1;k<=200;k++){
    double lam=1+(stretch-1)*k/200.;M T=eye();T(0,0)=lam;T(1,1)=T(2,2)=1/sqrt(lam);
    auto state=s.particles.download();for(int id=0;id<(int)state.size();id++){auto&a=state[id];V pos=apply(T,X[id]);for(int d=0;d<3;d++)a.x[d]=.5+pos[d];a.f=T*inverse(a.fp);a.v=V{};a.affine=M{};}
    s.particles.upload(state);s.error.zero();prepare<<<blocks(s.count),threads>>>(s.particles.p,s.count,s.c,s.fs.p,s.cs.p,s.tangent.p,s.stress.p,s.error.p,0);s.check();loaded=k;
    if(k%5==0)record(0,k,0,lam);
   }
   record(1,0,0,stretch);
  }
  for(int k=1;k<=steps;k++){
   s.step(dt,true,false);done=k;diag<<k<<','<<k*dt<<','<<s.shearInfo.residual<<','<<s.shearInfo.target<<','<<s.mixedRatioMax<<','<<s.regionCount<<','<<s.wallSeconds<<'\n';diag.flush();
   if(k%stride==0||k==steps)record(1,k,k*dt,stretch);
   if(k%200==0)std::cout<<"completed "<<k<<'/'<<steps<<std::endl;
  }
 }catch(const std::exception&e){error=e.what();std::cerr<<error<<std::endl;}
 std::ofstream status(prefix+".status.txt");status<<"completed_steps="<<done<<"\nloaded_increments="<<loaded<<"\nrequested_steps="<<steps<<"\nsaved_frames="<<saved<<"\nparticles="<<p.size()<<"\nerror="<<error<<'\n';return error.empty()?0:1;
}
