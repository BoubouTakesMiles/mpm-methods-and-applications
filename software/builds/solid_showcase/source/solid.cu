#include "snapshot/mpm_core.cuh"
void saveFrame(std::ofstream& out,const std::vector<Particle>& p){
 for(auto&a:p){double r[37];int j=0;for(double x:a.x.a)r[j++]=x;for(double x:a.v.a)r[j++]=x;
 for(double x:a.f.a)r[j++]=x;for(double x:a.fp.a)r[j++]=x;for(double x:a.affine.a)r[j++]=x;
 r[j++]=a.mass;r[j++]=a.volume;r[j++]=a.phase;r[j++]=a.enthalpy;out.write((char*)r,sizeof(r));}out.flush();
}
int main(int argc,char**argv){
 if(argc!=3)return 2;std::ifstream in(argv[1]);std::string prefix=argv[2];
 int n,np,steps,stride,transfer,mode;double stretch,dt,pic;
 in>>n>>np>>stretch>>dt>>steps>>stride>>transfer>>pic>>mode;if(!in)return 2;
 Params c;c.n=n;c.tn=8;c.floor=-1;c.gravity=V{};c.transfer[0]=transfer;c.picFraction[0]=pic;c.k=0;
 const double width=.125,rho=1000;M F=eye();F(0,0)=stretch;F(1,1)=F(2,2)=1/sqrt(stretch);
 std::vector<Particle> p;
 for(int i=0;i<np;i++)for(int j=0;j<np;j++)for(int k=0;k<np;k++){
  Particle a{};V X{{(i+.5)*width/np-width/2,(j+.5)*width/np-width/2,(k+.5)*width/np-width/2}};
  for(int d=0;d<3;d++)a.x[d]=.5+F(d,d)*X[d];a.f=F;a.fp=eye();a.mass=rho*pow(width/np,3);a.volume=pow(width/np,3);a.enthalpy=-1000;
  if(mode==1){a.v=V{{-8*X[1],8*X[0],0}};if(transfer==0){a.affine(0,1)=-8;a.affine(1,0)=8;}}
  p.push_back(a);
 }
 std::ofstream frames(prefix+".bin",std::ios::binary),times(prefix+".frames.csv"),diag(prefix+".steps.csv");
 times<<"step,time\n";diag<<std::setprecision(17)<<"step,time,shear_iterations,shear_residual,shear_target,mixed_ratio_max,regions,gpu_ms_cumulative,wall_seconds_cumulative\n";
 int done=0,nsaved=0;std::string error;
 try{
  Solver s(c,p);s.diagnosticPrefix=prefix;
  saveFrame(frames,s.particles.download());times<<"0,0\n";times.flush();nsaved++;
  for(int step=1;step<=steps;step++){
   try{s.step(dt,true,false);}catch(const std::exception&e){std::ofstream failed(prefix+".last-completed.bin",std::ios::binary);saveFrame(failed,s.particles.download());throw;}
   done=step;diag<<step<<','<<step*dt<<','<<s.shearInfo.iterations<<','<<s.shearInfo.residual<<','<<s.shearInfo.target<<','<<s.mixedRatioMax<<','<<s.regionCount<<','<<s.gpuMs<<','<<s.wallSeconds<<'\n';diag.flush();
   if(step%stride==0||step==steps){saveFrame(frames,s.particles.download());times<<std::setprecision(17)<<step<<','<<step*dt<<'\n';times.flush();nsaved++;}
   if(step%50==0)std::cout<<"completed "<<step<<'/'<<steps<<std::endl;
  }
 }catch(const std::exception&e){error=e.what();std::cerr<<error<<std::endl;}
 std::ofstream status(prefix+".status.txt");status<<"completed_steps="<<done<<"\nrequested_steps="<<steps<<"\nsaved_frames="<<nsaved<<"\nparticles="<<p.size()<<"\nerror="<<error<<'\n';
 return error.empty()?0:1;
}
