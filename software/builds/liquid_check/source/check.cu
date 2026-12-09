#include "snapshot/mpm_core.cuh"
void save(std::ofstream& out,const std::vector<Particle>& p){for(auto&a:p){double r[38];int j=0;for(double v:a.x.a)r[j++]=v;for(double v:a.v.a)r[j++]=v;for(double v:a.f.a)r[j++]=v;for(double v:a.fp.a)r[j++]=v;for(double v:a.affine.a)r[j++]=v;r[j++]=a.mass;r[j++]=a.volume;r[j++]=a.phase;r[j++]=a.enthalpy;r[j++]=a.spray;out.write((char*)r,sizeof(r));}out.flush();}
int main(int argc,char**argv){
 if(argc!=3)return 2;std::ifstream in(argv[1]);std::string prefix=argv[2];int mode,n,steps,stride,transfer;double dt,pic,viscosity;in>>mode>>n>>dt>>steps>>stride>>transfer>>pic>>viscosity;if(!in)return 2;
 Params c;c.n=n;c.tn=8;c.k=0;c.transfer[0]=c.transfer[1]=transfer;c.picFraction[0]=c.picFraction[1]=pic;c.viscosity=viscosity;c.floor=mode==3?-1:.25;if(mode>=2)c.gravity=V{};
 std::vector<objects::Object> walls;
 if(mode<2){for(int axis:{0,2})for(int side:{0,1}){objects::Object o{};o.kind=0;o.center[axis]=side?.75:.25;o.normal[axis]=side?-1:1;walls.push_back(o);}c.objectCount=walls.size();CHECK(cudaMemcpyToSymbol(sceneObjects,walls.data(),walls.size()*sizeof(objects::Object)));}
 std::vector<Particle> p;double spacing=.5/n;
 auto cube=[&](V lo,V lengths,int phase,V velocity){int dims[3];for(int d=0;d<3;d++)dims[d]=int(round(lengths[d]/spacing));for(int i=0;i<dims[0];i++)for(int j=0;j<dims[1];j++)for(int k=0;k<dims[2];k++){Particle a{};a.x=V{{lo[0]+(i+.5)*spacing,lo[1]+(j+.5)*spacing,lo[2]+(k+.5)*spacing}};a.v=velocity;a.f=eye();a.fp=eye();a.volume=pow(spacing,3);a.mass=1000*a.volume;a.phase=phase;a.enthalpy=phase?30000:-1000;p.push_back(a);}};
 if(mode==0)cube(V{{.4375,.25,.4375}},V{{.125,.25,.125}},1,V{});
 if(mode==1)cube(V{{.25,.25,.25}},V{{.5,.0625,.5}},1,V{});
 if(mode==2)cube(V{{.4375,.28125,.4375}},V{{.125,.125,.125}},1,V{{.5,-1,0}});
 if(mode==3){cube(V{{.359375,.4375,.4375}},V{{.125,.125,.125}},0,V{});cube(V{{.515625,.4375,.4375}},V{{.125,.125,.125}},1,V{{-1,0,0}});}
 std::ofstream bin(prefix+".bin",std::ios::binary),times(prefix+".frames.csv"),diag(prefix+".steps.csv");times<<"step,time\n";diag<<std::setprecision(17)<<"step,time,shear_residual,shear_target,mixed_ratio,regions,wall_seconds\n";
 int done=0,saved=0,lastSaved=-1;std::string error;
 try{Solver s(c,p);s.diagnosticPrefix=prefix;auto record=[&](){save(bin,s.particles.download());times<<std::setprecision(17)<<done<<','<<done*dt<<'\n';times.flush();saved++;lastSaved=done;};record();
  for(int k=1;k<=steps;k++){
   try{s.step(dt,true,false);}catch(...){if(lastSaved!=done)record();throw;}
   done=k;diag<<k<<','<<k*dt<<','<<s.shearInfo.residual<<','<<s.shearInfo.target<<','<<s.mixedRatioMax<<','<<s.regionCount<<','<<s.wallSeconds<<'\n';diag.flush();if(k%stride==0||k==steps)record();if(k%200==0)std::cout<<"completed "<<k<<'/'<<steps<<std::endl;
  }
 }catch(const std::exception&e){error=e.what();std::cerr<<error<<std::endl;}
 std::ofstream status(prefix+".status.txt");status<<"completed_steps="<<done<<"\nrequested_steps="<<steps<<"\nsaved_frames="<<saved<<"\nparticles="<<p.size()<<"\nerror="<<error<<'\n';return error.empty()?0:1;
}
