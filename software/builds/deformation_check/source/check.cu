#include "snapshot/mpm_core.cuh"

__global__ void prescribed(int nf,double* v,double* old,Params c,M L,V base) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nf)return;
 int q[3];coords(i/3,c.n+1,q[0],q[1],q[2]);int ax=i%3;
 double value=base[ax];for(int d=0;d<3;d++)value+=L(ax,d)*((q[d]+(d==ax?0.:.5))/c.n-.5);
 v[i]=old[i]=value;
}
void save(const std::string& path,Solver& s){
 auto p=s.particles.download();auto tau=s.stress.download();auto pressure=s.bulkPP.download();
 std::ofstream f(path);f<<std::setprecision(17)<<"id,x,y,z,vx,vy,vz,mass,volume";
 for(auto label:{"F","Fp","tau"})for(int i=0;i<9;i++)f<<','<<label<<i;
 f<<",pressure\n";
 for(int k=0;k<s.count;k++){auto&a=p[k];f<<k;for(auto v:a.x.a)f<<','<<v;for(auto v:a.v.a)f<<','<<v;f<<','<<a.mass<<','<<a.volume;
 for(auto v:a.f.a)f<<','<<v;for(auto v:a.fp.a)f<<','<<v;for(auto v:tau[k].a)f<<','<<v;f<<','<<pressure[k]<<'\n';}
}
void prepareState(Solver& s,Params c,double dt){
 s.error.zero();prepare<<<blocks(s.count),threads>>>(s.particles.p,s.count,c,s.fs.p,s.cs.p,s.tangent.p,s.stress.p,s.error.p,dt);s.check();
}
void pressureState(Solver& s,Params c){
 s.sf.zero();s.lf.zero();particleBulkState<<<blocks(s.count),threads>>>(s.count,s.particles.p,s.fs.p,s.sv.p,s.lv.p,c,0,s.bulkCof.p,s.bulkPP.p,s.sf.p,s.lf.p,s.error.p);s.check();
}
int main(int argc,char**argv){try{
 if(argc!=4)throw std::runtime_error("check motion-or-stress input-file output-prefix");
 std::string mode=argv[1],prefix=argv[3];std::ifstream in(argv[2]);if(!in)throw std::runtime_error("missing input");
 Params c;c.n=32;c.tn=8;c.floor=-1;c.gravity=V{};c.transfer[0]=1;c.picFraction[0]=1;
 std::vector<Particle> p;M L;V base{};int steps=0;double dt=0;
 if(mode=="motion"){
  in>>dt>>steps;for(auto&v:L.a)in>>v;for(auto&v:base.a)in>>v;
  for(int i=0;i<8;i++)for(int j=0;j<8;j++)for(int k=0;k<8;k++){
   Particle a{};a.x={{.4375+(i+.5)*.125/8,.4375+(j+.5)*.125/8,.4375+(k+.5)*.125/8}};
   a.volume=pow(.125/8,3);a.mass=1000*a.volume;a.f=a.fp=eye();a.enthalpy=-1000;
   for(int ax=0;ax<3;ax++){a.v[ax]=base[ax];for(int d=0;d<3;d++)a.v[ax]+=L(ax,d)*(a.x[d]-.5);}p.push_back(a);
  }
 }else if(mode=="stress"){
  int count;in>>count;for(int k=0;k<count;k++){Particle a{};a.x={{.5,.5,.5}};a.volume=1e-6;a.mass=.001;a.fp=eye();a.enthalpy=-1000;for(auto&v:a.f.a)in>>v;p.push_back(a);}
 }else throw std::runtime_error("invalid mode");
 if(!in)throw std::runtime_error("invalid input");
 Solver s(c,p);s.lv.zero();s.lo.zero();s.sv.zero();s.so.zero();
 prepareState(s,c,0);pressureState(s,c);save(prefix+"-0.csv",s);
 if(mode=="stress"){
  auto t=s.tangent.download();std::ofstream f(prefix+"-tangent.bin",std::ios::binary);f.write((char*)t.data(),t.size()*8);
 }else{
  for(int step=1;step<=steps;step++){
   prepareState(s,c,dt);
   prescribed<<<blocks(s.nf),threads>>>(s.nf,s.sv.p,s.so.p,c,L,base);
   gather<<<blocks(s.count),threads>>>(s.particles.p,s.count,s.fs.p,s.sv.p,s.so.p,s.lv.p,s.lo.p,dt,c,s.next.p,s.error.p,s.floorTotals.p,s.objectTotals.p);s.check();std::swap(s.particles.p,s.next.p);
   if(step==steps/2||step==steps){prepareState(s,c,0);pressureState(s,c);save(prefix+"-"+std::to_string(step)+".csv",s);}
  }
 }
 CHECK(cudaDeviceSynchronize());std::cout<<"completed "<<mode<<' '<<prefix<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
