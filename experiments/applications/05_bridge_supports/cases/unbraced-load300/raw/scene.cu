#include "snapshot/src/mpm_core.cuh"
void save(std::ofstream&out,const std::vector<Particle>&p){for(const auto&a:p){double r[38];int j=0;for(double v:a.x.a)r[j++]=v;for(double v:a.v.a)r[j++]=v;for(double v:a.f.a)r[j++]=v;for(double v:a.fp.a)r[j++]=v;for(double v:a.affine.a)r[j++]=v;r[j++]=a.mass;r[j++]=a.volume;r[j++]=a.phase;r[j++]=a.enthalpy;r[j++]=a.spray;out.write((char*)r,sizeof(r));}out.flush();}
double ramp(double x){return std::max(0.,std::min(1.,x));}
int main(int argc,char**argv){
 if(argc!=10){std::cerr<<"input prefix dt steps stride force mu bulk fracture\n";return 2;}
 std::ifstream input(argv[1]);std::string prefix=argv[2];double dt=atof(argv[3]);int steps=atoi(argv[4]),stride=atoi(argv[5]);double force=atof(argv[6]);
 std::vector<Particle> p;std::vector<int>tag,fixed,loaded;double x,y,z,vol,m;int t,b,l;
 while(input>>x>>y>>z>>vol>>m>>t>>b>>l){Particle a{};a.x=V{{x,y,z}};a.f=a.fp=eye();a.volume=vol;a.mass=m;a.enthalpy=-1000;p.push_back(a);tag.push_back(t);fixed.push_back(b);loaded.push_back(l);}
 if(p.empty())return 2;auto initial=p;double loadMass=0,deckMass=0;for(int i=0;i<int(p.size());i++){if(loaded[i])loadMass+=p[i].mass;if(!tag[i])deckMass+=p[i].mass;}
 Params c;c.n=32;c.tn=8;c.floor=.28125;c.stickyFloor=true;c.k=0;c.mu=atof(argv[7]);c.bulk=atof(argv[8]);c.brittleFragments=true;c.brittleStretch=atof(argv[9]);c.gravity=V{};c.transfer[0]=0;c.diagnosticStride=stride;
 // A stationary rigid foundation slab. The native planar boundary avoids the
 // finite-box corner contact instability seen in the retained box pilots.
 std::ofstream bin(prefix+".bin",std::ios::binary),frames(prefix+".frames.csv"),labels(prefix+".labels.bin",std::ios::binary),diag(prefix+".steps.csv");
 frames<<"step,time\n";diag<<"step,time,applied_force_N,gravity_m_s2,deck_com_x,deck_com_y,deck_com_z,deck_min_y,deck_max_y,support_max_lateral_m,broken_links,regions,wall_seconds\n";
 int done=0,saved=0,last=-1;std::string error;
 try{Solver s(c,p);s.diagnosticPrefix=prefix;s.updateBrittleGroups();
 for(auto&e:s.brittleLinks)if(!tag[e.a]&&!tag[e.b])e.unbreakable=true;
 auto record=[&](){save(bin,p);frames<<std::setprecision(17)<<done<<','<<done*dt<<'\n';frames.flush();std::vector<int>ids(p.size());for(int g=0;g<int(s.regionMembership.size());g++)for(int id:s.regionMembership[g])ids[id]=g;labels.write((char*)ids.data(),ids.size()*sizeof(int));labels.flush();saved++;last=done;};record();
 for(int k=1;k<=steps;k++){
  if(std::ifstream(prefix+".stop").good())throw std::runtime_error("Stopped at saved state by experiment operator");
  double time=(k-1)*dt,F=force*ramp((time-.4)/1.),g=9.81*ramp(time/.4);s.c.gravity=V{{0,-g,0}};for(auto&w:s.regionSolvers)w->c.gravity=s.c.gravity;
  for(int i=0;i<int(p.size());i++)if(loaded[i])p[i].v[1]-=F/loadMass*dt;s.particles.upload(p);
  try{s.step(dt,true,false);}catch(...){if(last!=done)record();throw;}
  p=s.particles.download();
  for(int i=0;i<int(p.size());i++)if(fixed[i]){p[i].x=initial[i].x;p[i].v=V{};p[i].affine=M{};p[i].f=p[i].fp=eye();}
  s.particles.upload(p);done=k;V centre{};double ymin=1e10,ymax=-1e10,lateral=0;int broken=0;
  for(auto&e:s.brittleLinks)broken+=e.broken;
  for(int i=0;i<int(p.size());i++)if(!tag[i]){for(int j=0;j<3;j++)centre[j]+=p[i].mass*p[i].x[j]/deckMass;ymin=std::min(ymin,p[i].x[1]);ymax=std::max(ymax,p[i].x[1]);}else{lateral=std::max(lateral,hypot(p[i].x[0]-initial[i].x[0],p[i].x[2]-initial[i].x[2]));}
  diag<<std::setprecision(17)<<k<<','<<k*dt<<','<<F<<','<<g<<','<<centre[0]<<','<<centre[1]<<','<<centre[2]<<','<<ymin<<','<<ymax<<','<<lateral<<','<<broken<<','<<s.regionCount<<','<<s.wallSeconds<<'\n';
  if(k%25==0)diag.flush();if(k%stride==0||k==steps)record();
  if(k%100==0)std::cout<<"step="<<k<<" time="<<k*dt<<" deck_y="<<centre[1]<<" broken="<<broken<<" regions="<<s.regionCount<<" wall="<<s.wallSeconds<<std::endl;
 }
 std::ofstream links(prefix+".links.csv");links<<"a,b,rest,broken,unbreakable\n";for(auto&e:s.brittleLinks)links<<e.a<<','<<e.b<<','<<e.rest<<','<<e.broken<<','<<e.unbreakable<<'\n';
 }catch(const std::exception&e){error=e.what();std::cerr<<error<<std::endl;}
 std::ofstream status(prefix+".status.txt");status<<"completed_steps="<<done<<"\nrequested_steps="<<steps<<"\nsaved_frames="<<saved<<"\nparticles="<<p.size()<<"\nerror="<<error<<'\n';return error.empty()?0:1;
}
