#include "snapshot/src/mpm_core.cuh"
void save(std::ofstream&out,const std::vector<Particle>&p){for(const auto&a:p){double r[38];int j=0;for(double v:a.x.a)r[j++]=v;for(double v:a.v.a)r[j++]=v;for(double v:a.f.a)r[j++]=v;for(double v:a.fp.a)r[j++]=v;for(double v:a.affine.a)r[j++]=v;r[j++]=a.mass;r[j++]=a.volume;r[j++]=a.phase;r[j++]=a.enthalpy;r[j++]=a.spray;out.write((char*)r,sizeof(r));}out.flush();}
int main(int argc,char**argv){
 if(argc!=8){std::cerr<<"input prefix duration dtCap shearModulus transfer sceneKind\n";return 2;}
 std::ifstream input(argv[1]);std::string prefix=argv[2];double end=atof(argv[3]),cap=atof(argv[4]);
 Params c;c.n=64;c.tn=8;c.floor=.1875;c.mu=atof(argv[5]);c.bulk=5*c.mu;c.viscosity=0;c.purelyElastic=true;
 c.k=0;c.ambient=c.plate=-1;c.cp=100;c.latent=2000;c.tm=300;c.transfer[0]=atoi(argv[6]);c.picFraction[0]=.005;c.diagnosticStride=50;
 std::vector<objects::Object> walls;auto add=[&](int ax,double x,double normal){objects::Object o;o.center[ax]=x;o.normal[ax]=normal;walls.push_back(o);};
 add(0,.05,1);add(0,.95,-1);add(2,.07,1);add(2,.94,-1);
 bool bowling=std::string(argv[7])=="bowling";
 if(bowling)c.solidWallContact=true; // User-approved coupled grid contact, 7 December 2026.
 if(bowling){objects::Object ball;ball.kind=2;ball.center=objects::Vec{{.5,.2475,.83}};ball.size[0]=.06;ball.velocity=objects::Vec{{0,0,-.44}};ball.motionStart=.1;ball.motionEnd=1.6;walls.push_back(ball);}
 c.objectCount=walls.size();CHECK(cudaMemcpyToSymbol(sceneObjects,walls.data(),walls.size()*sizeof(objects::Object)));
 std::vector<Particle> p;std::vector<int> labels;double x,y,z,vol,m,vx,vy,vz,wx,wy,wz;int label;
 while(input>>x>>y>>z>>vol>>m>>label>>vx>>vy>>vz>>wx>>wy>>wz){Particle a{};a.x=V{{x,y,z}};a.v=V{{vx,vy,vz}};a.affine.a[0]=0;a.affine.a[1]=-wz;a.affine.a[2]=wy;a.affine.a[3]=wz;a.affine.a[4]=0;a.affine.a[5]=-wx;a.affine.a[6]=-wy;a.affine.a[7]=wx;a.affine.a[8]=0;a.mass=m;a.volume=vol;a.f=a.fp=eye();a.enthalpy=-1000;p.push_back(a);labels.push_back(label);}
 if(p.size()!=9950)throw std::runtime_error("Expected 9950 particles");
 std::ofstream bin(prefix+".bin",std::ios::binary),frames(prefix+".frames.csv"),diag(prefix+".steps.csv"),dtlog(prefix+".timesteps.csv"),reject(prefix+".retries.jsonl");
 std::ofstream objectsLog(prefix+".objects.csv");objectsLog<<"time,x,y,z,radius\n";
 frames<<"step,time\n";diag<<"step,time,com_y,mean_vy,min_y,max_y,max_speed,kinetic_J,wall_seconds";for(int l=0;l<6;l++)diag<<",letter"<<l<<"_com_y,letter"<<l<<"_mean_vy";diag<<'\n';dtlog<<"step,time,dt,stability_limit\n";
 double time=0,wall=0;int steps=0,saved=0,retries=0;std::string error;
 auto status=[&](){std::ofstream f(prefix+".status.txt");f<<std::setprecision(17)<<"completed_steps="<<steps<<"\nsimulated_seconds="<<time<<"\nrequested_seconds="<<end<<"\nsaved_frames="<<saved<<"\nparticles="<<p.size()<<"\nwall_seconds="<<wall<<"\nrejected_attempts="<<retries<<"\nheat_transfer=disabled\nerror="<<error<<'\n';};
 auto record=[&](){if(bowling){auto ball=objects::atTime(walls.back(),time);objectsLog<<std::setprecision(17)<<time<<","<<ball.center[0]<<","<<ball.center[1]<<","<<ball.center[2]<<","<<ball.size[0]<<"\n";objectsLog.flush();}save(bin,p);frames<<std::setprecision(17)<<steps<<','<<time<<'\n';frames.flush();saved++;
  double mass=0,cy=0,vy=0,ymin=1e30,ymax=-1e30,vmax=0,ke=0,lm[6]{},ly[6]{},lv[6]{};
  for(size_t i=0;i<p.size();i++){auto&a=p[i];double v2=0;for(double v:a.v.a)v2+=v*v;mass+=a.mass;cy+=a.mass*a.x[1];vy+=a.mass*a.v[1];ke+=.5*a.mass*v2;vmax=std::max(vmax,sqrt(v2));ymin=std::min(ymin,a.x[1]);ymax=std::max(ymax,a.x[1]);int l=labels[i];lm[l]+=a.mass;ly[l]+=a.mass*a.x[1];lv[l]+=a.mass*a.v[1];}
  diag<<std::setprecision(17)<<steps<<','<<time<<','<<cy/mass<<','<<vy/mass<<','<<ymin<<','<<ymax<<','<<vmax<<','<<ke<<','<<wall;for(int l=0;l<6;l++)diag<<','<<ly[l]/lm[l]<<','<<lv[l]/lm[l];diag<<'\n';diag.flush();status();
  std::cout<<"time="<<time<<" steps="<<steps<<" com_y="<<cy/mass<<" vy="<<vy/mass<<" max_speed="<<vmax<<" wall="<<wall<<std::endl;
 };
 try{Solver s(c,p);s.diagnosticPrefix=prefix;s.regionInitialized=true;s.regionCount=s.maxRegionCount=1;s.regionMembership.resize(1);for(int i=0;i<int(p.size());i++)s.regionMembership[0].push_back(i);
  record();int frame=1;
  while(time<end-1e-12){double limit=1e30;for(auto&a:p){double v2=0;for(double v:a.v.a)v2+=v*v;limit=std::min(limit,.25/c.n/(sqrt(v2)+1e-12));}
   double target=std::min(end,frame*.025);double dt=std::min({cap,.8*limit,target-time});if(dt<1e-10){time=target;record();frame++;continue;}
   for(;;){s.timeOrigin=time-s.completed*dt;
    try{s.step(dt,true,false);break;}
    catch(const std::exception&e){retries++;reject<<std::setprecision(17)<<"{\"time\":"<<time<<",\"rejected_dt\":"<<dt<<",\"error\":\""<<e.what()<<"\"}\n";reject.flush();dt*=.5;if(dt<1e-6)throw;}
   }
   time+=dt;steps++;wall=s.wallSeconds;p=s.particles.download();dtlog<<std::setprecision(17)<<steps<<','<<time<<','<<dt<<','<<limit<<'\n';
   if(time>=target-1e-10){time=target;record();frame++;if(std::ifstream(prefix+".stop").good()){error="Stopped by request";break;}}
  }
 }catch(const std::exception&e){error=e.what();std::cerr<<error<<std::endl;std::ofstream last(prefix+".last-completed.bin",std::ios::binary);save(last,p);}
 dtlog.flush();status();return error.empty()?0:1;
}
