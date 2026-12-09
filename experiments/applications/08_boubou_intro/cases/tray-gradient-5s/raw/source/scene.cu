#include "snapshot/src/mpm_core.cuh"

double tempOf(double e, Params c) { return c.tm + fmin(e,0.)/c.cp + fmax(e-c.latent,0.)/c.cp; }
void save(std::ofstream &out,const std::vector<Particle>& p) {
    for(const auto&a:p){double r[38];int j=0;
        for(double v:a.x.a)r[j++]=v;for(double v:a.v.a)r[j++]=v;
        for(double v:a.f.a)r[j++]=v;for(double v:a.fp.a)r[j++]=v;for(double v:a.affine.a)r[j++]=v;
        r[j++]=a.mass;r[j++]=a.volume;r[j++]=a.phase;r[j++]=a.enthalpy;r[j++]=a.spray;
        out.write(reinterpret_cast<char*>(r),sizeof(r));
    }out.flush();
}
int main(int argc,char**argv){
    if(argc!=10){std::cerr<<"input prefix dt steps stride grid conductivity floorLeftK floorRightK\n";return 2;}
    std::ifstream input(argv[1]); std::string prefix=argv[2];
    const double dt=atof(argv[3]);const int steps=atoi(argv[4]),stride=atoi(argv[5]);
    Params c;c.n=c.tn=atoi(argv[6]);c.floor=.1875;c.mu=10000;c.bulk=50000;c.viscosity=5;
    c.cp=100;c.latent=2000;c.tm=300;c.k=atof(argv[7]);c.beta=1;
    c.ambient=-1;c.plate=atof(argv[8]);c.plateRight=atof(argv[9]);c.plateX0=.14;c.plateX1=.86;
    c.transfer[0]=0;c.transfer[1]=1;c.picFraction[1]=.05;c.diagnosticStride=stride;
    // User-approved retaining planes prevent material leaving the fixed solver domain.
    std::vector<objects::Object> walls;
    auto addWall=[&](int axis,double coordinate,double normal){objects::Object o;o.center[axis]=coordinate;o.normal[axis]=normal;walls.push_back(o);};
    addWall(0,.08,1);addWall(0,.92,-1);addWall(2,.25,1);addWall(2,.75,-1);
    c.objectCount=int(walls.size());CHECK(cudaMemcpyToSymbol(sceneObjects,walls.data(),walls.size()*sizeof(objects::Object)));
    std::vector<Particle> p;std::vector<int> labels;
    double x,y,z,volume,mass;int label;
    while(input>>x>>y>>z>>volume>>mass>>label){
        Particle a{};a.x=V{{x,y,z}};a.volume=volume;a.mass=mass;a.f=a.fp=eye();a.enthalpy=-1000;
        if(label<0||label>5||y<c.floor+.5*cbrt(volume)-1e-10)throw std::runtime_error("Invalid initial particle");
        p.push_back(a);labels.push_back(label);
    }
    if(p.size()!=9950)throw std::runtime_error("Expected 9950 particles");
    std::ofstream bin(prefix+".bin",std::ios::binary),frames(prefix+".frames.csv"),diag(prefix+".steps.csv");
    if(!bin||!frames||!diag)throw std::runtime_error("Output open failed");
    frames<<"step,time\n";
    diag<<"step,time,liquid_fraction,liquid_phase_mass_fraction,mean_temperature_K,min_temperature_K,max_temperature_K,com_y,min_y,max_y,max_speed,wall_seconds";
    for(int l=0;l<6;l++)diag<<",letter"<<l<<"_liquid_fraction,letter"<<l<<"_phase_fraction,letter"<<l<<"_com_y";
    diag<<'\n';int done=0,saved=0,last=-1;double wall=0;std::string error;
    auto status=[&](){std::ofstream f(prefix+".status.txt");f<<"completed_steps="<<done<<"\nrequested_steps="<<steps<<"\nsimulated_seconds="<<std::setprecision(17)<<done*dt<<"\nsaved_frames="<<saved<<"\nparticles="<<p.size()<<"\nwall_seconds="<<wall<<"\nerror="<<error<<'\n';};
    auto record=[&](){save(bin,p);frames<<std::setprecision(17)<<done<<','<<done*dt<<'\n';frames.flush();saved++;last=done;};
    auto diagnostics=[&](){double mass=0,frac=0,phase=0,temp=0,cy=0,tmin=1e30,tmax=-1e30,ymin=1e30,ymax=-1e30,vmax=0;
        double lm[6]{},lf[6]{},lp[6]{},ly[6]{};
        for(size_t i=0;i<p.size();i++){auto&a=p[i];double t=tempOf(a.enthalpy,c),f=liquidFraction(a.enthalpy,c);int l=labels[i];
            mass+=a.mass;frac+=a.mass*f;phase+=a.mass*a.phase;temp+=a.mass*t;cy+=a.mass*a.x[1];
            tmin=std::min(tmin,t);tmax=std::max(tmax,t);ymin=std::min(ymin,a.x[1]);ymax=std::max(ymax,a.x[1]);
            vmax=std::max(vmax,sqrt(a.v[0]*a.v[0]+a.v[1]*a.v[1]+a.v[2]*a.v[2]));lm[l]+=a.mass;lf[l]+=a.mass*f;lp[l]+=a.mass*a.phase;ly[l]+=a.mass*a.x[1];
        }
        diag<<std::setprecision(17)<<done<<','<<done*dt<<','<<frac/mass<<','<<phase/mass<<','<<temp/mass<<','<<tmin<<','<<tmax<<','<<cy/mass<<','<<ymin<<','<<ymax<<','<<vmax<<','<<wall;
        for(int l=0;l<6;l++)diag<<','<<lf[l]/lm[l]<<','<<lp[l]/lm[l]<<','<<ly[l]/lm[l];diag<<'\n';diag.flush();
        std::cout<<"step="<<done<<" time="<<done*dt<<" liquid="<<frac/mass<<" phase="<<phase/mass<<" Tmin="<<tmin<<" Tmax="<<tmax<<" wall="<<wall<<std::endl;
    };
    try{
        Solver s(c,p);s.diagnosticPrefix=prefix;
        // Same shared mechanical field choice as the V-mould driver.
        s.regionInitialized=true;s.regionCount=s.maxRegionCount=1;s.regionMembership.resize(1);
        for(int i=0;i<int(p.size());i++)s.regionMembership[0].push_back(i);
        record();diagnostics();status();
        for(int k=1;k<=steps;k++){
            s.step(dt,true,true);done=k;wall=s.wallSeconds;
            if(k%stride==0||k==steps){p=s.particles.download();record();diagnostics();status();
                if(std::ifstream(prefix+".stop").good()){error="Stopped at a saved frame by request";break;}}
        }
    }catch(const std::exception&e){error=e.what();std::cerr<<error<<std::endl;}
    status();return error.empty()?0:1;
}
