#include "snapshot/src/mpm_core.cuh"

// Independent conduction-charging experiment. The MPM thermal solver is unchanged.
// No mechanical step: a fixed-volume, stationary thermal storage idealisation.
double temp(double e, const Params &c) {
    return c.tm + std::min(e, 0.) / c.cp + std::max(e-c.latent, 0.) / c.cp;
}
double entropy(double e, const Params &c, double t0) {
    if(e<0) return c.cp*log(temp(e,c)/t0);
    if(e<=c.latent) return c.cp*log(c.tm/t0)+e/c.tm;
    return c.cp*log(c.tm/t0)+c.latent/c.tm+c.cp*log(temp(e,c)/c.tm);
}
void save(std::ofstream &out,const std::vector<Particle>&p) {
    for(const auto &a:p) {
        double r[8]={a.x[0],a.x[1],a.x[2],a.mass,a.volume,a.enthalpy,double(a.phase),0};
        out.write(reinterpret_cast<char*>(r),sizeof(r));
    }
    out.flush();
}
int main(int argc,char **argv) {
    if(argc!=10) {std::cerr<<"input prefix wall_K dt max_time target_J_kg thermal_grid beta hold_time\n";return 2;}
    std::string prefix=argv[2];
    double wall=atof(argv[3]),baseDt=atof(argv[4]),maxTime=atof(argv[5]);
    double target=atof(argv[6]),holdDuration=atof(argv[9]),t0=290.;
    Params c;c.n=32;c.tn=atoi(argv[7]);c.floor=.25;c.plate=wall;c.ambient=-1;
    c.cp=1000;c.latent=20000;c.tm=300;c.k=3000;c.beta=atof(argv[8]);
    c.phaseDensity=false;c.diagnosticStride=100000000;c.gravity=V{{0,0,0}};
    std::ifstream in(argv[1]);std::vector<Particle> p;double x,y,z,v,m;
    while(in>>x>>y>>z>>v>>m) {Particle a{};a.x=V{{x,y,z}};a.volume=v;a.mass=m;a.f=a.fp=eye();a.enthalpy=c.cp*(t0-c.tm);p.push_back(a);}
    if(p.empty())return 2;
    std::ofstream bin(prefix+".bin",std::ios::binary),frames(prefix+".frames.csv"),diag(prefix+".steps.csv");
    frames<<"step,time,stage\n";
    diag<<"step,time,stage,wall_K,energy_added_J,boundary_heat_J,grid_heat_J,particle_heat_J,energy_residual_J,entropy_change_J_K,exergy_stored_J,exergy_in_J,exergy_destroyed_J,entropy_generated_J_K,exergy_efficiency,liquid_fraction,T_min_K,T_mean_K,T_max_K,thermal_residual,thermal_target,wall_seconds\n";
    double mass=0;for(auto &a:p)mass+=a.mass;
    const double e0=c.cp*(t0-c.tm);double now=0,chargeEnd=-1,lastSave=-1,initialEnergy=mass*e0;
    int saved=0,accepted=0;std::string error;
    try {
        Solver s(c,p);s.diagnosticPrefix=prefix;
        auto energy=[&](const std::vector<Particle>&q){double u=0;for(auto &a:q)u+=a.mass*a.enthalpy;return u-initialEnergy;};
        auto record=[&](bool frame) {
            auto ht=s.heatTotals.download();double u=energy(p),ds=0,lf=0,tmin=1e30,tmax=-1e30,tmean=0;
            for(auto &a:p){double t=temp(a.enthalpy,c);ds+=a.mass*entropy(a.enthalpy,c,t0);lf+=a.mass*liquidFraction(a.enthalpy,c);tmin=std::min(tmin,t);tmax=std::max(tmax,t);tmean+=a.mass*t;}
            double b=u-t0*ds,binheat=(1-t0/wall)*ht[0],destroy=binheat-b;
            int stage=chargeEnd<0?0:1;
            diag<<std::setprecision(17)<<accepted<<','<<now<<','<<stage<<','<<(stage?-1:wall)<<','<<u<<','<<ht[0]<<','<<ht[1]<<','<<ht[2]<<','<<u-ht[0]<<','<<ds<<','<<b<<','<<binheat<<','<<destroy<<','<<ds-ht[0]/wall<<','<<(binheat?b/binheat:0)<<','<<lf/mass<<','<<tmin<<','<<tmean/mass<<','<<tmax<<','<<s.heatInfo.residual<<','<<s.heatInfo.target<<','<<s.wallSeconds<<'\n';
            if(frame){save(bin,p);frames<<std::setprecision(17)<<accepted<<','<<now<<','<<stage<<'\n';frames.flush();lastSave=now;saved++;}
            if(accepted%50==0)diag.flush();
        };
        record(true);
        while(now<maxTime-1e-12 && (chargeEnd<0 || now<chargeEnd+holdDuration-1e-12)) {
            bool charging=chargeEnd<0;
            double dt=std::min(baseDt,maxTime-now);
            if(!charging)dt=std::min(dt,chargeEnd+holdDuration-now);
            auto before=p;auto heatBefore=s.heatTotals.download();int completedBefore=s.completed;
            double energyBefore=energy(p);
            // Refine only the last charging step to meet the same energy target.
            // Rejected trials restore all evolving thermal state and cumulative heat.
            for(int attempt=0;;attempt++) {
                s.timeOrigin=now-s.completed*dt;
                s.step(dt,false,true);p=s.particles.download();double u=energy(p);
                if(charging && u>mass*target+1e-7 && attempt<16) {
                    double factor=(mass*target-energyBefore)/(u-energyBefore);
                    s.particles.upload(before);s.heatTotals.upload(heatBefore);s.completed=completedBefore;p=before;
                    dt*=std::max(.01,std::min(.99,factor));continue;
                }
                if(charging && u>mass*target+1e-5)throw std::runtime_error("Charging endpoint refinement failed");
                break;
            }
            now+=dt;accepted++;
            bool targetReached=charging && mass*target-energy(p)<1e-6;
            record(targetReached || now-lastSave>=.04-1e-10 || now>=maxTime-1e-10 || (!charging&&now>=chargeEnd+holdDuration-1e-10));
            if(targetReached){chargeEnd=now;s.c.plate=-1;std::cout<<"CHARGE_TARGET time="<<std::setprecision(17)<<now<<" energy="<<energy(p)<<std::endl;}
            if(accepted%250==0)std::cout<<"step="<<accepted<<" time="<<now<<" energy="<<energy(p)<<" wall="<<s.wallSeconds<<std::endl;
        }
        if(lastSave!=now)record(true);
        if(chargeEnd<0)error="Charging target not reached within maximum time";
    }catch(const std::exception&e){error=e.what();std::cerr<<error<<std::endl;}
    std::ofstream status(prefix+".status.txt");
    status<<std::setprecision(17)<<"completed_steps="<<accepted<<"\nfinal_time="<<now<<"\ncharge_end_time="<<chargeEnd<<"\nsaved_frames="<<saved<<"\nparticles="<<p.size()<<"\nerror="<<error<<'\n';
    return error.empty()?0:1;
}
