#include "src/mpm_core.cuh"
using O=objects::Object;
constexpr double tankRadius=.1875, holeRadius=.0625, tankY=.4375;
std::vector<O> scene(int variant) {
    std::vector<O> out;
    O shell;shell.kind=5;shell.center=objects::Vec{{.5,tankY,.5}};shell.size[0]=tankRadius;out.push_back(shell);
    O left;left.center[0]=.1875;left.normal[0]=1;out.push_back(left);
    O right;right.center[0]=.8125;right.normal[0]=-1;out.push_back(right);
    if(variant)for(double x:{.390625,.609375}){O disk;disk.kind=6;disk.center=objects::Vec{{x,tankY,.5}};disk.size=objects::Vec{{tankRadius,.015625,holeRadius}};out.push_back(disk);}
    return out;
}
bool safe(const std::vector<O>&os,V x,double h) {
    for(auto&o:os)if(objects::distance(o,objects::Vec{{x[0],x[1],x[2]}}).value<h*.5-1e-9)return false;
    return true;
}
std::vector<Particle> fill(int variant,int n) {
    double h=.5/n;auto os=scene(variant);std::vector<Particle> p;
    int target=0;
    auto bare=scene(0);
    for(double y=.25+h/2;y<tankY-1e-9;y+=h)
        for(double x=.1875+h/2;x<.8125-1e-9;x+=h)
            for(double z=.3125+h/2;z<.6875-1e-9;z+=h)
                if(safe(bare,V{{x,y,z}},h))target++;
    // Select symmetric complete x-z layers. The last layer's mass is spread
    // uniformly over all its sites if the target ends inside it. Reference
    // volume and mass are reduced together; density stays exactly 1000 kg/m3.
    // No asymmetric partial strip is introduced at the free surface.
    int full=0;
    for(double y=.25+h/2;full<target && y<.7;y+=h) {
        std::vector<V> layer;
        for(double x=.1875+h/2;x<.8125-1e-9;x+=h)
            for(double z=.3125+h/2;z<.6875-1e-9;z+=h)
                if(safe(os,V{{x,y,z}},h))layer.push_back(V{{x,y,z}});
        if(layer.empty())continue;
        double weight=fmin(1.,double(target-full)/layer.size());
        for(auto&x:layer){Particle a{};a.x=x;a.f=eye();a.fp=eye();a.volume=weight*h*h*h;a.mass=1000*a.volume;a.phase=1;a.enthalpy=3000;p.push_back(a);}
        full+=int(layer.size());
    }
    if(full<target)throw std::runtime_error("Tank fill failed");
    return p;
}
void save(std::ofstream&out,const std::vector<Particle>&p){for(auto&a:p){double r[38];int j=0;for(double v:a.x.a)r[j++]=v;for(double v:a.v.a)r[j++]=v;for(double v:a.f.a)r[j++]=v;for(double v:a.fp.a)r[j++]=v;for(double v:a.affine.a)r[j++]=v;r[j++]=a.mass;r[j++]=a.volume;r[j++]=a.phase;r[j++]=a.enthalpy;r[j++]=a.spray;out.write((char*)r,sizeof(r));}out.flush();}
void geometry(std::ofstream&out,const std::vector<O>&os,double t){out<<std::setprecision(17)<<"{\"time\":"<<t<<",\"facets\":64,\"objects\":[";for(size_t i=0;i<os.size();i++){if(i)out<<',';auto&o=os[i];out<<"{\"kind\":"<<o.kind<<",\"center\":["<<o.center[0]<<','<<o.center[1]<<','<<o.center[2]<<"],\"size\":["<<o.size[0]<<','<<o.size[1]<<','<<o.size[2]<<"],\"normal\":["<<o.normal[0]<<','<<o.normal[1]<<','<<o.normal[2]<<"]}";}out<<"]}\n";out.flush();}
void contactCheck(){
    auto os=scene(1);auto shell=os[0],disk=os[3];double t;objects::Vec n;
    auto require=[](bool ok,const char*message){if(!ok)throw std::runtime_error(message);};
    require(objects::sweep(shell,objects::Vec{{.5,tankY,.5}},objects::Vec{{0,.3,0}},.01,t,n)==1 && fabs(t-(tankRadius-.01)/.3)<1e-10 && n[1]<-.99,"Tank radial sweep");
    require(objects::sweep(shell,objects::Vec{{.5,tankY+tankRadius-.01,.5}},objects::Vec{{0,0,.05}},.01,t,n)==1 && t>0,"Tank tangential facet sweep");
    require(objects::sweep(disk,objects::Vec{{.2,tankY,.5}},objects::Vec{{.4,0,0}},.01,t,n)==0,"Hole passage");
    require(objects::sweep(disk,objects::Vec{{.2,tankY+.12,.5}},objects::Vec{{.4,0,0}},.01,t,n)==1 && fabs(t-(.390625-.015625-.01-.2)/.4)<1e-10 && n[0]<-.99,"Disk front sweep");
    require(objects::sweep(disk,objects::Vec{{.390625,tankY,.5}},objects::Vec{{0,.1,0}},.01,t,n)==1 && fabs(t-(holeRadius-.01)/.1)<1e-10 && n[1]<-.99,"Hole rim sweep");
    require(objects::sweep(disk,objects::Vec{{.390625-.015625-.01,tankY+.12,.5}},objects::Vec{{.001,0,0}},.01,t,n)==1 && fabs(t)<1e-10 && n[0]<-.99,"Disk face zero-time contact");
    objects::Vec x{{.5,tankY+tankRadius-.01,.5}},v{{0,0,.05}};objects::Stats fs{},stats{};
    require(objects::advance(x,v,1,.01,1,0,&shell,1,-1,false,fs,stats),"Tangential shell advance");
    require(objects::distance(shell,x).value>=.01-1e-8,"Shell containment");
    x=objects::Vec{{.195335218490055,.42854989155854323,.3203245777667294}};
    v=objects::Vec{{-.019428201463972315,-.012263056142645265,.00082256164572941479}};
    require(objects::advance(x,v,1,.0078125,.0005,0,os.data(),int(os.size()),-1,false,fs,stats),"Roundoff start regression");
    std::cout<<"Geometry checks passed: shell collision, tangent motion, hole passage, disk interception, hole rim and containment.\n";
}
int main(int argc,char**argv){
    try{contactCheck();}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 2;}
    if(argc==2&&std::string(argv[1])=="--check")return 0;
    if(argc!=3)return 2;
    int variant,n,steps,stride;double dt;std::ifstream input(argv[1]);input>>variant>>n>>dt>>steps>>stride;if(!input)return 2;std::string prefix=argv[2];
    Params c;c.n=n;c.tn=n;c.floor=-1;c.mu=5000;c.bulk=555555.5555555556;c.viscosity=0;c.k=0;c.cp=100;c.latent=2000;c.tm=300;c.transfer[0]=0;c.transfer[1]=1;c.picFraction[1]=.05;
    c.solidWallContact=false;c.materialGridContact=false;
    auto os=scene(variant);c.objectCount=int(os.size());CHECK(cudaMemcpyToSymbol(sceneObjects,os.data(),os.size()*sizeof(O)));
    auto p=fill(variant,n);double mass=0;for(auto&a:p)mass+=a.mass;
    std::cout<<std::setprecision(17)<<"Initial particles="<<p.size()<<" mass_kg="<<mass<<std::endl;
    std::ofstream bin(prefix+".bin",std::ios::binary),times(prefix+".frames.csv"),geom(prefix+".geometry.jsonl"),diag(prefix+".steps.csv");times<<"step,time\n";diag<<"step,time,wall_seconds,regions,gravity_x\n";int done=0,saved=0,lastSaved=-1;std::string error;
    try{Solver s(c,p);s.diagnosticPrefix=prefix;
        auto record=[&](){save(bin,s.particles.download());double time=done*dt;times<<std::setprecision(17)<<done<<','<<time<<'\n';times.flush();geometry(geom,os,time);lastSaved=done;saved++;};record();
        for(int k=1;k<=steps;k++){
            double time=(k-1)*dt;s.c.gravity[0]=(time>=.4&&time<.9)?2.:0.;
            for(auto&w:s.regionSolvers)w->c.gravity=s.c.gravity;
            try{s.step(dt,true,false);}catch(...){if(lastSaved!=done)record();throw;}
            done=k;diag<<std::setprecision(17)<<k<<','<<k*dt<<','<<s.wallSeconds<<','<<s.regionCount<<','<<s.c.gravity[0]<<'\n';if(k%50==0)diag.flush();
            if(k%stride==0||k==steps)record();if(k%500==0)std::cout<<"completed "<<k<<'/'<<steps<<std::endl;
        }
    }catch(const std::exception&e){error=e.what();std::cerr<<error<<std::endl;}
    std::ofstream status(prefix+".status.txt");status<<"completed_steps="<<done<<"\nrequested_steps="<<steps<<"\nsaved_frames="<<saved<<"\nparticles="<<p.size()<<"\nerror="<<error<<'\n';return error.empty()?0:1;
}
