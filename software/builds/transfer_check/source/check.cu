#include "snapshot/mpm_core.cuh"

// Only this harness is new. All tested kernels come from the unedited snapshot.
void saveParticles(const std::string& name, const std::vector<Particle>& p) {
    std::ofstream out(name); out << std::setprecision(17);
    out << "x,y,z,vx,vy,vz,mass,volume,c00,c01,c02,c10,c11,c12,c20,c21,c22\n";
    for (const auto& a:p) {
        for (double x:a.x.a) out << x << ',';
        for (double v:a.v.a) out << v << ',';
        out << a.mass << ',' << a.volume;
        for (double c:a.affine.a) out << ',' << c;
        out << '\n';
    }
}
void saveBuffer(const std::string& name, const Buffer<double>& b) {
    auto x=b.download(); std::ofstream f(name,std::ios::binary);
    f.write(reinterpret_cast<const char*>(x.data()), x.size()*sizeof(double));
}
int main(int argc,char** argv) {try {
    if(argc!=8) throw std::runtime_error("check output-prefix samples-per-axis shift-in-h field transfer pic-fraction cycles");
    std::string prefix=argv[1],field=argv[4]; int nx=std::stoi(argv[2]), cycles=std::stoi(argv[7]);
    double shift=std::stod(argv[3]); Params c; c.n=32; c.tn=8; c.floor=-1; c.gravity=V{};
    c.transfer[0]=std::stoi(argv[5]); c.picFraction[0]=std::stod(argv[6]);
    std::vector<Particle> init; double width=.125,spacing=width/nx;
    for(int i=0;i<nx;i++)for(int j=0;j<nx;j++)for(int k=0;k<nx;k++) {
        Particle a{}; a.phase=0; a.mass=1000*spacing*spacing*spacing;
        a.volume=spacing*spacing*spacing; a.f=a.fp=eye(); a.enthalpy=-1000;
        a.x={{.4375+(i+.5)*spacing+shift/c.n,.4375+(j+.5)*spacing+shift/c.n,.4375+(k+.5)*spacing+shift/c.n}};
        if(field=="translation") a.v={{.2,-.1,.05}};
        if(field=="rotation") {a.affine(0,1)=-2;a.affine(1,0)=2;}
        if(field=="shear") a.affine(0,1)=2;
        for(int ax=0;ax<3;ax++)for(int d=0;d<3;d++)a.v[ax]+=a.affine(ax,d)*(a.x[d]-(.5+shift/c.n));
        if(c.transfer[0]!=0)a.affine=M{};
        init.push_back(a);
    }
    Solver s(c,init); saveParticles(prefix+"-p0.csv",init);
    for(int step=1;step<=cycles;step++) {
        s.error.zero();
        prepare<<<blocks(s.count),threads>>>(s.particles.p,s.count,c,s.fs.p,s.cs.p,s.tangent.p,s.stress.p,s.error.p,0);
        s.check(); s.sm.zero();s.sv.zero();s.lm.zero();s.lv.zero();s.cm.zero();s.cj.zero();s.cms.zero();
        raster<<<blocks(s.count),threads>>>(s.particles.p,s.count,s.fs.p,s.cs.p,c,s.sm.p,s.sv.p,s.lm.p,s.lv.p,s.cm.p,s.cj.p,s.cms.p);
        normalize<<<blocks(s.nf),threads>>>(s.nf,s.sm.p,s.sv.p,s.so.p,s.sroot.p,c);
        normalize<<<blocks(s.nf),threads>>>(s.nf,s.lm.p,s.lv.p,s.lo.p,s.lroot.p,c);
        if(step==1) {
            saveBuffer(prefix+"-cell-mass.bin",s.cm);saveBuffer(prefix+"-face-mass.bin",s.sm);saveBuffer(prefix+"-face-velocity.bin",s.sv);
            auto cs=s.cs.download();auto fs=s.fs.download();double partition=0,first=0;
            for(int p=0;p<s.count;p++)for(int axis=-1;axis<3;axis++) {
                double sw=0;double moment[3]={};
                for(int j=0;j<64;j++) {
                    auto st=axis<0?cs[p*64+j]:fs[p*192+axis*64+j];
                    int n=axis<0?c.n:c.n+1;int q[3]={st.id/(n*n),(st.id/n)%n,st.id%n};sw+=st.w;
                    for(int d=0;d<3;d++) moment[d]+=st.w*((q[d]+(axis==d?0.:.5))/c.n-init[p].x[d]);
                }
                partition=std::max(partition,std::abs(sw-1));
                for(double v:moment)first=std::max(first,std::abs(v));
            }
            std::ofstream f(prefix+"-stencil.json");f<<std::setprecision(17)<<"{\"max_partition_error\":"<<partition<<",\"max_first_moment_m\":"<<first<<"}";
        }
        // dt=0 freezes positions and deformation; grid velocity is left unchanged.
        gather<<<blocks(s.count),threads>>>(s.particles.p,s.count,s.fs.p,s.sv.p,s.so.p,s.lv.p,s.lo.p,0,c,s.next.p,s.error.p,s.floorTotals.p,s.objectTotals.p);
        s.check(); std::swap(s.particles.p,s.next.p);
        if(step==1||step==10||step==cycles) saveParticles(prefix+"-p"+std::to_string(step)+".csv",s.particles.download());
    }
    CHECK(cudaDeviceSynchronize());std::cout<<"completed "<<prefix<<"\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
