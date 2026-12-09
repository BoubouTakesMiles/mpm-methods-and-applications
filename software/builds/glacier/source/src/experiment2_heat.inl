 // Experiment 2 prototype: conservative pairwise Fourier exchange in enthalpy.
 // On an undeformed cubic lattice the six axial links have conductance k*h.
 // Compact radius 1.25*h excludes diagonal neighbours on that lattice.
 // This is a meshfree approximation, not an exact reconstructed interface.
 void particleHeatStep(double dt){
  auto p=next.download();const int n=int(p.size());
  auto T=[&](double e){return c.tm+std::min(e,0.)/c.cp+std::max(e-c.latent,0.)/c.cp;};
  struct Edge{int a,b;double g;};std::vector<Edge> edges;
  std::vector<double> h(n),degree(n,0),change(n),temp(n);
  long double energy0=0,scale=0;double low=1e300,high=-1e300;
  for(int i=0;i<n;i++){h[i]=cbrt(physicalVolume(p[i]));energy0+=(long double)p[i].mass*p[i].enthalpy;scale+=fabs(p[i].mass*p[i].enthalpy);low=std::min(low,T(p[i].enthalpy));high=std::max(high,T(p[i].enthalpy));}
  if(c.k>0)for(int i=0;i<n;i++)for(int j=0;j<i;j++){
   double length=.5*(h[i]+h[j]),radius=1.25*length,d2=0;
   bool far=false;for(int axis=0;axis<3;axis++){double d=p[i].x[axis]-p[j].x[axis];if(fabs(d)>=radius){far=true;break;}d2+=d*d;}if(far||d2>=radius*radius)continue;
   double distance=sqrt(d2),taper=std::min(1.,(radius-distance)/(.25*length));
   double area=2*h[i]*h[i]*h[j]*h[j]/(h[i]*h[i]+h[j]*h[j]);
   double g=c.k*area/std::max(distance,.1*length)*taper;
   edges.push_back({i,j,g});degree[i]+=g;degree[j]+=g;
  }
  double bound=dt;for(int i=0;i<n;i++)if(degree[i]>0)bound=std::min(bound,.45*p[i].mass*c.cp/degree[i]);
  int substeps=int(ceil(dt/bound));if(substeps<1||substeps>10000)throw std::runtime_error("Particle heat subcycle bound exceeded");
  double subdt=dt/substeps;
  for(int step=0;step<substeps;step++){
   std::fill(change.begin(),change.end(),0.);for(int i=0;i<n;i++)temp[i]=T(p[i].enthalpy);
   for(auto edge:edges){double q=subdt*edge.g*(temp[edge.b]-temp[edge.a]);change[edge.a]+=q;change[edge.b]-=q;}
   for(int i=0;i<n;i++){p[i].enthalpy+=change[i]/p[i].mass;double value=T(p[i].enthalpy);if(!std::isfinite(value)||value<low-1e-9||value>high+1e-9)throw std::runtime_error("Particle heat temperature bound failed");}
  }
  long double energy1=0;for(auto& a:p){energy1+=(long double)a.mass*a.enthalpy;if(a.enthalpy<=0)a.phase=0;else if(a.enthalpy>=c.latent)a.phase=1;updateEquilibriumVolume(a,c);if(a.phase){a.f=cbrt(det(a.f))*eye();a.fp=eye();}}
  double residual=fabs(double(energy1-energy0)),target=std::max(1e-12,1e-12*double(scale));
  if(residual>target)throw std::runtime_error("Particle heat energy conservation failed");
  heatInfo={substeps,residual,target};next.upload(p);
  auto totals=heatTotals.download();totals[2]+=double(energy1-energy0);heatTotals.upload(totals);
  std::ofstream log(diagnosticPrefix+".particle_heat.jsonl",std::ios::app);
  log<<std::setprecision(17)<<"{\"time\":"<<c.time<<",\"edges\":"<<edges.size()<<",\"substeps\":"<<substeps<<",\"energy_residual_J\":"<<residual<<",\"energy_target_J\":"<<target<<",\"temperature_min_bound_K\":"<<low<<",\"temperature_max_bound_K\":"<<high<<"}\n";
 }
