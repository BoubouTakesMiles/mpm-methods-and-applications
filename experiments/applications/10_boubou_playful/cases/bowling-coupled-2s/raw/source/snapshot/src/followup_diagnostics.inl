void followupStress(double dt, AveragedBulk &avg) {
 int step=int(llround(c.time/dt))+1;
 if(step!=1&&step%c.diagnosticStride)return;
 Buffer<double> data(4*count);
 followupStressValues<<<blocks(count),threads>>>(count,particles.p,fs.p,lv.p,avg.bar.p,c,data.p);
 auto d=data.download();auto p=particles.download();
 double volume=0,pressure=0,pmax=0,power=0,nearV=0,nearP=0,nearTraction=0,maxRate=0;
 double piston=.3+.10*fmax(0.,fmin(1.,(c.time-.2)/2.));
 if(c.objectCount){objects::Object first;CHECK(cudaMemcpyFromSymbol(&first,sceneObjects,sizeof(first)));if(first.kind==0&&first.normal[0]==1)piston=first.center[0];}
 for(int i=0;i<count;i++)if(p[i].phase&&!p[i].spray){
  double v=physicalVolume(p[i]);volume+=v;pressure+=v*d[4*i];pmax=fmax(pmax,d[4*i]);power+=d[4*i+1];maxRate=fmax(maxRate,d[4*i+3]);
  if(p[i].x[0]<piston+1./c.n){nearV+=v;nearP+=v*d[4*i];nearTraction+=v*d[4*i+2];}
 }
 bool header=!std::ifstream(diagnosticPrefix+".stress.csv").good();
 std::ofstream out(diagnosticPrefix+".stress.csv",std::ios::app);
 if(header)out<<"time,liquid_volume,mean_pressure_Pa,max_pressure_Pa,viscous_power_W,piston_layer_volume,piston_layer_pressure_Pa,piston_layer_compressive_x_stress_Pa,max_shear_rate\n";
 out<<std::setprecision(17)<<c.time+dt<<','<<volume<<','<<(volume?pressure/volume:0)<<','<<pmax<<','<<power<<','<<nearV<<','<<(nearV?nearP/nearV:0)<<','<<(nearV?nearTraction/nearV:0)<<','<<maxRate<<'\n';
}
void followupHeat(double dt) {
 int step=int(llround(c.time/dt))+1;
 if(step!=1&&step%c.diagnosticStride)return;
 auto t=tt.download(),d=delta.download();auto k=kind.download();
 double gridMin=1e30,gridMax=-1e30;
 for(int i=0;i<nt;i++)if(k[i]==1){gridMin=fmin(gridMin,t[i]+d[i]);gridMax=fmax(gridMax,t[i]+d[i]);}
 auto old=particles.download(),neu=next.download();double oldMin=1e30,oldMax=-1e30,newMin=1e30,newMax=-1e30;
 for(int i=0;i<count;i++){
  auto temp=[&](double e){return c.tm+fmin(e,0.)/c.cp+fmax(e-c.latent,0.)/c.cp;};
  oldMin=fmin(oldMin,temp(old[i].enthalpy));oldMax=fmax(oldMax,temp(old[i].enthalpy));newMin=fmin(newMin,temp(neu[i].enthalpy));newMax=fmax(newMax,temp(neu[i].enthalpy));
 }
 bool header=!std::ifstream(diagnosticPrefix+".heat.csv").good();std::ofstream out(diagnosticPrefix+".heat.csv",std::ios::app);
 if(header)out<<"time,grid_min_K,grid_max_K,old_particle_min_K,old_particle_max_K,new_particle_min_K,new_particle_max_K,residual,target\n";
 out<<std::setprecision(17)<<c.time+dt<<','<<gridMin<<','<<gridMax<<','<<oldMin<<','<<oldMax<<','<<newMin<<','<<newMax<<','<<heatInfo.residual<<','<<heatInfo.target<<'\n';
}
