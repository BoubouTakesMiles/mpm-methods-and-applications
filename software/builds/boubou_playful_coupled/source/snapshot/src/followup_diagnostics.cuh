#pragma once
// Read-only diagnostics. They do not change the mechanical or thermal update.
__global__ void followupStressValues(int n, const Particle *p, const Stencil *fs,
 const double *vel, const double *Jbar, Params c, double *out) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 for(int k=0;k<4;k++)out[4*i+k]=0;
 if(!p[i].phase||p[i].spray)return;
 M g;
 for(int a=0;a<3;a++)for(int j=0;j<64;j++){
  auto st=fs[192*i+64*a+j];
  for(int k=0;k<3;k++)g(a,k)+=vel[3*st.id+a]*st.grad[k];
 }
 M d=.5*(g+tr(g));d=d-(trace(d)/3)*eye();
 double square=0;for(double v:d.a)square+=v*v;
 double pressure=c.bulk*fmax(0.,1-Jbar[i]);
 out[4*i]=pressure;
 out[4*i+1]=2*c.viscosity*square*physicalVolume(p[i]);
 out[4*i+2]=pressure-2*c.viscosity*d(0,0);
 out[4*i+3]=sqrt(2*square);
}
