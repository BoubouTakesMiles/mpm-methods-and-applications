// Included inside namespace objects. X-axis cylinder and annular disk.
// Circles have 64 planar facets. kind 5: allowed cylinder interior;
// kind 6: annular prism, size = {outer apothem, axial half-thickness, hole apothem}.
// Signed plane fields use mitered offsets for the particle footprint.
constexpr int tankFacets = 64;
constexpr double tankPi = 3.14159265358979323846;
CONTACT_HD Vec tankFacet(int i) {
    double angle=2*tankPi*i/tankFacets;
    return Vec{{0,cos(angle),sin(angle)}};
}
CONTACT_HD Distance tankDistance(const Object &o, Vec p) {
    Vec q=add(p,mul(-1,o.center));
    // Nearest polygon face normal can be selected directly in polar coordinates.
    int i=int(floor(atan2(q[2],q[1])*tankFacets/(2*tankPi)+.5));
    Vec radial=tankFacet(i);
    double support=dot(q,radial);
    if(o.kind==5) return Distance{o.size[0]-support,mul(-1,radial)};
    double outer=support-o.size[0], hole=o.size[2]-support, axial=fabs(q[0])-o.size[1];
    Distance d{outer,radial};
    if(hole>d.value) d=Distance{hole,mul(-1,radial)};
    if(axial>d.value) d=Distance{axial,Vec{{q[0]<0?-1.:1.,0,0}}};
    return d;
}
// Intersect a ray with an open halfspace n.q < limit, retaining entry normal.
CONTACT_HD bool tankClip(Vec n,double limit,Vec q,Vec delta,double &lo,double &hi,Vec &entry) {
    double gap=dot(n,q)-limit, rate=dot(n,delta);
    if(fabs(rate)<1e-18) return gap < -tolerance;
    if(gap>=-tolerance && rate>=0) return false;
    double t=-gap/rate;
    if(rate<0) {if(t>=lo || (lo==0. && gap>=-tolerance)){lo=fmax(0.,t);entry=n;}}
    else hi=fmin(hi,t);
    return hi>fmax(lo,0.)+1e-14;
}
CONTACT_HD int tankSweep(const Object&o,Vec start,Vec delta,double radius,double &fraction,Vec &normal) {
    Vec q=add(start,mul(-1,o.center));
    if(tankDistance(o,start).value<radius-1e-8) return -1;
    double best=2.;Vec hit{};
    if(o.kind==5) {
        for(int i=0;i<tankFacets;i++) {
            Vec n=tankFacet(i);double rate=dot(n,delta);
            if(rate<=1e-14*length(delta)) continue;
            // Valid starts can be a few ulps inside a face. Clamp the distance,
            // not a negative time fraction whose magnitude depends on speed.
            double t=fmax(0.,o.size[0]-radius-dot(n,q))/rate;
            if(t<=1. && t<best){best=t;hit=mul(-1,n);}
        }
    } else {
        // A disk is the union of 64 convex pieces: outer polygon + axial slab
        // + one outward halfspace of the inner polygon. Ray clipping finds
        // the first intersection even if an entire thin disk is crossed.
        double lo=0.,hi=1.;Vec entry{};
        if(!tankClip(Vec{{1,0,0}},o.size[1]+radius,q,delta,lo,hi,entry) ||
           !tankClip(Vec{{-1,0,0}},o.size[1]+radius,q,delta,lo,hi,entry)) return 0;
        for(int i=0;i<tankFacets;i++)
            if(!tankClip(tankFacet(i),o.size[0]+radius,q,delta,lo,hi,entry)) return 0;
        for(int i=0;i<tankFacets;i++) {
            double a=lo,b=hi;Vec n=entry;
            if(tankClip(mul(-1,tankFacet(i)),-o.size[2]+radius,q,delta,a,b,n) && a<best && a<=1.) {
                best=fmax(0.,a);hit=n;
            }
        }
    }
    if(best>1.) return 0;
    if(length(hit)<.5) return -1;
    fraction=best;normal=hit;return 1;
}
