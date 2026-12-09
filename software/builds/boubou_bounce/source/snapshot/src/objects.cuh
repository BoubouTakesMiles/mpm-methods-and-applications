#pragma once
#include <cmath>
// Static convex mechanical geometry.
// The mechanical grid uses these signed distances and prescribed velocities;
// objects do not impose thermal boundary conditions.
#ifdef __CUDACC__
#define CONTACT_HD __host__ __device__
#else
#define CONTACT_HD
#endif
namespace objects {
constexpr int capacity = 64;
constexpr double tolerance = 1e-10;
struct Vec {
    double x[3]{};
    CONTACT_HD double &operator[](int i) {
        return x[i];
    }
    CONTACT_HD double operator[](int i) const {
        return x[i];
    }
};
CONTACT_HD Vec add(Vec a, Vec b) {
    for (int i = 0; i < 3; i++)
        a[i] += b[i];
    return a;
}
CONTACT_HD Vec mul(double s, Vec a) {
    for (int i = 0; i < 3; i++)
        a[i] *= s;
    return a;
}
CONTACT_HD double dot(Vec a, Vec b) {
    double d = 0;
    for (int i = 0; i < 3; i++)
        d += a[i] * b[i];
    return d;
}
CONTACT_HD double length(Vec a) {
    return sqrt(dot(a, a));
}
// kind: 0 allowed plane halfspace, 1 solid box, 2 solid sphere, 3 capped Y cylinder.
// size: box half extents; sphere radius in x; cylinder radius x and half-height y.
struct Object {
    int kind = 0, sticky = 0;
    Vec center, size, normal, velocity;
    double motionStart=0, motionEnd=0;
};
struct Distance {
    double value;
    Vec normal;
};
CONTACT_HD Distance localDistance(const Object &o, Vec p) {
    if(o.kind==4){
        Vec q=add(p,mul(-1,o.center));
        double radial=sqrt(q[0]*q[0]+q[1]*q[1]);
        double a=radial-o.size[0],b=fabs(q[2])-o.size[1];
        double u=fmax(a,0.),v=fmax(b,0.),r=sqrt(u*u+v*v),nr=0,nz=0;
        if(r>1e-30){nr=u/r;nz=copysign(v/r,q[2]);}
        else if(a>b)nr=1;else nz=q[2]<0?-1:1;
        Distance d;d.value=r+fmin(fmax(a,b),0.);
        d.normal=Vec{{radial>1e-30?nr*q[0]/radial:nr,radial>1e-30?nr*q[1]/radial:0,nz}};return d;
    }
    Vec q = add(p, mul(-1, o.center));
    Distance d{};
    if (o.kind == 0) {
        d.value = dot(q, o.normal);
        d.normal = o.normal;
        return d;
    }
    if (o.kind == 2) {
        double r = length(q);
        d.value = r - o.size[0];
        d.normal = r > 1e-30 ? mul(1 / r, q) : Vec{{1, 0, 0}};
        return d;
    }
    if (o.kind == 1) {
        Vec excess{}, outside{};
        int axis = 0;
        for (int i = 0; i < 3; i++) {
            excess[i] = fabs(q[i]) - o.size[i];
            outside[i] = fmax(excess[i], 0.);
            if (excess[i] > excess[axis])
                axis = i;
        }
        double r = length(outside);
        d.value = r + fmin(excess[axis], 0.);
        if (r > 1e-30) {
            for (int i = 0; i < 3; i++)
                d.normal[i] = copysign(outside[i] / r, q[i]);
        } else
            d.normal[axis] = q[axis] < 0 ? -1 : 1;
        return d;
    }
    double radial = sqrt(q[0] * q[0] + q[2] * q[2]);
    double a = radial - o.size[0], b = fabs(q[1]) - o.size[1];
    double u = fmax(a, 0.), v = fmax(b, 0.), r = sqrt(u * u + v * v);
    d.value = r + fmin(fmax(a, b), 0.);
    double nr = 0, ny = 0;
    if (r > 1e-30) {
        nr = u / r;
        ny = copysign(v / r, q[1]);
    } else if (a > b)
        nr = 1;
    else
        ny = q[1] < 0 ? -1 : 1;
    d.normal = {
        {radial > 1e-30 ? nr * q[0] / radial : nr, ny, radial > 1e-30 ? nr * q[2] / radial : 0}};
    return d;
}
CONTACT_HD Distance distance(const Object &o, Vec p, double time = 0) {
    Object at=o;at.center=add(o.center,mul(fmax(0.,fmin(time,o.motionEnd)-o.motionStart),o.velocity));
    return localDistance(at, p);
}
CONTACT_HD Vec surfaceVelocity(const Object&o,double time){return time>=o.motionStart&&time<o.motionEnd?o.velocity:Vec{};}
CONTACT_HD Object atTime(const Object&o,double time){Object at=o;at.center=add(o.center,mul(fmax(0.,fmin(time,o.motionEnd)-o.motionStart),o.velocity));at.velocity=Vec{};at.motionStart=at.motionEnd=0;return at;}
// Conservative advancement of a sphere centre through an exact convex SDF.
// Returns 0 for no hit, 1 for impact, -1 for an unresolved sweep (never ignored).
CONTACT_HD int sweep(const Object &o, Vec start, Vec delta, double radius, double &fraction,
                     Vec &normal) {
    double speed = length(delta);
    if (speed < 1e-30)
        return 0;
    double t = 0;
    for (int it = 0; it < 192; it++) {
        auto d = distance(o, add(start, mul(t, delta)));
        double gap = d.value - radius;
        if (gap < -1e-8)
            return -1;
        double approach = dot(d.normal, delta);
        // The supporting plane bounds the whole remaining ray. If even this
        // conservative bound stays within the existing position tolerance,
        // do not repeat a zero-time impact caused by tangent roundoff.
        if (gap + approach >= -tolerance)
            return 0;
        // Convex obstacle: a non-approaching ray cannot enter the inflated object.
        if (approach >= -1e-14 * speed)
            return 0;
        if (gap <= tolerance) {
            fraction = t;
            normal = d.normal;
            return 1;
        }
        // The current supporting plane is a lower bound on time to contact.
        double step = gap / (-approach);
        if (t + step > 1.)
            return 0;
        if (step < 1e-15)
            return -1;
        t += step;
    }
    return -1;
}
struct Stats {
    Vec impulse;
    double loss = 0, hits = 0;
};
CONTACT_HD bool advance(Vec &x, Vec &velocity, double mass, double radius, double dt, double time,
                        const Object *geometry, int count, double floor, bool stickyFloor,
                        Stats &floorStats, Stats &objectStats, Vec *transport = nullptr) {
    Vec &drift = transport ? *transport : velocity;
    Object ground;
    ground.center[1] = floor;
    ground.normal[1] = 1;
    ground.sticky = stickyFloor;
    double remaining = dt;
    for (int iteration = 0; iteration < 32 && remaining > 0; iteration++) {
        Vec delta = mul(remaining, drift), normal{};
        double earliest = 2;
        int hit = -2;
        for (int i = (floor >= 0 ? -1 : 0); i < count; i++) {
            const Object &o = i < 0 ? ground : geometry[i];
            double t = 0;
            Vec n{};
            double now=time+dt-remaining;
            auto at=atTime(o,now);auto wall=surfaceVelocity(o,now+.5*remaining);
            Vec relativeDelta=mul(remaining,add(drift,mul(-1,wall)));
            int result = sweep(at, x, relativeDelta, radius, t, n);
            if (result < 0){
#ifdef CONTACT_DEBUG
                printf("SWEEP_FAILURE time %.17g object %d remaining %.17g x %.17g %.17g %.17g delta %.17g %.17g %.17g gap %.17g\n",time,i,remaining,x[0],x[1],x[2],relativeDelta[0],relativeDelta[1],relativeDelta[2],distance(at,x).value-radius);
#endif
                return false;
            }
            if (result && t < earliest) {
                earliest = t;
                normal = n;
                hit = i;
            }
        }
        if (hit == -2) {
            x = add(x, delta);
            remaining = 0;
            break;
        }
        x = add(x, mul(earliest, delta));
        const Object &o = hit < 0 ? ground : geometry[hit];
        Vec wall=surfaceVelocity(o,time+dt-remaining+.5*remaining);
        if (transport) {
            double nd = dot(add(drift,mul(-1,wall)), normal);
            if (o.sticky)
                drift = wall;
            else if (nd < 0)
                drift = add(drift, mul(-nd, normal));
        }
        Vec before = velocity;
        double vn = dot(add(velocity,mul(-1,wall)), normal);
        if (o.sticky)
            velocity = wall;
        else if (vn < 0)
            velocity = add(velocity, mul(-vn, normal));
        Stats &stats = hit < 0 ? floorStats : objectStats;
        stats.impulse = add(stats.impulse, mul(mass, add(velocity, mul(-1, before))));
        stats.loss += .5 * mass * (dot(before, before) - dot(velocity, velocity));
        stats.hits++;
        remaining *= 1 - earliest;
    }
    if (remaining > 0){
#ifdef CONTACT_DEBUG
        printf("ITERATION_FAILURE time %.17g remaining %.17g x %.17g %.17g %.17g drift %.17g %.17g %.17g\n",time,remaining,x[0],x[1],x[2],drift[0],drift[1],drift[2]);
#endif
        return false;
    }
    for (int i = (floor >= 0 ? -1 : 0); i < count; i++) {
        const Object &o = i < 0 ? ground : geometry[i];
        if (distance(o, x, time+dt).value < radius - 1e-8){
#ifdef CONTACT_DEBUG
            printf("FINAL_GAP_FAILURE time %.17g object %d x %.17g %.17g %.17g gap %.17g\n",time,i,x[0],x[1],x[2],distance(o,x,time+dt).value-radius);
#endif
            return false;
        }
    }
    return true;
}
} // namespace objects
