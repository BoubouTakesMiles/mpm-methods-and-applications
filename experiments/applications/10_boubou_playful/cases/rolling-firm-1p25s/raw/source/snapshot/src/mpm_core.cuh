#pragma once
#define NOMINMAX
#include <windows.h>
#undef near
#undef far
#include "progress.hpp"
// Port of simulation/main.py: MACPhaseChangeGrid + ThermalLiquid + PaperThermal.
// FP64 throughout. All particle/grid assembly, constitutive work and Krylov
// vector operations run on CUDA. Host controls iterations and writes snapshots.
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/inner_product.h>
#include <thrust/reduce.h>
#include <thrust/transform_reduce.h>
#include <thrust/execution_policy.h>
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <functional>
#include <memory>
#include <map>
#include <sstream>
#include <limits>

#define HD __host__ __device__
#define GPU __device__
#define CHECK(call)                                                                                \
    do {                                                                                           \
        cudaError_t e = (call);                                                                    \
        if (e != cudaSuccess)                                                                      \
            throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(e));           \
    } while (0)
constexpr int threads = 128;
int blocks(int n) {
    return (n + threads - 1) / threads;
}
// GPU storage with explicit host upload/download operations.
template <class T> struct Buffer {
    T *p = nullptr;
    size_t n;
    explicit Buffer(size_t size) : n(size) {
        CHECK(cudaMalloc(&p, n * sizeof(T)));
    }
    ~Buffer() {
        cudaFree(p);
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    void zero() {
        CHECK(cudaMemset(p, 0, n * sizeof(T)));
    }
    void upload(const std::vector<T> &v) {
        if (v.size() != n)
            throw std::runtime_error("upload size");
        CHECK(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> v(n);
        CHECK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};
// Small fixed-size math types: V is a 3-vector; M is a row-major 3x3 matrix.
struct V {
    double a[3]{};
    HD double &operator[](int i) {
        return a[i];
    }
    HD double operator[](int i) const {
        return a[i];
    }
};
struct M {
    double a[9]{};
    HD double &operator()(int i, int j) {
        return a[3 * i + j];
    }
    HD double operator()(int i, int j) const {
        return a[3 * i + j];
    }
};
HD M eye() {
    M a;
    for (int i = 0; i < 3; i++)
        a(i, i) = 1;
    return a;
}
HD M operator+(M a, M b) {
    for (int i = 0; i < 9; i++)
        a.a[i] += b.a[i];
    return a;
}
HD M operator-(M a, M b) {
    for (int i = 0; i < 9; i++)
        a.a[i] -= b.a[i];
    return a;
}
HD M operator*(double s, M a) {
    for (int i = 0; i < 9; i++)
        a.a[i] *= s;
    return a;
}
HD M operator*(M a, M b) {
    M c;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++)
                c(i, j) += a(i, k) * b(k, j);
    return c;
}
HD M tr(M a) {
    M b;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            b(i, j) = a(j, i);
    return b;
}
HD double trace(M a) {
    return a(0, 0) + a(1, 1) + a(2, 2);
}
HD double dot(M a, M b) {
    double s = 0;
    for (int i = 0; i < 9; i++)
        s += a.a[i] * b.a[i];
    return s;
}
HD double det(M a) {
    return a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1)) -
           a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0)) +
           a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
}
HD M inverse(M a) {
    M b;
    double d = det(a);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            b(j, i) = (a((i + 1) % 3, (j + 1) % 3) * a((i + 2) % 3, (j + 2) % 3) -
                       a((i + 1) % 3, (j + 2) % 3) * a((i + 2) % 3, (j + 1) % 3)) /
                      d;
    return b;
}
GPU bool valid(M a) {
    for (double x : a.a)
        if (!isfinite(x))
            return false;
    return det(a) > 1e-6;
}
// One-sided Jacobi SVD avoids squaring the condition number in F^T F.
GPU void svd(M a, M &u, V &s, M &v) {
    v = eye();
    for (int sweep = 0; sweep < 24; sweep++) {
        bool changed = false;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                double aa = 0, bb = 0, ab = 0;
                for (int i = 0; i < 3; i++) {
                    aa += a(i, p) * a(i, p);
                    bb += a(i, q) * a(i, q);
                    ab += a(i, p) * a(i, q);
                }
                if (fabs(ab) <= 2e-16 * sqrt(aa * bb))
                    continue;
                double tau = (bb - aa) / (2 * ab),
                       t = copysign(1.0, tau) / (fabs(tau) + sqrt(1 + tau * tau));
                double c = 1 / sqrt(1 + t * t), sn = c * t;
                for (int i = 0; i < 3; i++) {
                    double ap = a(i, p), aq = a(i, q), vp = v(i, p), vq = v(i, q);
                    a(i, p) = c * ap - sn * aq;
                    a(i, q) = sn * ap + c * aq;
                    v(i, p) = c * vp - sn * vq;
                    v(i, q) = sn * vp + c * vq;
                }
                changed = true;
            }
        if (!changed)
            break;
    }
    for (int j = 0; j < 3; j++) {
        s[j] = sqrt(a(0, j) * a(0, j) + a(1, j) * a(1, j) + a(2, j) * a(2, j));
        for (int i = 0; i < 3; i++)
            u(i, j) = a(i, j) / s[j];
    }
}
#include "reference_svd.cuh"
#include "objects.cuh"
#include "contact_primal.hpp"
__constant__ objects::Object sceneObjects[objects::capacity];
// Simulation parameters and pointers to boundary data on the device.
struct Params {
    int n = 32, tn = 64;
    int experimentTransfer=-1, diagnosticStride=1;
    bool experimentSinglePressure=false, experimentGridOnly=false;
    double floor = .125, mu = 416666.6666666667, bulk = 555555.5555555556, viscosity = 0;
    double thetaC = .2, thetaS = .2, cp = 1000, tm = 300, latent = 20000, k = 1000, beta = 1,
           plate = -1, ambient = -1;
    // BOUBOU: optional spatial Dirichlet floor temperature. Original default unchanged.
    double plateRight = -1, plateX0 = 0, plateX1 = 1;
    bool brittleFragments = false;
    bool purelyElastic = false; // BOUBOU bounce: bypass plastic projection, retain elastic stress.
    double brittleStretch = .0075;
    bool hybridTotalBulk = false;
    bool coursePlasticity = false;
    double hardeningXi = 0, hardeningExponentLimit = 10;
    bool incompressibleWater = false;
    bool phaseDensity = false;
    double rhoSolid = 0, rhoLiquid = 0;
    V gravity{{0, -9.81, 0}};
    double *sprayAccounting = nullptr;
    int transfer[2] = {1, 1};
    double picFraction[2] = {.05, .05}; // 0=APIC, 1=PIC/FLIP
    bool stickyFloor = false, materialGridContact = false, solidWallContact = false;
    int objectCount = 0;
    double time = 0;
    const int *boundaryKinds = nullptr, *solidCells = nullptr;
    const double *boundaryVelocity = nullptr, *faceVolume = nullptr;
};
// Particle notation: x = position, v = velocity, f = elastic deformation,
// fp = plastic deformation, affine = affine velocity matrix; phase 0/1 = solid/liquid.
struct Particle {
    V x, v;
    double mass, volume;
    M f, fp;
    M affine{};
    double enthalpy;
    int phase;
    int spray = 0;
};
// Opt-in equilibrium volume; mass is invariant. F measures elastic deformation
// relative to the current thermally stress-free configuration.
HD double liquidFraction(double enthalpy, Params c) {
    return fmin(1., fmax(0., enthalpy / c.latent));
}
HD double equilibriumVolume(double mass, double enthalpy, Params c) {
    double f = liquidFraction(enthalpy, c);
    return mass * ((1 - f) / c.rhoSolid + f / c.rhoLiquid);
}
HD double physicalVolume(const Particle &a) {
    return a.volume * det(a.f) * det(a.fp);
}
// Preserve the existing reference-volume collision footprint. A deformation-
// following radius requires a separate expanding-contact sweep; it is not the
// material's physical surface and must not be used to measure displaced water.
HD double footprintRadius(const Particle &a, Params c) {
    return .5 * cbrt(a.volume);
}
HD void updateEquilibriumVolume(Particle &a, Params c) {
    if (!c.phaseDensity)
        return;
    double target = equilibriumVolume(a.mass, a.enthalpy, c);
    a.f = cbrt(a.volume / target) * a.f;
    a.volume = target;
}
// Course notes section 6.5, Eq. 87. Frozen during each mechanical solve.
HD double solidHardening(const Particle &a, Params c) {
    if (!c.coursePlasticity || a.phase)
        return 1.;
    double exponent = c.hardeningXi * (1. - det(a.fp));
    return exp(fmax(-c.hardeningExponentLimit, fmin(c.hardeningExponentLimit, exponent)));
}
// Approved hybrid: shear keeps course softening; bulk restores total volume.
// Fp remains the course history. This is a different constitutive law, not snow.
HD double bulkVolumeRatio(const Particle &a, Params c) {
    return det(a.f) * ((c.hybridTotalBulk && !a.phase) ? det(a.fp) : 1.);
}
HD double bulkModulus(const Particle &a, Params c) {
    return c.bulk * ((c.hybridTotalBulk && !a.phase) ? 1. : solidHardening(a, c));
}
struct Stencil {
    int id;
    double w;
    V grad;
};
GPU int index3(int x, int y, int z, int n) {
    return (x * n + y) * n + z;
}
GPU void coords(int id, int n, int &x, int &y, int &z) {
    z = id % n;
    y = (id / n) % n;
    x = id / (n * n);
}
GPU void basis(double r, double &w, double &d) {
    double x = fabs(r), s = r < 0 ? -1 : 1;
    w = d = 0;
    if (x < 1) {
        w = .5 * x * x * x - x * x + 2.0 / 3;
        d = s * (1.5 * x * x - 2 * x);
    } else if (x < 2) {
        w = (2 - x) * (2 - x) * (2 - x) / 6;
        d = -.5 * s * (2 - x) * (2 - x);
    }
}
GPU Stencil stencil(V pos, int slot, int axis, int n, double invh, double origin) {
    V q;
    int node[3];
    for (int i = 0; i < 3; i++) {
        q[i] = (pos[i] - origin) * invh - (axis == i ? 0 : .5);
        node[i] = int(floor(q[i])) - 1;
    }
    node[0] += slot / 16;
    node[1] += (slot / 4) % 4;
    node[2] += slot % 4;
    Stencil s;
    s.id =
        (node[0] < 0 || node[1] < 0 || node[2] < 0 || node[0] >= n || node[1] >= n || node[2] >= n)
            ? -1
            : index3(node[0], node[1], node[2], n);
    double w[3], d[3];
    for (int i = 0; i < 3; i++)
        basis(q[i] - node[i], w[i], d[i]);
    s.w = w[0] * w[1] * w[2];
    for (int i = 0; i < 3; i++)
        s.grad[i] = invh * d[i] * w[(i + 1) % 3] * w[(i + 2) % 3];
    return s;
}
// Course section 10.1, cubic D=h^2 I/3. Each MAC component uses its
// own translated lattice; affine stores B*D^-1, not the deformation gradient.
GPU V faceRelative(int id, int axis, Params c, V position) {
    int q[3];
    coords(id, c.n + 1, q[0], q[1], q[2]);
    V r;
    for (int j = 0; j < 3; j++)
        r[j] = (q[j] + (j == axis ? 0. : .5)) / c.n - position[j];
    return r;
}
GPU double transferVelocity(double pic, double flip, Params c, int phase) {
    return c.transfer[phase] == 0 ? pic
                                  : c.picFraction[phase] * pic + (1 - c.picFraction[phase]) * flip;
}
GPU bool freeFace(int id, int a, Params c, bool pressure) {
    if (c.boundaryKinds && c.boundaryKinds[3 * id + a])
        return false;
    int x, y, z;
    coords(id, c.n + 1, x, y, z);
    int q[3] = {x, y, z};
    // Geometry constraints are shared by shear, phase contact and pressure.
    if (pressure) {
        if (q[a] <= 0 || q[a] >= c.n)
            return false;
        for (int j = 0; j < 3; j++)
            if (j != a && q[j] >= c.n)
                return false;
    }
    return true;
}
#include "pressure_boundary.cuh"
__global__ void prepare(Particle *p, int count, Params c, Stencil *fs, Stencil *cs, double *tangent,
                        M *stress, int *error, double dt) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count)
        return;
    Particle &a = p[id];
    // Ballistic spray has no grid mass or grid stress. Its swept contact update
    // does not require a grid stencil, including outside the grid's padding.
    if(a.spray){
        for(int j=0;j<3;j++)if(!isfinite(a.x[j])||!isfinite(a.v[j]))atomicExch(error,2);
        if(!valid(a.f)||!valid(a.fp))atomicExch(error,4);
        stress[id]=M{};
        for(int j=0;j<64;j++)cs[64*id+j]=Stencil{};
        for(int j=0;j<192;j++)fs[192*id+j]=Stencil{};
        return;
    }
    for (double value : a.affine.a)
        if (!isfinite(value))
            atomicExch(error, 2);
    for (double value : a.v.a)
        if (!isfinite(value))
            atomicExch(error, 2);
    double speed = 0;
    for (int j = 0; j < 3; j++) {
        speed += a.v[j] * a.v[j];
        double q = a.x[j] * c.n;
        if (!isfinite(q) || q < 2 || q > c.n - 2.5)
            atomicExch(error, 1);
    }
    double limit = .25 / c.n / (sqrt(speed) + 1e-12);
    if (c.viscosity > 0)
        limit = fmin(limit, .1 * a.mass / (a.volume * det(a.f) * c.n * c.n * c.viscosity));
    if (dt > limit || !valid(a.f) || !valid(a.fp))
        atomicExch(error, 2);
    if (c.floor >= 0 && a.x[1] < c.floor + footprintRadius(a, c) - 1e-10)
        atomicExch(error, 8);
    if (a.phase == 0) {
        M u, v;
        V s;
        svd(a.f, u, s, v);
        bool clipped = false;
        M limited;
        for (int j = 0; j < 3; j++) {
            double t = fmin(1 + c.thetaS, fmax(1 - c.thetaC, s[j]));
            clipped |= (t != s[j]);
            for (int i = 0; i < 3; i++)
                limited(i, j) = u(i, j) * t;
        }
        if (!c.purelyElastic && !c.brittleFragments && (clipped || det(a.fp) != 1)) {
            M f = limited * tr(v), fp = inverse(f) * a.f * a.fp;
            if (c.coursePlasticity) {
                a.f = f;
                a.fp = fp;
            } else {
                double scale = cbrt(det(fp));
                a.f = scale * f;
                a.fp = (1 / scale) * fp;
            }
        }
        double mu = c.mu * solidHardening(a, c);
        double scale = pow(det(a.f), -1.0 / 3);
        M shape = scale * a.f;
        svd(shape, u, s, v);
        M rot = u * tr(v), first = 2 * mu * (shape - rot), it = tr(inverse(a.f));
        double contraction = dot(first, shape) / 3;
        // Use the same already-computed polar rotation in stress and its tangent.
        M tau = (shape - rot) * tr(shape);
        stress[id] = 2 * mu * (tau - (trace(tau) / 3) * eye());
        for (int j = 0; j < 9; j++) {
            M direction;
            direction.a[j] = 1;
            double t = dot(it, direction);
            M ds = scale * (direction - (t / 3) * a.f), rotated = tr(u) * ds * v, spin;
            for (int x = 0; x < 3; x++)
                for (int y = 0; y < 3; y++)
                    spin(x, y) = (rotated(x, y) - rotated(y, x)) / (s[x] + s[y]);
            M df = 2 * mu * (ds - u * spin * tr(v));
            double dc = (dot(df, shape) + dot(first, ds)) / 3;
            M result =
                scale * (df - (t / 3) * first) - dc * it + contraction * (it * tr(direction) * it);
            for (int i = 0; i < 9; i++)
                tangent[id * 81 + i * 9 + j] = a.volume * result.a[i];
        }
    } else {
        stress[id] = M{};
    }
    for (int s = 0; s < 64; s++) {
        cs[id * 64 + s] = stencil(a.x, s, -1, c.n, c.n, 0);
        if (cs[id * 64 + s].id < 0)
            atomicExch(error, 1);
        for (int axis = 0; axis < 3; axis++) {
            auto st = stencil(a.x, s, axis, c.n + 1, c.n, 0);
            fs[id * 192 + axis * 64 + s] = st;
            if (st.id < 0)
                atomicExch(error, 1);
        }
    }
}
__global__ void raster(const Particle *p, int count, const Stencil *fs, const Stencil *cs,
                       Params config, double *ms, double *vs, double *ml, double *vl, double *cm,
                       double *cj, double *cms) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count || p[id].spray)
        return;
    auto a = p[id];
    double *mass = a.phase ? ml : ms;
    double *vel = a.phase ? vl : vs;
    for (int s = 0; s < 64; s++) {
        auto c = cs[id * 64 + s];
        atomicAdd(cm + c.id, c.w * a.mass);
        atomicAdd(cj + c.id, c.w * a.mass * det(a.f));
        if (!a.phase)
            atomicAdd(cms + c.id, c.w * a.mass);
        for (int ax = 0; ax < 3; ax++) {
            auto f = fs[id * 192 + ax * 64 + s];
            int k = f.id * 3 + ax;
            atomicAdd(mass + k, f.w * a.mass);
            double speed = a.v[ax];
            if (config.transfer[a.phase] == 0) {
                V r = faceRelative(f.id, ax, config, a.x);
                for (int j = 0; j < 3; j++)
                    speed += a.affine(ax, j) * r[j];
            }
            atomicAdd(vel + k, f.w * a.mass * speed);
        }
    }
}
__global__ void normalize(int n, const double *m, double *v, double *old, double *root, Params c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        v[i] = m[i] > 0 ? v[i] / m[i] : 0;
        old[i] = v[i];
        root[i] = (m[i] > 0 && freeFace(i / 3, i % 3, c, false)) ? 1 / sqrt(m[i]) : 0;
    }
}
__global__ void viscous(const Particle *p, int count, const Stencil *fs, const double *v, M *stress,
                        Params c) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count || p[id].phase == 0 || p[id].spray)
        return;
    M g;
    for (int a = 0; a < 3; a++)
        for (int s = 0; s < 64; s++) {
            auto st = fs[id * 192 + a * 64 + s];
            for (int j = 0; j < 3; j++)
                g(a, j) += v[st.id * 3 + a] * st.grad[j];
        }
    M rate = .5 * (g + tr(g));
    rate = rate - (trace(rate) / 3) * eye();
    stress[id] = (2 * c.viscosity * det(p[id].f)) * rate;
}
__global__ void force(const Particle *p, int count, const Stencil *fs, const M *stress,
                      double *solidOut, double *liquidOut) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count || p[id].spray)
        return;
    double *out = p[id].phase ? liquidOut : solidOut;
    for (int a = 0; a < 3; a++)
        for (int s = 0; s < 64; s++) {
            auto st = fs[id * 192 + a * 64 + s];
            double f = 0;
            for (int j = 0; j < 3; j++)
                f += stress[id](a, j) * st.grad[j];
            atomicAdd(out + st.id * 3 + a, -p[id].volume * f);
        }
}
__global__ void kick(int n, const double *m, double *v, const double *f, Params c, double dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (m[i] > 0)
            v[i] += dt * (f[i] / m[i] + c.gravity[i % 3]);
    }
}
// G uses grad(w)^T F, exactly the reference's shear_gradient_matrix.
__global__ void shearGather(const Particle *p, int count, const Stencil *fs, const double *root,
                            const double *x, const double *tangent, M *response,
                            bool boundary = false) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count || p[id].phase != 0)
        return;
    M change;
    for (int a = 0; a < 3; a++)
        for (int s = 0; s < 64; s++) {
            auto st = fs[id * 192 + a * 64 + s];
            int k = st.id * 3 + a;
            double value = boundary ? (root[k] == 0 ? x[k] : 0) : root[k] * x[k];
            for (int j = 0; j < 3; j++)
                for (int k = 0; k < 3; k++)
                    change(a, j) += value * st.grad[k] * p[id].f(k, j);
        }
    M r;
    for (int i = 0; i < 9; i++)
        for (int j = 0; j < 9; j++)
            r.a[i] += tangent[id * 81 + i * 9 + j] * change.a[j];
    response[id] = r;
}
__global__ void shearScatter(const Particle *p, int count, const Stencil *fs, const M *response,
                             double *out) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count || p[id].phase != 0)
        return;
    M r = response[id] * tr(p[id].f);
    for (int a = 0; a < 3; a++)
        for (int s = 0; s < 64; s++) {
            auto st = fs[id * 192 + a * 64 + s];
            double v = 0;
            for (int k = 0; k < 3; k++)
                v += r(a, k) * st.grad[k];
            atomicAdd(out + st.id * 3 + a, v);
        }
}
__global__ void shearFinish(int n, const double *root, const double *x, double *out, double dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = x[i] + .5 * dt * dt * root[i] * out[i];
}
__global__ void shearRhs(int n, const double *root, const double *v, double *b,
                         const double *known = nullptr, double dt = 0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        b[i] = root[i] > 0 ? v[i] / root[i] - (known ? .5 * dt * dt * root[i] * known[i] : 0) : 0;
}
__global__ void shearReturn(int n, const double *root, const double *x, double *v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && root[i] > 0)
        v[i] = root[i] * x[i];
}
// Fixed-width six-neighbour systems store symmetric physical operators.
struct Row {
    int col[6];
    double off[6];
    double diag, b;
    int active;
};

GPU void pressureAdd(double value, double &hi, double &lo) {
    double sum = __dadd_rn(hi, value), v = __dsub_rn(sum, hi);
    double err = __dadd_rn(__dsub_rn(hi, __dsub_rn(sum, v)), __dsub_rn(value, v));
    double tail = __dadd_rn(lo, err);
    hi = __dadd_rn(sum, tail);
    lo = __dsub_rn(tail, __dsub_rn(hi, sum));
}
GPU double pressureDifference(double rh, double rl, double lh, double ll) {
    pressureAdd(-lh, rh, rl);
    pressureAdd(-ll, rh, rl);
    return __dadd_rn(rh, rl);
}
__global__ void pressureAccumulate(int n, double *hi, double *lo, const double *correction) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        pressureAdd(correction[i], hi[i], lo[i]);
}

#include "phase_contact.cuh"
#include "contact_fallback.hpp"
#include "coupled_variational.cuh"
#include "region_transfer.cuh"
#include "spray.cuh"
#include "particle_bulk.cuh"
#include "connect.cuh"
#include <cstdlib>
__global__ void pressureMask(int size, Params c, const double *m, const double *cm, int *active,
                             int *error) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= size)
        return;
    int q[3];
    coords(id, c.n, q[0], q[1], q[2]);
    bool ok = cm[id] > 1e-14 && (!c.solidCells || !c.solidCells[id]);
    for (int a = 0; a < 3; a++) {
        int hi[3] = {q[0], q[1], q[2]};
        hi[a]++;
        ok &= m[index3(q[0], q[1], q[2], c.n + 1) * 3 + a] > 1e-14 &&
              m[index3(hi[0], hi[1], hi[2], c.n + 1) * 3 + a] > 1e-14;
    }
    active[id] = ok;
    if (ok && (q[0] == 0 || q[1] == 0 || q[2] == 0 || q[0] == c.n - 1 || q[1] == c.n - 1 ||
               q[2] == c.n - 1))
        atomicExch(error, 3);
}
__global__ void pressureRows(int size, Params c, double dt, const double *m, const double *vel,
                             const double *cm, const double *cj, const int *active, Row *rows) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= size)
        return;
    Row r{};
    r.active = active[id];
    r.diag = 1;
    for (int j = 0; j < 6; j++)
        r.col[j] = -1;
    if (r.active) {
        double volume = cj[id] / cm[id], compliance = 1 / (c.bulk * volume * dt);
        r.diag = compliance;
        r.b = compliance * c.bulk * (1 - volume);
        int q[3];
        coords(id, c.n, q[0], q[1], q[2]);
        for (int a = 0; a < 3; a++)
            for (int side = 0; side < 2; side++) {
                int f[3] = {q[0], q[1], q[2]}, other[3] = {q[0], q[1], q[2]};
                f[a] += side;
                other[a] += side ? 1 : -1;
                int fi = index3(f[0], f[1], f[2], c.n + 1), slot = a * 2 + side, k = fi * 3 + a;
                // Include face flux before testing whether pressure can change it.
                r.b += (side ? -1 : 1) * c.n * vel[k];
                if (!freeFace(fi, a, c, true))
                    continue;
                double volume = c.faceVolume ? c.faceVolume[k] : 1. / (double(c.n) * c.n * c.n);
                double coeff = dt * c.n * c.n * volume / m[k];
                r.diag += coeff;
                int j = index3(other[0], other[1], other[2], c.n);
                if (active[j]) {
                    r.col[slot] = j;
                    r.off[slot] = -coeff;
                }
            }
    }
    rows[id] = r;
}

__global__ void gather(Particle *p, int count, const Stencil *fs, const double *vs,
                       const double *os, const double *vl, const double *ol, double dt, Params c,
                       Particle *next, int *error, double *floorTotals, double *objectTotals) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count)
        return;
    Particle a = p[id];
    if (a.spray) {
        next[id] = advanceSpray(a, c, dt, error, floorTotals, objectTotals);
        return;
    }
    const double *vel = a.phase ? vl : vs;
    const double *old = a.phase ? ol : os;
    M g, affine;
    V pic{}, change{};
    for (int ax = 0; ax < 3; ax++)
        for (int s = 0; s < 64; s++) {
            auto st = fs[id * 192 + ax * 64 + s];
            double v = vel[st.id * 3 + ax];
            pic[ax] += st.w * v;
            change[ax] += st.w * (v - old[st.id * 3 + ax]);
            V relative = faceRelative(st.id, ax, c, a.x);
            for (int j = 0; j < 3; j++) {
                g(ax, j) += v * st.grad[j];
                affine(ax, j) += 3 * c.n * c.n * st.w * v * relative[j];
            }
        }
    M dg = dt * g, inc = eye() + dg;
    int halvings = 0;
    while (det(inc) <= 0 && halvings < 32) {
        dg = .5 * dg;
        inc = eye() + dg;
        halvings++;
    }
    for (int j = 0; j < halvings; j++)
        inc = inc * inc;
    M trial = inc * a.f;
    // Liquid has elastic volume but no retained reference shear. Plastic volume
    // is unity in the baseline model. Course solids retain evolving Fp.
    if (a.phase) {
        a.f = cbrt(det(trial)) * eye();
        a.fp = eye();
    } else
        a.f = trial;
    if (!valid(trial) || !valid(a.f) || !valid(a.fp) ||
        (!c.coursePlasticity && fabs(det(a.fp) - 1) > 1e-9))
        atomicExch(error, 4);
    // Course 10.1: APIC returns PIC velocity plus the affine field. PIC/FLIP
    // blends velocity only; course 10.5 step 8 advects with PIC grid velocity.
    a.affine = affine;
    V transportVelocity = pic;
    V previousVelocity = a.v;
    for (int j = 0; j < 3; j++)
        a.v[j] = a.phase && (c.experimentTransfer<0||c.experimentTransfer==2) ? pic[j] + .97 * (previousVelocity[j] + change[j] - pic[j])
                         : transferVelocity(pic[j], a.v[j] + change[j], c, a.phase);
    if (a.phase && c.experimentTransfer<0) {
        double beta = det(trial) >= 1 ? 1. : 0.;
        double radius = footprintRadius(a, c);
        objects::Vec predicted{{a.x[0] + dt * previousVelocity[0],
                                a.x[1] + dt * previousVelocity[1],
                                a.x[2] + dt * previousVelocity[2]}};
        if (c.floor >= 0 && predicted[1] < c.floor + radius && previousVelocity[1] <= 0)
            beta = 0;
        for (int o = 0; o < c.objectCount; o++) {
            auto d = objects::distance(sceneObjects[o], predicted, c.time + dt);
            double inward = 0;
            for (int j = 0; j < 3; j++)
                inward += d.normal[j] * (previousVelocity[j]-objects::surfaceVelocity(sceneObjects[o],c.time+.5*dt)[j]);
            if (d.value < radius && inward <= 0)
                beta = 0;
        }
        for (int j = 0; j < 3; j++)
            transportVelocity[j] = pic[j] + beta * (a.v[j] - pic[j]);
    }
    // Fixed isotropic sample footprint, not a deformation-following material box.
    // Fluid-domain interior samples use energy-bounded reflected velocities;
    // solid-only mechanics has already constrained that same material grid field.
    if (c.objectCount || (c.solidWallContact && c.floor >= 0)) {
        objects::Vec x{{a.x[0], a.x[1], a.x[2]}}, v{{a.v[0], a.v[1], a.v[2]}};
        objects::Vec transport{{transportVelocity[0], transportVelocity[1], transportVelocity[2]}},
            expected = objects::add(x, objects::mul(dt, transport));
        objects::Stats fs{}, os{};
        if (!objects::advance(x, v, a.mass, footprintRadius(a, c), dt, c.time, sceneObjects,
                              c.objectCount, c.floor, c.stickyFloor, fs, os, &transport))
            atomicExch(error, 9);
        // Never silently repair a finite solid position error after computing F/C.
        // The particle sweep is only a geometric guard on the grid constraint.
        if (c.solidWallContact &&
            objects::length(objects::add(x, objects::mul(-1, expected))) > 1e-9)
            atomicExch(error, 10);
        for (int j = 0; j < 3; j++) {
            a.x[j] = x[j];
            a.v[j] = v[j];
            atomicAdd(floorTotals + j, fs.impulse[j]);
            atomicAdd(objectTotals + j, os.impulse[j]);
        }
        atomicAdd(floorTotals + 3, fs.loss);
        atomicAdd(floorTotals + 4, fs.hits);
        atomicAdd(objectTotals + 3, os.loss);
        atomicAdd(objectTotals + 4, os.hits);
    } else {
        const double surface = c.floor + footprintRadius(a, c), oldY = a.x[1];
        V before = a.v;
        for (int j = 0; j < 3; j++)
            a.x[j] += dt * transportVelocity[j];
        if (c.floor >= 0 &&
            (a.x[1] < surface || (c.stickyFloor && oldY <= surface + 1e-12 && a.v[1] <= 0))) {
            a.x[1] = surface;
            a.v[1] = fmax(a.v[1], 0.);
            if (c.stickyFloor)
                a.v = V{};
            double loss = 0;
            for (int j = 0; j < 3; j++) {
                atomicAdd(floorTotals + j, a.mass * (a.v[j] - before[j]));
                loss += before[j] * before[j] - a.v[j] * a.v[j];
            }
            atomicAdd(floorTotals + 3, .5 * a.mass * loss);
            atomicAdd(floorTotals + 4, 1.);
        }
    }
    for (int j = 0; j < 3; j++)
        if (!isfinite(a.x[j]) || a.x[j] * c.n < 2 || a.x[j] * c.n > c.n - 2.5)
            atomicExch(error, 1);
    next[id] = a;
}
GPU double temperature(double e, Params c) {
    return c.tm + fmin(e, 0.) / c.cp + fmax(e - c.latent, 0.) / c.cp;
}
__global__ void thermalRaster(const Particle *p, int count, Params c, double *m, double *mt,
                              double *fm, Stencil *cs, int *error) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count)
        return;
    int n = c.tn + 4;
    double origin = -2.5 / c.tn;
    for (int s = 0; s < 64; s++) {
        auto st = stencil(p[id].x, s, -1, n, c.tn, origin);
        cs[id * 64 + s] = st;
        if (st.id < 0) {
            atomicExch(error, 5);
            continue;
        }
        atomicAdd(m + st.id, st.w * p[id].mass);
        atomicAdd(mt + st.id, st.w * p[id].mass * temperature(p[id].enthalpy, c));
        for (int ax = 0; ax < 3; ax++) {
            auto f = stencil(p[id].x, s, ax, n + 1, c.tn, origin);
            if (f.id < 0) {
                atomicExch(error, 5);
                continue;
            }
            atomicAdd(fm + f.id * 3 + ax, f.w * p[id].mass);
        }
    }
}
// Thermal faces use padded uniform storage; each component's physical region
// matches the reference's axis-specific face-array shape.
__global__ void thermalClassify(int size, Params c, const double *m, double *t, const double *fm,
                                int *kind) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= size)
        return;
    int n = c.tn + 4, q[3];
    coords(id, n, q[0], q[1], q[2]);
    bool allmass = true, collision = (q[1] - 2.) / c.tn <= c.floor + 1e-12;
    for (int ax = 0; ax < 3; ax++)
        for (int side = 0; side < 2; side++) {
            int f[3] = {q[0], q[1], q[2]};
            f[ax] += side;
            allmass &= fm[index3(f[0], f[1], f[2], n + 1) * 3 + ax] > 0;
        }
    bool interior = m[id] > 0 && allmass && !collision;
    kind[id] = interior ? 1 : 0;
    t[id] = m[id] > 0 ? t[id] / m[id] : 0;
    if (collision && c.plate >= 0) {
        kind[id] = 2;
        double fraction = fmin(1., fmax(0., ((q[0] - 2.) / c.tn - c.plateX0) /
                                          (c.plateX1 - c.plateX0)));
        t[id] = c.plateRight >= 0 ? c.plate + fraction * (c.plateRight - c.plate) : c.plate;
    } else if (!interior && !collision && c.ambient >= 0) {
        kind[id] = 2;
        t[id] = c.ambient;
    }
}
// Dirichlet conductance uses the distance from the first interior thermal
// node to the physical floor (Shortley-Weller boundary distance).
GPU double thermalConductance(Params c, int id, int other, int axis, int otherKind) {
    int n = c.tn + 4;
    int iy = (id / n) % n, jy = (other / n) % n;
    double yi = (iy - 2.) / c.tn, yj = (jy - 2.) / c.tn;
    if (c.floor >= 0 && c.plate >= 0 && axis == 1 && otherKind == 2 && yj <= c.floor + 1e-12 &&
        yi > c.floor + 1e-12)
        return c.k / (c.tn * c.tn * (yi - c.floor));
    return c.k / c.tn;
}
__global__ void thermalRows(int size, Params c, double dt, const double *m, const double *t,
                            const double *fm, const int *kind, Row *rows) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= size)
        return;
    Row r{};
    r.diag = 1;
    r.active = kind[id] == 1;
    for (int s = 0; s < 6; s++)
        r.col[s] = -1;
    if (r.active) {
        int n = c.tn + 4, q[3];
        coords(id, n, q[0], q[1], q[2]);
        r.diag = m[id] * c.cp;
        for (int ax = 0; ax < 3; ax++)
            for (int side = 0; side < 2; side++) {
                int other[3] = {q[0], q[1], q[2]}, f[3] = {q[0], q[1], q[2]};
                other[ax] += side ? 1 : -1;
                f[ax] += side;
                if (other[ax] < 0 || other[ax] >= n)
                    continue;
                int j = index3(other[0], other[1], other[2], n);
                double y = (f[1] + (ax == 1 ? 0 : .5) - 2.5) / c.tn;
                if (kind[j] == 0 || (y < c.floor && c.plate < 0) ||
                    fm[index3(f[0], f[1], f[2], n + 1) * 3 + ax] <= 0)
                    continue;
                double g = dt * thermalConductance(c, id, j, ax, kind[j]);
                r.diag += g;
                r.b += g * (t[j] - t[id]);
                if (kind[j] == 1) {
                    r.col[ax * 2 + side] = j;
                    r.off[ax * 2 + side] = -g;
                }
            }
    }
    rows[id] = r;
}
__global__ void thermalReturn(int count, const Particle *old, Particle *next, Params c,
                              const Stencil *cs, const double *delta, const double *gridOld,
                              int *error) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count)
        return;
    double change = 0, pic = 0;
    for (int s = 0; s < 64; s++) {
        auto st = cs[id * 64 + s];
        change += st.w * delta[st.id];
        pic += st.w * gridOld[st.id];
    }
    double e = old[id].enthalpy +
               c.cp * (change + (1 - c.beta) * (pic - temperature(old[id].enthalpy, c)));
    if (!isfinite(e) || e < -c.cp * c.tm)
        atomicExch(error, 6);
    next[id].enthalpy = e;
    if (e <= 0)
        next[id].phase = 0;
    else if (e >= c.latent)
        next[id].phase = 1;
    updateEquilibriumVolume(next[id], c);
    // Canonicalize melted material even in heat-only stages; physical volume is retained.
    if (next[id].phase == 1) {
        next[id].f = cbrt(det(next[id].f)) * eye();
        next[id].fp = eye();
    }
}
__global__ void thermalAccounting(int size, Params c, double dt, const double *mass,
                                  const double *old, const double *delta, const double *fm,
                                  const int *kind, double *totals) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= size || kind[id] != 1)
        return;
    double boundary = 0;
    int n = c.tn + 4, q[3];
    coords(id, n, q[0], q[1], q[2]);
    for (int ax = 0; ax < 3; ax++)
        for (int side = 0; side < 2; side++) {
            int j[3] = {q[0], q[1], q[2]}, f[3] = {q[0], q[1], q[2]};
            j[ax] += side ? 1 : -1;
            f[ax] += side;
            if (j[ax] < 0 || j[ax] >= n)
                continue;
            int other = index3(j[0], j[1], j[2], n);
            double y = (f[1] + (ax == 1 ? 0 : .5) - 2.5) / c.tn;
            if (kind[other] == 2 && !(y < c.floor && c.plate < 0) &&
                fm[index3(f[0], f[1], f[2], n + 1) * 3 + ax] > 0)
                boundary += dt * thermalConductance(c, id, other, ax, kind[other]) *
                            (old[other] - old[id] - delta[id]);
        }
    atomicAdd(totals, boundary);
    atomicAdd(totals + 1, mass[id] * c.cp * delta[id]);
}
__global__ void particleAccounting(int count, const Particle *old, const Particle *next,
                                   double *totals) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < count)
        atomicAdd(totals + 2, old[id].mass * (next[id].enthalpy - old[id].enthalpy));
}
__global__ void rowAction(int n, const Row *rows, const double *x, double *out, bool scaled) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    auto r = rows[i];
    double s = scaled ? 1 / sqrt(r.diag) : 1;
    double v = r.diag * x[i] * s;
    for (int j = 0; j < 6; j++)
        if (r.col[j] >= 0)
            v += r.off[j] * x[r.col[j]] * (scaled ? 1 / sqrt(rows[r.col[j]].diag) : 1);
    out[i] = s * v;
}
// Accumulate b-A*x directly, retaining product and addition roundoff. Forming
// a rounded A*x first can obscure a small residual through cancellation.
GPU void residualAdd(double value, double &sum, double &correction) {
    double next = __dadd_rn(sum, value);
    double error = fabs(sum) >= fabs(value) ? __dadd_rn(__dsub_rn(sum, next), value)
                                            : __dadd_rn(__dsub_rn(value, next), sum);
    correction = __dadd_rn(correction, error);
    sum = next;
}
GPU void residualProduct(double a, double x, double &sum, double &correction) {
    double product = __dmul_rn(a, x), error = __fma_rn(a, x, -product);
    residualAdd(-product, sum, correction);
    residualAdd(-error, sum, correction);
}
__global__ void pressureResidual(int n, const Row *rows, const double *b, const double *x,
                                 const double *low, double *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    auto row = rows[i];
    double sum = b[i], correction = 0;
    residualProduct(row.diag, x[i], sum, correction);
    residualProduct(row.diag, low[i], sum, correction);
    for (int j = 0; j < 6; j++)
        if (row.col[j] >= 0) {
            residualProduct(row.off[j], x[row.col[j]], sum, correction);
            residualProduct(row.off[j], low[row.col[j]], sum, correction);
        }
    out[i] = __dadd_rn(sum, correction);
}
__global__ void rowRhs(int n, const Row *rows, double *b, bool scaled) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        b[i] = rows[i].b * (scaled ? 1 / sqrt(rows[i].diag) : 1);
}
__global__ void precondition(int n, const Row *rows, const double *r, double *z) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        z[i] = r[i] / rows[i].diag;
}
__global__ void unscale(int n, const Row *rows, double *x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] /= sqrt(rows[i].diag);
}
__global__ void combine(int n, double *out, const double *a, const double *b, double alpha,
                        double beta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = alpha * a[i] + beta * b[i];
}
__global__ void scaleValues(int n, const Row *rows, double *s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        s[i] = rows[i].active ? 1 / sqrt(rows[i].diag) : 1e300;
}
double inner(int n, const double *a, const double *b) {
    return thrust::inner_product(thrust::device, thrust::device_pointer_cast(a),
                                 thrust::device_pointer_cast(a + n), thrust::device_pointer_cast(b),
                                 0.0);
}
double l2norm(int n, const double *a) {
    return sqrt(inner(n, a, a));
}
void copy(int n, double *dst, const double *src) {
    CHECK(cudaMemcpy(dst, src, n * sizeof(double), cudaMemcpyDeviceToDevice));
}
void mix(int n, double *out, const double *a, const double *b, double alpha, double beta) {
    combine<<<blocks(n), threads>>>(n, out, a, b, alpha, beta);
}
struct SolveInfo {
    int iterations = 0;
    double residual = 0, target = 0;
};
struct Krylov {
    Buffer<double> r, p, ap, ar, z, tmp, pressureLow;
    explicit Krylov(int n) : r(n), p(n), ap(n), ar(n), z(n), tmp(n), pressureLow(n) {
    }
    SolveInfo cr(int n, const std::function<void(const double *, double *)> &action,
                 const double *b, double *x, double target, bool thermal) {
        action(x, tmp.p);
        mix(n, r.p, b, tmp.p, 1, -1);
        copy(n, p.p, r.p);
        action(r.p, ap.p);
        double gamma = inner(n, r.p, ap.p);
        for (int it = 0; it <= 500; it++) {
            if (l2norm(n, r.p) <= target) {
                action(x, tmp.p);
                mix(n, tmp.p, b, tmp.p, 1, -1);
                double actual = l2norm(n, tmp.p);
                if (actual <= (thermal ? 1.01 : 2) * target)
                    return {it, actual, target};
                if (!thermal) {
                    copy(n, r.p, tmp.p);
                    copy(n, p.p, r.p);
                    action(p.p, ap.p);
                }
            }
            if (it == 500)
                break;
            double den = inner(n, ap.p, ap.p);
            if (!(den > 1e-300))
                break;
            double alpha = (thermal ? gamma : inner(n, r.p, ap.p)) / den;
            mix(n, x, x, p.p, 1, alpha);
            mix(n, r.p, r.p, ap.p, 1, -alpha);
            action(r.p, ar.p);
            double next = inner(n, r.p, ar.p);
            double beta = thermal ? next / gamma : -inner(n, ar.p, ap.p) / den;
            mix(n, p.p, r.p, p.p, 1, beta);
            mix(n, ap.p, ar.p, ap.p, 1, beta);
            gamma = next;
        }
        throw std::runtime_error("CR failed, residual=" + std::to_string(l2norm(n, r.p)) +
                                 " target=" + std::to_string(target));
    }
    SolveInfo cg(int n, const Row *rows, const double *b, double *x, double target) {
        CHECK(cudaMemset(x, 0, n * sizeof(double)));
        pressureLow.zero();
        int iterations = 0, stalled = 0;
        double previous = std::numeric_limits<double>::infinity(), actual = previous;
        for (int refinement = 0; refinement <= 8; refinement++) {
            pressureResidual<<<blocks(n), threads>>>(n, rows, b, x, pressureLow.p, tmp.p);
            actual = l2norm(n, tmp.p);
            if (actual <= 2 * target)
                return {iterations, actual, target};
            if (!std::isfinite(actual) || refinement == 8 || iterations == 500)
                break;
            stalled = actual >= previous * .99 ? stalled + 1 : 0;
            if (stalled >= 2)
                break;
            previous = actual;
            copy(n, r.p, tmp.p);
            CHECK(cudaMemset(ar.p, 0, n * sizeof(double)));
            precondition<<<blocks(n), threads>>>(n, rows, r.p, z.p);
            copy(n, p.p, z.p);
            double rho = inner(n, r.p, z.p);
            double innerTarget = std::min(target, .1 * actual);
            while (iterations < 500 && l2norm(n, r.p) > innerTarget) {
                rowAction<<<blocks(n), threads>>>(n, rows, p.p, ap.p, false);
                double den = inner(n, p.p, ap.p);
                if (!(rho > 0 && den > 0) || !std::isfinite(rho) || !std::isfinite(den))
                    break;
                double alpha = rho / den;
                mix(n, ar.p, ar.p, p.p, 1, alpha);
                mix(n, r.p, r.p, ap.p, 1, -alpha);
                iterations++;
                precondition<<<blocks(n), threads>>>(n, rows, r.p, z.p);
                double next = inner(n, r.p, z.p);
                mix(n, p.p, z.p, p.p, 1, next / rho);
                rho = next;
            }
            pressureAccumulate<<<blocks(n), threads>>>(n, x, pressureLow.p, ar.p);
        }
        std::ostringstream error;
        error << std::setprecision(17) << "Refined pressure failed: residual=" << actual
              << " limit=" << 2 * target << " iterations=" << iterations;
        throw std::runtime_error(error.str());
    }
};

#include "solid_wall.cuh"
#include "integrated_kernels.cuh"
#include "averaged_bulk.cuh"

__global__ void projectExpandedLiquid(Particle *p, int count, double *totals) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || !p[i].phase)
        return;
    double J = det(p[i].f);
    atomicAdd(totals + 2, physicalVolume(p[i]));
    if (J > 1) {
        atomicAdd(totals, 1.);
        atomicAdd(totals + 1, p[i].volume * (J - 1));
        p[i].f = eye();
    }
}

// Host-side orchestration: owns device buffers and coordinates the numerical solves.
#include "followup_diagnostics.cuh"
struct Solver {
    #include "followup_diagnostics.inl"
    Buffer<double> projectionTotals{3};
    int mixedSteps = 0;
    double mixedRatioMax = 0, mixedContactMax = 0;
    bool connectionSpheres = false; // Installed, tested equal-volume cube reconstruction.
    Buffer<int> occupancy;
    Buffer<double> gsv, glv, gsc, gtc, gsj, totalP, contactS, contactL, beforeS, beforeL;
    int coupledIterations = 0;
    double coupledResidual = 0;

    std::unique_ptr<Buffer<int>> regionOwner, regionParent, regionIds;
    std::vector<std::vector<int>> regionMembership;
    std::vector<std::unique_ptr<Solver>> regionSolvers;
    std::vector<std::unique_ptr<Buffer<int>>> regionMaps;
    bool regionInitialized = false;
    std::vector<int> pressureGeometry;
    double variationalTarget = 1e-10;
    int regionCount = 1, maxRegionCount = 1;
    long long splitSteps = 0;
    Params c;
    int count, nc, nf, nt, ntf;
    Buffer<M> bulkCof;
    Buffer<double> bulkPP, bulkBaseS, bulkBaseL, bulkContactS, bulkContactL, bulkOldS, bulkOldL,
        bulkX, bulkDiff, bulkR, bulkDelta, bulkAction, bulkLambda;
    int bulkOuterMax = 0;
    double bulkResidualMax = 0, bulkRatioMax = 0;
    std::unique_ptr<AveragedBulk> mixedAvg;
    Buffer<Particle> particles, next, backup;
    Buffer<Stencil> fs, cs, ts;
    Buffer<double> fm, fv, ff, cm, cj, tangent, tm, tt, tf, solution, rhs, pressure, delta,
        heatTotals, floorTotals, objectTotals;
    Buffer<double> sm, sv, so, sf, sroot, lm, lv, lo, lf, lroot, cms;
    Buffer<V> normals;
    Buffer<double> controlVolume, wallVelocity, ghostSource;
    Buffer<int> solidCells, boundaryKinds;
    Buffer<M> stress, response;
    Buffer<int> active, kind, error, contactFree;
    Buffer<Row> pr, trw;
    Krylov krylov;
    Buffer<SolidWallRow> wallRows;
    Buffer<int> wallIds, wallFree;
    Buffer<double> wallLambda, wallExtrapolated, wallNext, wallResidual, wallImpulse, wallR, wallZ,
        wallP, wallAP, wallBase, wallHistory;
    int wallCapacity = 0, wallIterations = 0;
    double wallResidualMax = 0;
    SolveInfo shearInfo, pressureInfo, heatInfo;
    std::string diagnosticPrefix;
    double wallSeconds = 0, gpuMs = 0, timeOrigin = 0;
    int completed = 0, contactIterations = 0, contactRefinements = 0;
    double contactError = 0;
    cudaEvent_t stepBegin = nullptr, stepEnd = nullptr;
    ~Solver() {
        if (stepBegin)
            cudaEventDestroy(stepBegin);
        if (stepEnd)
            cudaEventDestroy(stepEnd);
    }
    Solver(Params config, const std::vector<Particle> &initial)
        : occupancy(64 * config.n * config.n * config.n),
          gsv(3 * (config.n + 1) * (config.n + 1) * (config.n + 1)), glv(gsv.n),
          gsc(config.n * config.n * config.n), gtc(gsc.n), gsj(gsc.n), totalP(gsc.n),
          contactS(gsv.n), contactL(gsv.n), beforeS(gsv.n), beforeL(gsv.n), c(config),
          count(int(initial.size())), nc(c.n * c.n * c.n),
          nf(3 * (c.n + 1) * (c.n + 1) * (c.n + 1)), nt((c.tn + 4) * (c.tn + 4) * (c.tn + 4)),
          ntf(3 * (c.tn + 5) * (c.tn + 5) * (c.tn + 5)), bulkCof(count), bulkPP(count),
          bulkBaseS(nf), bulkBaseL(nf), bulkContactS(nf), bulkContactL(nf), bulkOldS(nf),
          bulkOldL(nf), bulkX(nf), bulkDiff(nf), bulkR(nf), bulkDelta(nf), bulkAction(nf),
          bulkLambda(nc), particles(count), next(count), backup(count), fs(count * 192),
          cs(count * 64), ts(count * 64), fm(nf), fv(nf), ff(nf), cm(nc), cj(nc),
          tangent(count * 81), tm(nt), tt(nt), tf(ntf), solution(std::max(nf, nt)),
          rhs(std::max(nf, nt)), pressure(nc), delta(nt), heatTotals(3), floorTotals(5),
          objectTotals(6), sm(nf), sv(nf), so(nf), sf(nf), sroot(nf), lm(nf), lv(nf), lo(nf),
          lf(nf), lroot(nf), cms(nc), normals(nc), controlVolume(nf), wallVelocity(nf),
          ghostSource(nf), solidCells(nc), boundaryKinds(nf),
          wallRows(config.solidWallContact ? count * (config.objectCount + (config.floor >= 0))
                                           : 0),
          wallIds(config.solidWallContact ? count * (config.objectCount + (config.floor >= 0)) : 0),
          wallLambda(config.solidWallContact ? count * (config.objectCount + (config.floor >= 0))
                                             : 0),
          wallExtrapolated(
              config.solidWallContact ? count * (config.objectCount + (config.floor >= 0)) : 0),
          wallNext(config.solidWallContact ? count * (config.objectCount + (config.floor >= 0))
                                           : 0),
          wallResidual(config.solidWallContact ? count * (config.objectCount + (config.floor >= 0))
                                               : 0),
          wallHistory(config.solidWallContact ? count * (config.objectCount + (config.floor >= 0))
                                              : 0),
          wallBase(config.solidWallContact ? count * (config.objectCount + (config.floor >= 0))
                                           : 0),
          wallImpulse(config.solidWallContact ? nf : 0),
          wallFree(config.solidWallContact ? count * (config.objectCount + (config.floor >= 0))
                                           : 0),
          wallR(config.solidWallContact ? count * (config.objectCount + (config.floor >= 0)) : 0),
          wallZ(config.solidWallContact ? count * (config.objectCount + (config.floor >= 0)) : 0),
          wallP(config.solidWallContact ? count * (config.objectCount + (config.floor >= 0)) : 0),
          wallAP(config.solidWallContact ? count * (config.objectCount + (config.floor >= 0)) : 0),
          stress(count), response(count), active(nc), kind(nt), error(1), contactFree(nc), pr(nc),
          trw(nt), krylov(std::max(nf, nt)) {
        wallCapacity =
            config.solidWallContact ? count * (config.objectCount + (config.floor >= 0)) : 0;
        timeOrigin = c.time;
        wallHistory.zero();
        particles.upload(initial);
        heatTotals.zero();
        floorTotals.zero();
        objectTotals.zero();
        c.solidCells = solidCells.p;
        c.boundaryKinds = boundaryKinds.p;
        c.boundaryVelocity = wallVelocity.p;
        c.faceVolume = controlVolume.p;
        boundaryKinds.zero();
        solidCells.zero();
    }
    void wallAction(int contacts, const double *lambda, double *result) {
        wallImpulse.zero();
        solidWallScatter<<<blocks(contacts), threads>>>(contacts, wallIds.p, wallRows.p, fs.p,
                                                        lambda, wallImpulse.p);
        solidWallAction<<<blocks(contacts), threads>>>(contacts, wallIds.p, wallRows.p, fs.p, sm.p,
                                                       wallImpulse.p, result);
    }
    double wallKKT(int contacts) {
        wallAction(contacts, wallLambda.p, wallAP.p);
        solidWallIterate<<<blocks(contacts), threads>>>(contacts, wallIds.p, wallRows.p, fs.p, sm.p,
                                                        wallImpulse.p, wallLambda.p, wallNext.p,
                                                        wallResidual.p, true);
        return thrust::reduce(thrust::device, thrust::device_pointer_cast(wallResidual.p),
                              thrust::device_pointer_cast(wallResidual.p + contacts), 0.,
                              thrust::maximum<double>());
    }
    bool refineSolidWalls(int contacts) {
        auto dot = [&](const double *a, const double *b) {
            return thrust::inner_product(thrust::device, thrust::device_pointer_cast(a),
                                         thrust::device_pointer_cast(a + contacts),
                                         thrust::device_pointer_cast(b), 0.);
        };
        wallAction(contacts, wallLambda.p, wallAP.p);
        solidWallChoose<<<blocks(contacts), threads>>>(contacts, wallIds.p, wallRows.p,
                                                       wallLambda.p, wallAP.p, wallFree.p);
        for (int outer = 0; outer < 256; outer++) {
            copy(contacts, wallBase.p, wallLambda.p);
            wallAction(contacts, wallLambda.p, wallAP.p);
            solidWallResidual<<<blocks(contacts), threads>>>(
                contacts, wallIds.p, wallRows.p, wallFree.p, wallAP.p, wallR.p, wallZ.p, wallP.p);
            double rho = dot(wallR.p, wallZ.p);
            for (int it = 0; it < 1024; it++) {
                if (dot(wallR.p, wallR.p) < 1e-20)
                    break;
                wallAction(contacts, wallP.p, wallAP.p);
                double den = dot(wallP.p, wallAP.p);
                if (!(rho > 0 && den > 0))
                    break;
                solidWallCGUpdate<<<blocks(contacts), threads>>>(
                    contacts, wallIds.p, wallRows.p, wallFree.p, wallLambda.p, wallR.p, wallZ.p,
                    wallP.p, wallAP.p, rho / den);
                double next = dot(wallR.p, wallZ.p);
                solidWallDirection<<<blocks(contacts), threads>>>(contacts, wallZ.p, wallP.p,
                                                                  next / rho);
                rho = next;
            }
            solidWallStepLength<<<blocks(contacts), threads>>>(contacts, wallBase.p, wallLambda.p,
                                                               wallResidual.p);
            double alpha =
                thrust::reduce(thrust::device, thrust::device_pointer_cast(wallResidual.p),
                               thrust::device_pointer_cast(wallResidual.p + contacts), 1.,
                               thrust::minimum<double>());
            solidWallFeasibleStep<<<blocks(contacts), threads>>>(contacts, wallBase.p, wallLambda.p,
                                                                 wallFree.p, alpha);
            if (wallKKT(contacts) <= 1e-8)
                return true;
            if (alpha == 1)
                solidWallChoose<<<blocks(contacts), threads>>>(contacts, wallIds.p, wallRows.p,
                                                               wallLambda.p, wallAP.p, wallFree.p);
        }
        return false;
    }
    void solveSolidWalls(double dt) {
        if (!wallCapacity)
            return;
        int surfaces = c.objectCount + (c.floor >= 0);
        solidWallRows<<<blocks(wallCapacity), threads>>>(wallCapacity, surfaces, particles.p, fs.p,
                                                         c, dt, sv.p, wallRows.p);
        auto first = thrust::make_counting_iterator(0);
        auto end =
            thrust::copy_if(thrust::device, first, first + wallCapacity,
                            thrust::device_pointer_cast(wallIds.p), SolidWallActive{wallRows.p});
        int contacts = int(end - thrust::device_pointer_cast(wallIds.p));
        if (!contacts)
            return;
        solidWallWarmStart<<<blocks(contacts), threads>>>(contacts, wallIds.p, wallHistory.p,
                                                          wallLambda.p, wallExtrapolated.p);
        wallImpulse.zero();
        solidWallScatter<<<blocks(contacts), threads>>>(contacts, wallIds.p, wallRows.p, fs.p,
                                                        wallLambda.p, wallImpulse.p, true);
        solidWallBounds<<<blocks(contacts), threads>>>(contacts, wallIds.p, wallRows.p, fs.p, sm.p,
                                                       wallImpulse.p);
        double acceleration = 1;
        int it = 0;
        double residual = 0;
        for (; it <= 32; it++) {
            if (it % 16 == 0) {
                wallImpulse.zero();
                solidWallScatter<<<blocks(contacts), threads>>>(contacts, wallIds.p, wallRows.p,
                                                                fs.p, wallLambda.p, wallImpulse.p);
                solidWallIterate<<<blocks(contacts), threads>>>(
                    contacts, wallIds.p, wallRows.p, fs.p, sm.p, wallImpulse.p, wallLambda.p,
                    wallNext.p, wallResidual.p, true);
                residual =
                    thrust::reduce(thrust::device, thrust::device_pointer_cast(wallResidual.p),
                                   thrust::device_pointer_cast(wallResidual.p + contacts), 0.,
                                   thrust::maximum<double>());
                if (residual <= 1e-8)
                    break;
                if (it == 32) {
                    if (refineSolidWalls(contacts)) {
                        residual = wallKKT(contacts);
                        break;
                    }
                    std::ostringstream message;
                    message << std::scientific << wallKKT(contacts);
                    throw std::runtime_error("Solid wall contact KKT residual failed: " +
                                             message.str());
                }
            }
            wallImpulse.zero();
            solidWallScatter<<<blocks(contacts), threads>>>(contacts, wallIds.p, wallRows.p, fs.p,
                                                            wallExtrapolated.p, wallImpulse.p);
            solidWallIterate<<<blocks(contacts), threads>>>(contacts, wallIds.p, wallRows.p, fs.p,
                                                            sm.p, wallImpulse.p, wallExtrapolated.p,
                                                            wallNext.p, wallResidual.p, false);
            double next = .5 * (1 + sqrt(1 + 4 * acceleration * acceleration));
            solidWallExtrapolate<<<blocks(contacts), threads>>>(
                contacts, wallNext.p, wallLambda.p, wallExtrapolated.p, (acceleration - 1) / next);
            acceleration = next;
        }
        wallIterations = std::max(wallIterations, it);
        wallResidualMax = std::max(wallResidualMax, residual);
        wallAction(contacts, wallLambda.p, wallAP.p);
        solidWallApply<<<blocks(nf), threads>>>(nf, sm.p, wallImpulse.p, sv.p);
        solidWallAccounting<<<blocks(contacts), threads>>>(
            contacts, wallIds.p, wallRows.p, wallLambda.p, wallAP.p, floorTotals.p, objectTotals.p);
        wallHistory.zero();
        solidWallSave<<<blocks(contacts), threads>>>(contacts, wallIds.p, wallLambda.p,
                                                     wallHistory.p);
    }
    void boundary(double *velocity, const double *mass) {
        if (c.materialGridContact)
            return;
        imposeWallFaces<<<blocks(nf), threads>>>(nf, c, velocity);
        copy(nf, ghostSource.p, velocity);
        extendWallGhosts<<<blocks(nf), threads>>>(nf, c, mass, ghostSource.p, velocity);
    }
    void check() {
        CHECK(cudaGetLastError());
        int code = error.download()[0];
        if (code == 10)
            throw std::runtime_error(
                "Solid wall grid contact requires finite position correction; reduce dt or inspect contact geometry");
        if (code == 9)
            throw std::runtime_error(
                "Object contact sweep or simultaneous contact failed; reduce dt or inspect geometry");
        if (code == 8)
            throw std::runtime_error("Initial sample footprint penetrates floor");
        if (code)
            throw std::runtime_error("GPU state/stencil validation failed: " +
                                     std::to_string(code));
    }
    bool refineContact(int contacts, double target = 1e-8) {
        // Solve the same nonnegative quadratic problem on its identified free set.
        // Diagonally preconditioned CG resolves near-dependent contact rows that
        // projected gradient cannot resolve within its iteration budget.
        contactRefinements++;
        contactFree.zero();
        krylov.r.zero();
        krylov.z.zero();
        krylov.ap.zero();
        auto dotActive = [&](const double *a, const double *b) {
            auto first = thrust::make_counting_iterator(0);
            return thrust::transform_reduce(thrust::device, first, first + contacts,
                                            ContactDot{active.p, a, b}, 0., thrust::plus<double>());
        };
        auto maximum = [&]() {
            return thrust::reduce(thrust::device, thrust::device_pointer_cast(rhs.p),
                                  thrust::device_pointer_cast(rhs.p + contacts), 0.,
                                  thrust::maximum<double>());
        };
        for (int outer = 0; outer < 64; outer++) {
            contactChooseFree<<<blocks(contacts), threads>>>(contacts, active.p, pr.p, solution.p,
                                                             contactFree.p);
            contactRestrict<<<blocks(contacts), threads>>>(contacts, active.p, contactFree.p,
                                                           solution.p);
            contactLinearResidual<<<blocks(contacts), threads>>>(
                contacts, active.p, pr.p, contactFree.p, solution.p, krylov.r.p, rhs.p);
            krylov.p.zero();
            contactCGDirection<<<blocks(contacts), threads>>>(contacts, active.p, pr.p, krylov.r.p,
                                                              krylov.z.p, krylov.p.p, 0.);
            double rho = dotActive(krylov.r.p, krylov.z.p);
            bool solved = false;
            for (int it = 0; it < 2048; it++) {
                if (it % 8 == 0) {
                    contactLinearResidual<<<blocks(contacts), threads>>>(
                        contacts, active.p, pr.p, contactFree.p, solution.p, krylov.tmp.p, rhs.p);
                    if (maximum() <= .2 * target) {
                        solved = true;
                        break;
                    }
                    if (it > 0 && it % 256 == 0) {
                        copy(nc, krylov.r.p, krylov.tmp.p);
                        krylov.p.zero();
                        contactCGDirection<<<blocks(contacts), threads>>>(
                            contacts, active.p, pr.p, krylov.r.p, krylov.z.p, krylov.p.p, 0.);
                        rho = dotActive(krylov.r.p, krylov.z.p);
                    }
                }
                contactCGAction<<<blocks(contacts), threads>>>(
                    contacts, active.p, pr.p, contactFree.p, krylov.p.p, krylov.ap.p);
                double den = dotActive(krylov.p.p, krylov.ap.p);
                if (!(den > 0 && rho > 0)) {
                    contactLinearResidual<<<blocks(contacts), threads>>>(
                        contacts, active.p, pr.p, contactFree.p, solution.p, krylov.tmp.p, rhs.p);
                    solved = maximum() <= .2 * target;
                    break;
                }
                contactCGUpdate<<<blocks(contacts), threads>>>(
                    contacts, active.p, solution.p, krylov.r.p, krylov.p.p, krylov.ap.p, rho / den);
                contactCGPrecondition<<<blocks(contacts), threads>>>(contacts, active.p, pr.p,
                                                                     krylov.r.p, krylov.z.p);
                double next = dotActive(krylov.r.p, krylov.z.p);
                contactCGDirection<<<blocks(contacts), threads>>>(
                    contacts, active.p, pr.p, krylov.r.p, krylov.z.p, krylov.p.p, next / rho);
                rho = next;
            }
            if (!solved)
                return false;
            contactKKT<<<blocks(contacts), threads>>>(contacts, active.p, pr.p, solution.p, rhs.p);
            contactError = maximum();
            if (contactError <= target)
                return true;
        }
        return false;
    }
    bool fallbackContact(int contacts, double target = 1e-8) {
        auto rows = pr.download();
        auto ids = active.download();
        auto lambda = solution.download();
        // Preserve the repaired fallback's original compensated arithmetic budget.
        // The integrated caller additionally certifies the applied velocities.
        if (!feasibleContactFallback(rows, ids, contacts, lambda))
            return false;
        solution.upload(lambda);
        contactKKT<<<blocks(contacts), threads>>>(contacts, active.p, pr.p, solution.p, rhs.p);
        contactError = thrust::reduce(thrust::device, thrust::device_pointer_cast(rhs.p),
                                      thrust::device_pointer_cast(rhs.p + contacts), 0.,
                                      thrust::maximum<double>());
        return contactError <= 1e-8;
    }

    int primalFallbackCalls = 0;
    bool forcePrimalForTest = std::getenv("CAPSTONE_CONTACT_PRIMAL_ALWAYS") != nullptr;
    bool fallbackPrimalContact(int contacts, double target) {
        auto ids = active.download();
        auto nr = normals.download();
        auto ms = sm.download(), ml = lm.download(), vs = sv.download(), vl = lv.download();
        auto kinds = boundaryKinds.download();
        std::vector<int> map(2 * nf, -1), inverse;
        std::vector<PrimalContactRow> rows(contacts);
        auto column = [&](int key) {
            if (map[key] < 0) {
                map[key] = int(inverse.size());
                inverse.push_back(key);
            }
            return map[key];
        };
        for (int slot = 0; slot < contacts; slot++) {
            int id = ids[slot], q[3] = {id / (c.n * c.n), (id / c.n) % c.n, id % c.n};
            auto &row = rows[slot];
            double sum = 0, err = 0;
            for (int a = 0; a < 3; a++)
                for (int side = 0; side < 2; side++) {
                    int f[3] = {q[0], q[1], q[2]};
                    f[a] += side;
                    int k = 3 * ((f[0] * (c.n + 1) + f[1]) * (c.n + 1) + f[2]) + a;
                    if (ms[k] <= 1e-14 || ml[k] <= 1e-14 || kinds[k] || nr[id][a] == 0)
                        continue;
                    double b = .5 * nr[id][a];
                    row.c.emplace_back(column(k), b / sqrt(ms[k]));
                    row.c.emplace_back(column(nf + k), -b / sqrt(ml[k]));
                    double v = b * (vs[k] - vl[k]), e = std::fma(b, vs[k] - vl[k], -v),
                           next = sum + v, part = next - sum;
                    err += (sum - (next - part)) + (v - part) + e;
                    sum = next;
                }
            row.b = sum + err;
        }
        std::vector<double> lambda, du;
        PrimalContactStats info;
        bool ok = primalContactProjection(rows, int(inverse.size()), lambda, du, target, info);
        ++primalFallbackCalls;
        if (primalFallbackCalls == 1) {
            std::ofstream dump(diagnosticPrefix + ".primal_input.txt");
            dump << std::setprecision(17) << contacts << " " << inverse.size() << " " << target
                 << "\n";
            for (int i = 0; i < contacts; i++) {
                dump << ids[i] << " " << rows[i].b << " " << rows[i].c.size();
                for (auto a : rows[i].c)
                    dump << " " << a.first << " " << a.second;
                dump << "\n";
            }
        }
        double applied = 0;
        if (ok) {
            for (int j = 0; j < int(inverse.size()); j++) {
                int key = inverse[j];
                if (key < nf)
                    vs[key] += du[j] / sqrt(ms[key]);
                else {
                    key -= nf;
                    vl[key] += du[j] / sqrt(ml[key]);
                }
            }
            std::vector<double> x(solution.n, 0);
            for (int i = 0; i < contacts; i++)
                x[ids[i]] = lambda[i];
            // Certify the actual velocities, not an assembled normal equation.
            for (int slot = 0; slot < contacts; slot++) {
                int id = ids[slot], q[3] = {id / (c.n * c.n), (id / c.n) % c.n, id % c.n};
                double gap = 0;
                for (int a = 0; a < 3; a++)
                    for (int side = 0; side < 2; side++) {
                        int f[3] = {q[0], q[1], q[2]};
                        f[a] += side;
                        int k = 3 * ((f[0] * (c.n + 1) + f[1]) * (c.n + 1) + f[2]) + a;
                        if (ms[k] > 1e-14 && ml[k] > 1e-14 && !kinds[k])
                            gap = std::fma(.5 * nr[id][a], vs[k] - vl[k], gap);
                    }
                applied = std::max(applied, lambda[slot] > 0 ? fabs(gap) : std::max(0., gap));
            }
            ok = applied <= target;
            if (ok) {
                sv.upload(vs);
                lv.upload(vl);
                solution.upload(x);
                contactError = applied;
            }
        }
        std::ofstream log(diagnosticPrefix + ".primal.jsonl", std::ios::app);
        log << std::setprecision(17) << "{\"time\":" << c.time << ",\"rows\":" << contacts
            << ",\"dimensions\":" << inverse.size() << ",\"success\":" << (ok ? "true" : "false")
            << ",\"iterations\":" << info.iterations << ",\"active\":" << info.active
            << ",\"primal_residual\":" << info.residual << ",\"applied_residual\":" << applied
            << ",\"target\":" << target << "}\n";
        return ok;
    }
    void solveContact(const double *warm = nullptr, const int *normalMask = nullptr,
                      double target = 1e-8) {
        phaseNormals<<<blocks(nc), threads>>>(nc, c, cm.p, cms.p, normals.p);
        if (normalMask)
            integratedMaskNormals<<<blocks(nc), threads>>>(nc, normals.p, normalMask);
        contactRows<<<blocks(nc), threads>>>(nc, c, normals.p, sm.p, lm.p, sv.p, lv.p, pr.p);
        auto first = thrust::make_counting_iterator(0);
        auto end = thrust::copy_if(thrust::device, first, first + nc,
                                   thrust::device_pointer_cast(active.p), ActiveContactRow{pr.p});
        int contacts = int(end - thrust::device_pointer_cast(active.p));
        if (warm) {
            copy(nc, solution.p, warm);
            copy(nc, krylov.p.p, warm);
        } else {
            CHECK(cudaMemset(solution.p, 0, nc * sizeof(double)));
            CHECK(cudaMemset(krylov.p.p, 0, nc * sizeof(double)));
        }
        contactIterations = 0;
        contactError = 0;
        double acceleration = 1;
        if (contacts == 0)
            return;
        if (forcePrimalForTest) {
            if (!fallbackPrimalContact(contacts, target))
                throw std::runtime_error("Forced primal contact test failed");
            return;
        }
        // Accelerated projected gradient in the diagonal mass metric. The step
        // remains 1/2 from the operator's spectral bound; no contact tolerance is relaxed.
        for (int iteration = 0; iteration <= 1024; iteration++) {
            if (iteration % 8 == 0) {
                contactResidualActive<<<blocks(contacts), threads>>>(contacts, active.p, pr.p,
                                                                     solution.p, rhs.p);
                contactError = thrust::reduce(thrust::device, thrust::device_pointer_cast(rhs.p),
                                              thrust::device_pointer_cast(rhs.p + contacts), 0.,
                                              thrust::maximum<double>());
                if (contactError <= target) {
                    contactIterations = iteration;
                    break;
                }
                if (iteration == 1024) {
                    if (refineContact(contacts, target) || fallbackContact(contacts, target)) {
                        contactIterations = iteration;
                        break;
                    }
                    if (fallbackPrimalContact(contacts, target)) {
                        contactIterations = iteration;
                        return;
                    }
                    auto rows = pr.download();
                    auto ids = active.download();
                    auto lambda = solution.download();
                    std::ofstream dump(diagnosticPrefix + ".contact_failure.txt");
                    dump << std::setprecision(17);
                    for (int slot = 0; slot < contacts; slot++) {
                        int i = ids[slot];
                        auto r = rows[i];
                        dump << i << " " << r.diag << " " << r.b << " " << lambda[i];
                        for (int k = 0; k < 6; k++)
                            dump << " " << r.col[k] << " " << r.off[k];
                        dump << "\n";
                    }
                    std::ostringstream message;
                    message << std::scientific << std::setprecision(17) << contactError;
                    throw std::runtime_error("Phase normal-contact residual failed: " +
                                             message.str());
                }
            }
            contactJacobiActive<<<blocks(contacts), threads>>>(contacts, active.p, pr.p, krylov.p.p,
                                                               krylov.tmp.p);
            double nextAcceleration = .5 * (1 + sqrt(1 + 4 * acceleration * acceleration)),
                   beta = (acceleration - 1) / nextAcceleration;
            contactExtrapolateActive<<<blocks(contacts), threads>>>(
                contacts, active.p, krylov.tmp.p, solution.p, krylov.p.p, beta);
            acceleration = nextAcceleration;
        }
        copy(nf, beforeS.p, sv.p);
        copy(nf, beforeL.p, lv.p);
        contactReturn<<<blocks(nf), threads>>>(nf, c, normals.p, solution.p, sm.p, lm.p, sv.p,
                                               lv.p);
        // A rounded normal-equation certificate can pass while applying its
        // cancelling impulses fails. Trigger the primal fallback on that case too.
        contactRows<<<blocks(nc), threads>>>(nc, c, normals.p, sm.p, lm.p, sv.p, lv.p, pr.p);
        integratedContactCheck<<<blocks(contacts), threads>>>(contacts, active.p, pr.p, solution.p,
                                                              rhs.p);
        double appliedError = thrust::reduce(thrust::device, thrust::device_pointer_cast(rhs.p),
                                             thrust::device_pointer_cast(rhs.p + contacts), 0.,
                                             thrust::maximum<double>());
        if (appliedError > target) {
            copy(nf, sv.p, beforeS.p);
            copy(nf, lv.p, beforeL.p);
            if (!fallbackPrimalContact(contacts, target)) {
                std::ostringstream message;
                message << std::scientific << std::setprecision(17) << appliedError;
                throw std::runtime_error("Applied phase contact failed after primal fallback: " +
                                         message.str());
            }
        } else
            contactError = appliedError;
    }

    void solveVariational(double dt, bool initialize = true) {
        if (initialize) {
            occupancy.zero();
            domainOccupancy<<<blocks(count), threads>>>(particles.p, count, c, occupancy.p);
            gsv.zero();
            glv.zero();
            gsc.zero();
            gtc.zero();
            gsj.zero();
            phaseVolumes<<<blocks(count), threads>>>(particles.p, count, fs.p, cs.p, gsv.p, glv.p,
                                                     gsc.p, gtc.p, gsj.p);
            mixtureVelocity<<<blocks(nf), threads>>>(nf, sm.p, lm.p, sv.p, lv.p, fm.p, fv.p);
            geometricMask<<<blocks(nc), threads>>>(nc, c, occupancy.p, fm.p, active.p);
            // Contact uses active/pr scratch; preserve the pressure geometry mask.
            pressureGeometry = active.download();
            totalP.zero();
            contactS.zero();
            contactL.zero();
        }
        auto assemble = [&]() {
            active.upload(pressureGeometry);
            variationalRows<<<blocks(nc), threads>>>(nc, c, dt, sm.p, lm.p, sv.p, lv.p, gsv.p,
                                                     glv.p, gsc.p, gtc.p, gsj.p, cm.p, cj.p,
                                                     active.p, totalP.p, pr.p);
            rowRhs<<<blocks(nc), threads>>>(nc, pr.p, rhs.p, false);
        };
        assemble();
        double initialResidual = l2norm(nc, rhs.p);
        if (initialize)
            variationalTarget = std::max(1e-10, 1e-9 * initialResidual);
        double target = variationalTarget;
        for (int iteration = 0; iteration < 256; iteration++) {
            if (iteration)
                assemble();
            double residual = l2norm(nc, rhs.p);
            if (residual > target) {
                pressureInfo =
                    krylov.cg(nc, pr.p, rhs.p, pressure.p, std::max(1e-12, .05 * target));
                variationalReturn<<<blocks(nf), threads>>>(nf, c, dt, sm.p, lm.p, gsv.p, glv.p,
                                                           active.p, pressure.p,
                                                           krylov.pressureLow.p, sv.p, lv.p);
                accumulatePressure<<<blocks(nc), threads>>>(nc, totalP.p, pressure.p,
                                                            krylov.pressureLow.p);
            }
            boundary(sv.p, sm.p);
            boundary(lv.p, lm.p);
            // Undo old contact correction, then minimize over contact with pressure fixed.
            mix(nf, sv.p, sv.p, contactS.p, 1, -1);
            mix(nf, lv.p, lv.p, contactL.p, 1, -1);
            copy(nf, beforeS.p, sv.p);
            copy(nf, beforeL.p, lv.p);
            solveContact();
            mix(nf, contactS.p, sv.p, beforeS.p, 1, -1);
            mix(nf, contactL.p, lv.p, beforeL.p, 1, -1);
            assemble();
            coupledResidual = l2norm(nc, rhs.p);
            coupledIterations = iteration + 1;
            if (coupledResidual <= target && contactError <= 1e-8) {
                copy(nc, pressure.p, totalP.p);
                return;
            }
        }
        std::ostringstream message;
        message << "Coupled variational residual failed: " << coupledResidual << " target "
                << target;
        throw std::runtime_error(message.str());
    }

    double variationalResidual(double dt) {
        active.upload(pressureGeometry);
        variationalRows<<<blocks(nc), threads>>>(nc, c, dt, sm.p, lm.p, sv.p, lv.p, gsv.p, glv.p,
                                                 gsc.p, gtc.p, gsj.p, cm.p, cj.p, active.p,
                                                 totalP.p, pr.p);
        rowRhs<<<blocks(nc), threads>>>(nc, pr.p, rhs.p, false);
        return l2norm(nc, rhs.p);
    }
    void mixedAverage(const double *input, double *output, bool transpose) {
        mixedAvg->scatter(input, transpose);
        avgNormalize<<<blocks(nc), threads>>>(nc, nullptr, mixedAvg->weights.p, nullptr,
                                              mixedAvg->grid.p, nullptr);
        mixedAvg->gather(output, transpose);
    }
    void bulkState(double dt) {
        sf.zero();
        lf.zero();
        auto &a = *mixedAvg;
        avgKinematics<<<blocks(count), threads>>>(count, particles.p, fs.p, sv.p, lv.p, c, dt,
                                                  bulkCof.p, a.J.p, error.p);
        check();
        mixedAverage(a.J.p, a.bar.p, false);
        avgPressure<<<blocks(count), threads>>>(count, particles.p, a.bar.p, a.value.p,
                                                a.compressionMask.p, c.bulk, false);
        mixedAverage(a.value.p, a.temp.p, true);
        avgForce<<<blocks(count), threads>>>(count, particles.p, fs.p, bulkCof.p, a.J.p, a.temp.p,
                                             c, sf.p, lf.p);
        avgDiagnosticPressure<<<blocks(count), threads>>>(count, particles.p, a.J.p, a.bar.p,
                                                          bulkPP.p, c);
    }
    void bulkMatrix(int phase, const double *x, double *out, double dt, bool tangentBulk) {
        auto root = phase ? lroot.p : sroot.p;
        CHECK(cudaMemset(out, 0, nf * sizeof(double)));
        if (tangentBulk) {
            if (!phase)
                particleBulkTangent<<<blocks(count), threads>>>(count, particles.p, fs.p, bulkCof.p,
                                                                root, x, out, c, phase);
            else {
                auto &a = *mixedAvg;
                avgDirection<<<blocks(count), threads>>>(count, particles.p, fs.p, bulkCof.p, root,
                                                         x, a.temp.p);
                mixedAverage(a.temp.p, a.bar.p, false);
                avgPressure<<<blocks(count), threads>>>(count, particles.p, a.bar.p, a.value.p,
                                                        a.compressionMask.p, c.bulk, true);
                mixedAverage(a.value.p, a.temp.p, true);
                avgTangentReturn<<<blocks(count), threads>>>(count, particles.p, fs.p, bulkCof.p,
                                                             a.temp.p, out);
            }
        }
        if (!phase) {
            ff.zero();
            shearGather<<<blocks(count), threads>>>(particles.p, count, fs.p, sroot.p, x, tangent.p,
                                                    response.p);
            shearScatter<<<blocks(count), threads>>>(particles.p, count, fs.p, response.p, ff.p);
            mix(nf, out, out, ff.p, 1, .5);
        }
        bulkFinish<<<blocks(nf), threads>>>(nf, root, x, out, dt);
    }
    double bulkEquation(int phase, double dt) {
        auto root = phase ? lroot.p : sroot.p;
        auto vel = phase ? lv.p : sv.p;
        auto base = phase ? bulkBaseL.p : bulkBaseS.p;
        auto impulse = phase ? bulkContactL.p : bulkContactS.p;
        auto force = phase ? lf.p : sf.p;
        shearRhs<<<blocks(nf), threads>>>(nf, root, vel, bulkX.p);
        mix(nf, bulkDiff.p, bulkX.p, base, 1, -1);
        bulkMatrix(phase, bulkDiff.p, bulkAction.p, dt, false);
        bulkResidual<<<blocks(nf), threads>>>(nf, root, force, bulkAction.p, impulse, bulkR.p, dt);
        return l2norm(nf, bulkR.p);
    }
    void solveParticleBulk(double dt) {
        shearRhs<<<blocks(nf), threads>>>(nf, sroot.p, sv.p, bulkBaseS.p);
        shearRhs<<<blocks(nf), threads>>>(nf, lroot.p, lv.p, bulkBaseL.p);
        bulkContactS.zero();
        bulkContactL.zero();
        bulkLambda.zero();
        double target =
            std::max(1e-10, 1e-9 * std::hypot(l2norm(nf, bulkBaseS.p), l2norm(nf, bulkBaseL.p)));
        int totalLinear = 0;
        for (int outer = 0; outer < 64; outer++) {
            for (int phase = 0; phase < 2; phase++) {
                for (int it = 0; it < 1; it++) {
                    bulkState(dt);
                    double residual = bulkEquation(phase, dt);
                    if (residual <= .25 * target)
                        break;
                    bulkDelta.zero();
                    auto action = [&](const double *x, double *out) {
                        bulkMatrix(phase, x, out, dt, true);
                    };
                    auto info = krylov.cr(nf, action, bulkR.p, bulkDelta.p,
                                          std::max(1e-12, .05 * target), false);
                    totalLinear += info.iterations;
                    mix(nf, bulkX.p, bulkX.p, bulkDelta.p, 1, 1);
                    shearReturn<<<blocks(nf), threads>>>(nf, phase ? lroot.p : sroot.p, bulkX.p,
                                                         phase ? lv.p : sv.p);
                }
            }
            bulkContactVelocity<<<blocks(nf), threads>>>(nf, sroot.p, bulkContactS.p, sv.p, -1);
            bulkContactVelocity<<<blocks(nf), threads>>>(nf, lroot.p, bulkContactL.p, lv.p, -1);
            shearRhs<<<blocks(nf), threads>>>(nf, sroot.p, sv.p, bulkOldS.p);
            shearRhs<<<blocks(nf), threads>>>(nf, lroot.p, lv.p, bulkOldL.p);
            solveContact(bulkLambda.p);
            copy(nc, bulkLambda.p, solution.p);
            shearRhs<<<blocks(nf), threads>>>(nf, sroot.p, sv.p, bulkContactS.p);
            shearRhs<<<blocks(nf), threads>>>(nf, lroot.p, lv.p, bulkContactL.p);
            mix(nf, bulkContactS.p, bulkContactS.p, bulkOldS.p, 1, -1);
            mix(nf, bulkContactL.p, bulkContactL.p, bulkOldL.p, 1, -1);
            boundary(sv.p, sm.p);
            boundary(lv.p, lm.p);
            bulkState(dt);
            double residual = std::hypot(bulkEquation(0, dt), bulkEquation(1, dt));
            if (residual <= target) {
                bulkOuterMax = std::max(bulkOuterMax, outer + 1);
                bulkResidualMax = std::max(bulkResidualMax, residual);
                bulkRatioMax = std::max(bulkRatioMax, residual / target);
                pressureInfo = {totalLinear, residual, target};
                pressure.zero();
                cj.zero();
                bulkExportPressure<<<blocks(count), threads>>>(count, particles.p, cs.p, bulkPP.p,
                                                               pressure.p, cj.p);
                bulkNormalizePressure<<<blocks(nc), threads>>>(nc, pressure.p, cj.p);
                return;
            }
        }
        std::ostringstream msg;
        msg << "Particle bulk/contact coupled solve failed: "
            << std::hypot(bulkEquation(0, dt), bulkEquation(1, dt)) << " target " << target;
        throw std::runtime_error(msg.str());
    }

    bool boundaryPrepared = false;
    void predictMechanical(double dt, bool solveCoupling = true) {
        // Solid-only free-slip mechanics uses a unilateral material-grid solve.
        // Its background basis may overlap the obstacle: those samples are material
        // velocities, not a fluid domain with prescribed wall flux. Masking them
        // locks the solid to receding walls and suppresses tangential free slip.
        if (!c.materialGridContact && !boundaryPrepared) {
            classifySolidCells<<<blocks(nc), threads>>>(nc, c, solidCells.p);
            classifyBoundaryFaces<<<blocks(nf), threads>>>(nf, c, solidCells.p, boundaryKinds.p,
                                                           wallVelocity.p);
            boundaryPrepared = true;
        }
        prepare<<<blocks(count), threads>>>(particles.p, count, c, fs.p, cs.p, tangent.p, stress.p,
                                            error.p, dt);
        check();
        sm.zero();
        sv.zero();
        sf.zero();
        lm.zero();
        lv.zero();
        lf.zero();
        cm.zero();
        cj.zero();
        cms.zero();
        raster<<<blocks(count), threads>>>(particles.p, count, fs.p, cs.p, c, sm.p, sv.p, lm.p,
                                           lv.p, cm.p, cj.p, cms.p);
        normalize<<<blocks(nf), threads>>>(nf, sm.p, sv.p, so.p, sroot.p, c);
        normalize<<<blocks(nf), threads>>>(nf, lm.p, lv.p, lo.p, lroot.p, c);
        boundary(sv.p, sm.p);
        boundary(lv.p, lm.p);
        if (c.viscosity > 0)
            viscous<<<blocks(count), threads>>>(particles.p, count, fs.p, lv.p, stress.p, c);
        force<<<blocks(count), threads>>>(particles.p, count, fs.p, stress.p, sf.p, lf.p);
        kick<<<blocks(nf), threads>>>(nf, sm.p, sv.p, sf.p, c, dt);
        kick<<<blocks(nf), threads>>>(nf, lm.p, lv.p, lf.p, c, dt);
        boundary(sv.p, sm.p);
        boundary(lv.p, lm.p);
        ff.zero();
        shearGather<<<blocks(count), threads>>>(particles.p, count, fs.p, sroot.p, sv.p, tangent.p,
                                                response.p, true);
        shearScatter<<<blocks(count), threads>>>(particles.p, count, fs.p, response.p, ff.p);
        shearRhs<<<blocks(nf), threads>>>(nf, sroot.p, sv.p, rhs.p, ff.p, dt);
        copy(nf, solution.p, rhs.p);
        auto action = [&](const double *x, double *out) {
            CHECK(cudaMemset(out, 0, nf * sizeof(double)));
            shearGather<<<blocks(count), threads>>>(particles.p, count, fs.p, sroot.p, x, tangent.p,
                                                    response.p);
            shearScatter<<<blocks(count), threads>>>(particles.p, count, fs.p, response.p, out);
            shearFinish<<<blocks(nf), threads>>>(nf, sroot.p, x, out, dt);
        };
        shearInfo = krylov.cr(nf, action, rhs.p, solution.p,
                              std::max(1e-12, 1e-9 * l2norm(nf, rhs.p)), false);
        shearReturn<<<blocks(nf), threads>>>(nf, sroot.p, solution.p, sv.p);
        if (c.phaseDensity) {
            if (solveCoupling)
                solveVariational(dt);
        } else {
            solveContact();
            mixtureVelocity<<<blocks(nf), threads>>>(nf, sm.p, lm.p, sv.p, lv.p, fm.p, fv.p);
            {
                imposeWallFaces<<<blocks(nf), threads>>>(nf, c, fv.p);
                pressureMask<<<blocks(nc), threads>>>(nc, c, fm.p, cm.p, active.p, error.p);
                check();
                pressureControlVolumes<<<blocks(nf), threads>>>(nf, c, active.p, controlVolume.p);
                if (c.bulk > 0 && (solveCoupling || !c.experimentSinglePressure)) {
                    pressureRows<<<blocks(nc), threads>>>(nc, c, dt, fm.p, fv.p, cm.p, cj.p,
                                                          active.p, pr.p);
                    rowRhs<<<blocks(nc), threads>>>(nc, pr.p, rhs.p, false);
                    pressureInfo = krylov.cg(nc, pr.p, rhs.p, pressure.p,
                                             std::max(1e-11, 1e-10 * l2norm(nc, rhs.p)));
                    phasePressureReturn<<<blocks(nf), threads>>>(nf, c, dt, fm.p, sm.p, lm.p,
                                                                 active.p, pressure.p,
                                                                 krylov.pressureLow.p, sv.p, lv.p);
                } else
                    pressure.zero();
            }
            boundary(sv.p, sm.p);
            boundary(lv.p, lm.p);
        }
        if (c.solidWallContact)
            solveSolidWalls(dt);
        mixtureVelocity<<<blocks(nf), threads>>>(nf, sm.p, lm.p, sv.p, lv.p, fm.p, fv.p);
    }
    void finishMechanical(double dt) {
        gather<<<blocks(count), threads>>>(particles.p, count, fs.p, sv.p, so.p, lv.p, lo.p, dt, c,
                                           next.p, error.p, floorTotals.p, objectTotals.p);
        check();
        projectionTotals.zero();
        projectExpandedLiquid<<<blocks(count), threads>>>(next.p, count, projectionTotals.p);
        auto projection = projectionTotals.download();
        std::ofstream projectionLog(diagnosticPrefix + ".projection.jsonl", std::ios::app);
        projectionLog << std::setprecision(17) << "{\"time_s\":" << c.time + dt
                      << ",\"projected_particles\":" << projection[0]
                      << ",\"discarded_volume_m3\":" << projection[1]
                      << ",\"volume_before_m3\":" << projection[2] << "}\n";
    }

    void connectedLiquid(double dt) {
        std::vector<Solver *> workers;
        if (regionCount == 1)
            workers.push_back(this);
        else
            for (auto &w : regionSolvers)
                workers.push_back(w.get());
        int ng = int(workers.size());
        if (ng > 2)
            throw std::runtime_error(
                "Connected-liquid prototype supports at most two initial liquid regions");
        auto state = particles.download();
        int dofs = nf * ng;
        Buffer<double> mass(dofs), base(dofs), x(dofs), res(dofs), delta(dofs), work(dofs),
            unprojected(dofs);
        std::vector<std::unique_ptr<AveragedBulk>> avg;
        for (int k = 0; k < ng; k++) {
            auto &w = *workers[k];
            w.c.time = c.time;
            w.error.zero();
            w.floorTotals.zero();
            w.objectTotals.zero();
            if (ng > 1)
                regionExtract<<<blocks(w.count), threads>>>(w.count, regionMaps[k]->p, particles.p,
                                                            w.particles.p);
            w.predictMechanical(dt, false);
            copy(nf, mass.p + k * nf, w.lm.p);
            shearRhs<<<blocks(nf), threads>>>(nf, w.lroot.p, w.lv.p, base.p + k * nf);
            avg.push_back(std::make_unique<AveragedBulk>(w.count, nc, w.particles.p, w.cs.p));
        }
        std::vector<int> connected(nf), pressureShared(nc);
        int wetPairs = 0;
        double minGap = 1e30;
        if (ng == 2) {
            std::vector<double> radius(count);
            for (int i = 0; i < count; i++)
                radius[i] =
                    cbrt(physicalVolume(state[i])) * (connectionSpheres ? .6203504908994001 : .5);
            auto hm = mass.download();
            auto ka = workers[0]->boundaryKinds.download();
            for (int ia : regionMembership[0])
                for (int ib : regionMembership[1]) {
                    auto &a = state[ia];
                    auto &b = state[ib];
                    double ra = radius[ia], rb = radius[ib], gap = 0, point[3];
                    if (connectionSpheres) {
                        double d = 0;
                        for (int j = 0; j < 3; j++)
                            d += (a.x[j] - b.x[j]) * (a.x[j] - b.x[j]);
                        d = sqrt(d);
                        gap = d - ra - rb;
                        for (int j = 0; j < 3; j++)
                            point[j] = d > 0 ? a.x[j] + (b.x[j] - a.x[j]) * (ra + .5 * gap) / d
                                             : .5 * (a.x[j] + b.x[j]);
                    } else {
                        gap = -1e30;
                        for (int j = 0; j < 3; j++) {
                            gap = std::max(gap, fabs(a.x[j] - b.x[j]) - ra - rb);
                            point[j] = .5 * (std::max(a.x[j] - ra, b.x[j] - rb) +
                                             std::min(a.x[j] + ra, b.x[j] + rb));
                        }
                    }
                    minGap = std::min(minGap, gap);
                    if (gap > 0)
                        continue;
                    wetPairs++;
                    {
                        int lo[3];
                        for (int j = 0; j < 3; j++)
                            lo[j] = int(floor(point[j] * c.n - .5));
                        for (int u = 0; u < 2; u++)
                            for (int v = 0; v < 2; v++)
                                for (int z = 0; z < 2; z++) {
                                    int q[3] = {lo[0] + u, lo[1] + v, lo[2] + z};
                                    if (q[0] >= 0 && q[1] >= 0 && q[2] >= 0 && q[0] < c.n &&
                                        q[1] < c.n && q[2] < c.n)
                                        pressureShared[(q[0] * c.n + q[1]) * c.n + q[2]] = 1;
                                }
                    }

                    // Only the eight MAC samples surrounding an actual local intersection
                    // identify their velocity traces. Remote overlapping basis support stays separate.
                    for (int axis = 0; axis < 3; axis++) {
                        int low[3];
                        for (int j = 0; j < 3; j++)
                            low[j] = int(floor(point[j] * c.n - (j == axis ? 0 : .5)));
                        for (int u = 0; u < 2; u++)
                            for (int v = 0; v < 2; v++)
                                for (int z = 0; z < 2; z++) {
                                    int q[3] = {low[0] + u, low[1] + v, low[2] + z};
                                    if (q[0] < 0 || q[1] < 0 || q[2] < 0 || q[0] > c.n ||
                                        q[1] > c.n || q[2] > c.n)
                                        continue;
                                    int f =
                                        3 * ((q[0] * (c.n + 1) + q[1]) * (c.n + 1) + q[2]) + axis;
                                    if (ka[f] == 0 && hm[f] > 1e-14 && hm[nf + f] > 1e-14)
                                        connected[f] = 1;
                                }
                    }
                }
        }
        Buffer<int> pressureMaskShared(nc);
        pressureMaskShared.upload(pressureShared);
        auto normalizeAverage = [&]() {
            avgNormalize<<<blocks(nc), threads>>>(
                nc, ng == 2 ? pressureMaskShared.p : nullptr, avg[0]->weights.p,
                ng == 2 ? avg[1]->weights.p : nullptr, avg[0]->grid.p,
                ng == 2 ? avg[1]->grid.p : nullptr);
        };
        auto averaging = [&](bool tangent) {
            for (auto &a : avg)
                a->scatter(tangent ? a->temp.p : a->J.p, false);
            normalizeAverage();
            for (auto &a : avg) {
                a->gather(a->bar.p, false);
                avgPressure<<<blocks(a->n), threads>>>(a->n, a->p, a->bar.p, a->value.p,
                                                       a->compressionMask.p, c.bulk, tangent);
                a->scatter(a->value.p, true);
            }
            normalizeAverage();
            for (auto &a : avg)
                a->gather(a->value.p, true);
        };
        Buffer<int> mask(nf);
        mask.upload(connected);
        int shared = 0;
        for (int f : connected)
            shared += f;
        auto project = [&](double *v) {
            if (ng == 2)
                connectProject<<<blocks(nf), threads>>>(nf, mask.p, mass.p, v);
        };
        copy(dofs, x.p, base.p);
        project(x.p);
        double target = std::max(1e-10, 1e-9 * l2norm(dofs, base.p)), residual = 0;
        int iterations = 0;
        Krylov solve(dofs);
        auto evaluate = [&]() {
            for (int k = 0; k < ng; k++) {
                auto &w = *workers[k];
                shearReturn<<<blocks(nf), threads>>>(nf, w.lroot.p, x.p + k * nf, w.lv.p);
                w.boundary(w.lv.p, w.lm.p);
                shearRhs<<<blocks(nf), threads>>>(nf, w.lroot.p, w.lv.p, x.p + k * nf);
                avgKinematics<<<blocks(w.count), threads>>>(w.count, w.particles.p, w.fs.p, w.sv.p,
                                                            w.lv.p, w.c, dt, avg[k]->cof.p,
                                                            avg[k]->J.p, w.error.p);
                w.check();
            }
            averaging(false);
            for (int k = 0; k < ng; k++) {
                auto &w = *workers[k];
                w.sf.zero();
                w.lf.zero();
                avgForce<<<blocks(w.count), threads>>>(w.count, w.particles.p, w.fs.p,
                                                       avg[k]->cof.p, avg[k]->J.p, avg[k]->value.p,
                                                       c, w.sf.p, w.lf.p);
                connectResidual<<<blocks(nf), threads>>>(nf, w.lroot.p, w.lf.p, x.p + k * nf,
                                                         base.p + k * nf, res.p + k * nf, dt);
            }
            copy(dofs, unprojected.p, res.p);
            project(res.p);
            return l2norm(dofs, res.p);
        };
        for (int it = 0; it <= 64; it++) {
            residual = evaluate();
            iterations = it;
            if (residual <= target)
                break;
            if (it == 64)
                throw std::runtime_error(
                    "Connected liquid nonlinear residual failed: " + std::to_string(residual) +
                    " target " + std::to_string(target));
            auto action = [&](const double *in, double *out) {
                copy(dofs, work.p, in);
                project(work.p);
                CHECK(cudaMemset(out, 0, dofs * sizeof(double)));
                for (int k = 0; k < ng; k++) {
                    auto &w = *workers[k];
                    avgDirection<<<blocks(w.count), threads>>>(w.count, w.particles.p, w.fs.p,
                                                               avg[k]->cof.p, w.lroot.p,
                                                               work.p + k * nf, avg[k]->temp.p);
                }
                averaging(true);
                for (int k = 0; k < ng; k++) {
                    auto &w = *workers[k];
                    avgTangentReturn<<<blocks(w.count), threads>>>(w.count, w.particles.p, w.fs.p,
                                                                   avg[k]->cof.p, avg[k]->value.p,
                                                                   out + k * nf);
                    bulkFinish<<<blocks(nf), threads>>>(nf, w.lroot.p, work.p + k * nf,
                                                        out + k * nf, dt);
                }
                project(out);
            };
            delta.zero();
            solve.cr(dofs, action, res.p, delta.p, std::max(1e-12, .05 * target), false);
            mix(dofs, x.p, x.p, delta.p, 1, 1);
            project(x.p);
        }
        double velocityMismatch = 0, net[3]{}, exchange[3]{};
        if (ng == 2) {
            auto xx = x.download(), mm = mass.download(), rr = unprojected.download();
            for (int i = 0; i < nf; i++) {
                if (connected[i])
                    velocityMismatch =
                        std::max(velocityMismatch,
                                 fabs(xx[i] / sqrt(mm[i]) - xx[nf + i] / sqrt(mm[nf + i])));
                for (int k = 0; k < 2; k++) {
                    double impulse = -rr[k * nf + i] * sqrt(mm[k * nf + i]);
                    net[i % 3] += impulse;
                    if (k == 1)
                        exchange[i % 3] += impulse;
                }
            }
        }
        if (velocityMismatch > 1e-8)
            throw std::runtime_error("Local connection velocity constraint failed");
        if (ng > 1) {
            pressure.zero();
            fv.zero();
            fm.zero();
            controlVolume.zero();
        }
        for (int k = 0; k < ng; k++) {
            auto &w = *workers[k];
            w.followupStress(dt, *avg[k]);
            w.finishMechanical(dt);
            w.check();
            if (ng > 1) {
                regionInsert<<<blocks(w.count), threads>>>(w.count, regionMaps[k]->p, w.next.p,
                                                           next.p);
                mix(5, floorTotals.p, floorTotals.p, w.floorTotals.p, 1, 1);
                mix(6, objectTotals.p, objectTotals.p, w.objectTotals.p, 1, 1);
            }
        }
        std::ofstream log(diagnosticPrefix + ".connection.jsonl", std::ios::app);
        log << std::setprecision(17) << "{\"time\":" << c.time
            << ",\"spheres\":" << connectionSpheres << ",\"regions\":" << ng
            << ",\"wet_pairs\":" << wetPairs << ",\"shared_faces\":" << shared
            << ",\"minimum_gap\":" << minGap << ",\"nonlinear_iterations\":" << iterations
            << ",\"residual\":" << residual << ",\"target\":" << target
            << ",\"velocity_mismatch\":" << velocityMismatch << ",\"net_exchange_impulse\":["
            << net[0] << "," << net[1] << "," << net[2] << "],\"region1_exchange_impulse\":["
            << exchange[0] << "," << exchange[1] << "," << exchange[2] << "]}\n";
    }

#include "integrated_mixed.cuh"

    std::unique_ptr<Buffer<int>> sprayHeads, sprayLinks, sprayFlags;
    std::unique_ptr<Buffer<V>> sprayCenters, sprayExtents;
    std::unique_ptr<Buffer<double>> sprayMaximum, sprayAccounting;
    void classifySprayState(double dt) {
        if (!sprayHeads) {
            sprayHeads = std::make_unique<Buffer<int>>(nc);
            sprayLinks = std::make_unique<Buffer<int>>(count);
            sprayFlags = std::make_unique<Buffer<int>>(count);
            sprayCenters = std::make_unique<Buffer<V>>(count);
            sprayExtents = std::make_unique<Buffer<V>>(count);
            sprayMaximum = std::make_unique<Buffer<double>>(4);
            sprayAccounting = std::make_unique<Buffer<double>>(11);
            c.sprayAccounting = sprayAccounting->p;
        }
        CHECK(cudaMemset(sprayHeads->p, 0xff, nc * sizeof(int)));
        sprayMaximum->zero();
        sprayAccounting->zero();
        sprayBins<<<blocks(count), threads>>>(particles.p, count, c, dt, sprayHeads->p,
                                              sprayLinks->p, sprayCenters->p, sprayExtents->p,
                                              sprayMaximum->p);
        classifySpray<<<blocks(count), threads>>>(
            particles.p, count, c, sprayHeads->p, sprayLinks->p, sprayCenters->p, sprayExtents->p,
            sprayMaximum->p, sprayFlags->p, sprayAccounting->p);
    }
    void reportSprayState() {
        auto a = sprayAccounting->download();
        auto flags = sprayFlags->download();
        std::ofstream log(diagnosticPrefix + ".spray.jsonl", std::ios::app);
        log << std::setprecision(17) << "{\"time\":" << c.time << ",\"count\":" << a[0]
            << ",\"entered\":" << a[1] << ",\"exited\":" << a[2]
            << ",\"maximum_particle_momentum_residual\":[" << a[3] << "," << a[4] << "," << a[5]
            << "],\"mass\":" << a[6] << ",\"wall_hits\":" << a[7] << ",\"external_impulse\":["
            << a[8] << "," << a[9] << "," << a[10] << "],\"ids\":[";
        bool comma = false;
        for (int i = 0; i < count; i++)
            if (flags[i]) {
                if (comma)
                    log << ',';
                log << i;
                comma = true;
            }
        log << "]}\n";
    }
    struct BrittleLink {
        int a, b;
        double rest;
        bool broken = false;
    };
    std::vector<BrittleLink> brittleLinks;
    bool brittleInitialized = false;
    void updateBrittleGroups() {
        auto state = particles.download();
        if (!brittleInitialized) {
            for (int i = 0; i < count; i++)
                for (int j = 0; j < i; j++) {
                    double d = 0;
                    for (int k = 0; k < 3; k++)
                        d += pow(state[i].x[k] - state[j].x[k], 2);
                    d = sqrt(d);
                    double spacing = .5 * (cbrt(state[i].volume) + cbrt(state[j].volume));
                    if (d > 1e-12 && d <= 1.01 * spacing)
                        brittleLinks.push_back({i, j, d, false});
                }
            brittleInitialized = true;
        }
        std::vector<int> parent(count);
        for (int i = 0; i < count; i++)
            parent[i] = i;
        auto root = [&](int i) {
            while (parent[i] != i) {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            return i;
        };
        int broken = 0, newBroken = 0;
        for (auto &e : brittleLinks) {
            double d = 0;
            for (int k = 0; k < 3; k++)
                d += pow(state[e.a].x[k] - state[e.b].x[k], 2);
            if (!e.broken && sqrt(d) > e.rest * (1 + c.brittleStretch)) {
                e.broken = true;
                newBroken++;
            }
            if (e.broken)
                broken++;
            else
                parent[root(e.a)] = root(e.b);
        }
        std::map<int, std::vector<int>> groups;
        for (int i = 0; i < count; i++)
            groups[root(i)].push_back(i);
        std::ofstream log(diagnosticPrefix + ".brittle.jsonl", std::ios::app);
        log << std::setprecision(17) << "{\"time\":" << c.time
            << ",\"links\":" << brittleLinks.size() << ",\"broken\":" << broken
            << ",\"new_broken\":" << newBroken << ",\"sizes\":[";
        bool comma = false;
        for (auto &g : groups) {
            if (comma)
                log << ',';
            log << g.second.size();
            comma = true;
        }
        log << "]}\n";
        // Independent fragment fields are already dynamically allocated below.
        // Bound indexing by representable storage, not an arbitrary fragment count.
        if (groups.size() > size_t(std::numeric_limits<int>::max()) / (2 * size_t(nf)))
            throw std::runtime_error("Fragment fields exceed representable grid indexing");
        if (!regionInitialized || int(groups.size()) != regionCount) {
            size_t freeBytes = 0, totalBytes = 0;
            CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
            std::ofstream memory(diagnosticPrefix + ".fragment_memory.jsonl", std::ios::app);
            memory << std::setprecision(17) << "{\"time\":" << c.time
                   << ",\"requested_fields\":" << groups.size()
                   << ",\"free_bytes_before_rebuild\":" << freeBytes
                   << ",\"total_bytes\":" << totalBytes << "}\n";
        }
        if (regionInitialized && int(groups.size()) == regionCount)
            return;
        regionInitialized = true;
        regionMembership.clear();
        regionMaps.clear();
        regionSolvers.clear();
        for (auto &g : groups)
            regionMembership.push_back(std::move(g.second));
        regionCount = int(regionMembership.size());
        maxRegionCount = std::max(maxRegionCount, regionCount);
        if (regionCount > 1)
            splitSteps++;
        if (regionCount > 1)
            for (auto &ids : regionMembership) {
                std::vector<Particle> subset;
                for (int i : ids)
                    subset.push_back(state[i]);
                auto worker = std::make_unique<Solver>(c, subset);
                worker->diagnosticPrefix =
                    diagnosticPrefix + ".fragment-" + std::to_string(ids.front());
                auto map = std::make_unique<Buffer<int>>(ids.size());
                map->upload(ids);
                regionMaps.push_back(std::move(map));
                regionSolvers.push_back(std::move(worker));
            }
    }
    void separatedMechanical(double dt) {
        if (c.brittleFragments)
            updateBrittleGroups();
        classifySprayState(dt);
        if(c.experimentGridOnly){predictMechanical(dt,true);finishMechanical(dt);reportSprayState();return;}
        if (!regionInitialized) {
            regionInitialized = true;
            regionOwner = std::make_unique<Buffer<int>>(64 * nc);
            regionParent = std::make_unique<Buffer<int>>(count);
            regionIds = std::make_unique<Buffer<int>>(count);
            CHECK(cudaMemset(regionOwner->p, 0xff, regionOwner->n * sizeof(int)));
            regionParents<<<blocks(count), threads>>>(count, regionParent->p);
            regionDomains<<<blocks(count), threads>>>(particles.p, count, c, regionOwner->p,
                                                      regionParent->p, false);
            regionDomains<<<blocks(count), threads>>>(particles.p, count, c, regionOwner->p,
                                                      regionParent->p, true);
            regionNeighbors<<<blocks(64 * nc), threads>>>(64 * nc, 4 * c.n, regionOwner->p,
                                                          regionParent->p);
            regionLabels<<<blocks(count), threads>>>(count, regionParent->p, regionIds->p);
            check();
            auto labels = regionIds->download();
            std::map<int, std::vector<int>> groups;
            for (int i = 0; i < count; i++)
                groups[labels[i]].push_back(i);
            for (auto &g : groups)
                regionMembership.push_back(std::move(g.second));
            regionCount = maxRegionCount = int(regionMembership.size());
            std::ofstream log(diagnosticPrefix + ".regions.jsonl", std::ios::app);
            log << "{\"time_s\":" << c.time << ",\"regions\":" << regionCount
                << ",\"persistent_fields\":true}\n";
            if (regionCount > 1) {
                auto state = particles.download();
                for (auto &ids : regionMembership) {
                    std::vector<Particle> subset;
                    for (int i : ids) {
                        subset.push_back(state[i]);
                    }
                    auto worker = std::make_unique<Solver>(c, subset);
                    worker->diagnosticPrefix =
                        diagnosticPrefix + ".region-" + std::to_string(ids.front());
                    auto map = std::make_unique<Buffer<int>>(ids.size());
                    map->upload(ids);
                    regionMaps.push_back(std::move(map));
                    regionSolvers.push_back(std::move(worker));
                }
            }
        }
        // Restored workers are created before the parent's lazy spray buffers.
        // Rebind their accounting pointer after allocation, including on resume.
        for (auto &w : regionSolvers)
            w->c.sprayAccounting = c.sprayAccounting;
        {
            auto st = particles.download();
            if (std::any_of(st.begin(), st.end(), [](const Particle &p) { return p.phase == 0; })) {
                connectedMixed(dt);
                reportSprayState();
                return;
            }
        }
        connectedLiquid(dt);
        reportSprayState();
    }

    // One full time step: preserve state, advance mechanics, optionally solve heat,
    // then commit particle state. Restore particles if an operation throws.
    void step(double dt, bool mechanics = true, bool heat = true) {

        c.time = timeOrigin + completed * dt;
        auto start = std::chrono::steady_clock::now();
        if (!stepBegin) {
            CHECK(cudaEventCreate(&stepBegin));
            CHECK(cudaEventCreate(&stepEnd));
        }
        CHECK(cudaEventRecord(stepBegin));
        CHECK(
            cudaMemcpy(backup.p, particles.p, count * sizeof(Particle), cudaMemcpyDeviceToDevice));
        error.zero();
        try {
            if (mechanics) {
                separatedMechanical(dt);
            } else
                CHECK(cudaMemcpy(next.p, particles.p, count * sizeof(Particle),
                                 cudaMemcpyDeviceToDevice));
            if (heat) {
                tm.zero();
                tt.zero();
                tf.zero();
                thermalRaster<<<blocks(count), threads>>>(particles.p, count, c, tm.p, tt.p, tf.p,
                                                          ts.p, error.p);
                check();
                thermalClassify<<<blocks(nt), threads>>>(nt, c, tm.p, tt.p, tf.p, kind.p);
                thermalRows<<<blocks(nt), threads>>>(nt, c, dt, tm.p, tt.p, tf.p, kind.p, trw.p);
                rowRhs<<<blocks(nt), threads>>>(nt, trw.p, rhs.p, false);
                double trueTarget = std::max(1e-12, 1e-10 * l2norm(nt, rhs.p));
                scaleValues<<<blocks(nt), threads>>>(nt, trw.p, solution.p);
                double minScale = thrust::reduce(
                    thrust::device, thrust::device_pointer_cast(solution.p),
                    thrust::device_pointer_cast(solution.p + nt), 1e300, thrust::minimum<double>());
                if (minScale == 1e300)
                    throw std::runtime_error("No interior thermal cells");
                rowRhs<<<blocks(nt), threads>>>(nt, trw.p, rhs.p, true);
                delta.zero();
                auto action = [&](const double *x, double *out) {
                    rowAction<<<blocks(nt), threads>>>(nt, trw.p, x, out, true);
                };
                heatInfo = krylov.cr(nt, action, rhs.p, delta.p, .5 * trueTarget * minScale, true);
                unscale<<<blocks(nt), threads>>>(nt, trw.p, delta.p);
                rowAction<<<blocks(nt), threads>>>(nt, trw.p, delta.p, solution.p, false);
                rowRhs<<<blocks(nt), threads>>>(nt, trw.p, rhs.p, false);
                mix(nt, solution.p, rhs.p, solution.p, 1, -1);
                heatInfo.residual = l2norm(nt, solution.p);
                heatInfo.target = trueTarget;
                if (heatInfo.residual > trueTarget)
                    throw std::runtime_error("Thermal true residual failed");
                thermalReturn<<<blocks(count), threads>>>(count, particles.p, next.p, c, ts.p,
                                                          delta.p, tt.p, error.p);
                check();
                thermalAccounting<<<blocks(nt), threads>>>(nt, c, dt, tm.p, tt.p, delta.p, tf.p,
                                                           kind.p, heatTotals.p);
                followupHeat(dt);
                particleAccounting<<<blocks(count), threads>>>(count, particles.p, next.p,
                                                               heatTotals.p);
            }
            CHECK(cudaMemcpy(particles.p, next.p, count * sizeof(Particle),
                             cudaMemcpyDeviceToDevice));
            completed++;
        } catch (...) {
            CHECK(cudaMemcpy(particles.p, backup.p, count * sizeof(Particle),
                             cudaMemcpyDeviceToDevice));
            throw;
        }
        CHECK(cudaEventRecord(stepEnd));
        CHECK(cudaEventSynchronize(stepEnd));
        float elapsed;
        CHECK(cudaEventElapsedTime(&elapsed, stepBegin, stepEnd));
        gpuMs += elapsed;
        wallSeconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
};
void snapshot(std::ofstream &out, const std::vector<Particle> &p) {
    for (auto a : p) {
        double row[26];
        int j = 0;
        for (double v : a.x.a)
            row[j++] = v;
        for (double v : a.v.a)
            row[j++] = v;
        for (double v : a.f.a)
            row[j++] = v;
        for (double v : a.fp.a)
            row[j++] = v;
        row[j++] = a.enthalpy;
        row[j++] = a.phase;
        out.write(reinterpret_cast<char *>(row), sizeof(row));
    }
}

