#include "contact_precise.cuh"
// Frictionless two-field contact on MAC cell-centre normal constraints.
// B maps phase-relative face velocities to cell-normal closing velocity.
// The projected solve uses A = B M^-1 B^T; scattering uses the same B^T.
// Equal/opposite impulses preserve mixture face momentum and tangential slip.
__global__ void phaseNormals(int size, Params c, const double *total, const double *solid,
                             V *normal) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= size)
        return;
    V v;
    int q[3];
    coords(id, c.n, q[0], q[1], q[2]);
    if (total[id] > 1e-14 && solid[id] > 1e-14 && total[id] - solid[id] > 1e-14) {
        for (int a = 0; a < 3; a++) {
            int lo[3] = {q[0], q[1], q[2]}, hi[3] = {q[0], q[1], q[2]};
            lo[a]--;
            hi[a]++;
            if (lo[a] < 0 || hi[a] >= c.n)
                continue;
            int l = index3(lo[0], lo[1], lo[2], c.n), h = index3(hi[0], hi[1], hi[2], c.n);
            double fraction = solid[id] / total[id];
            double left = total[l] > 1e-14 ? solid[l] / total[l] : fraction,
                   right = total[h] > 1e-14 ? solid[h] / total[h] : fraction;
            v[a] = left - right;
        }
        double mag = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (mag > 1e-10)
            for (int a = 0; a < 3; a++)
                v[a] /= mag;
        else
            v = V{};
    }
    normal[id] = v;
}
__global__ void contactRows(int size, Params c, const V *normal, const double *ms, const double *ml,
                            const double *vs, const double *vl, Row *rows) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= size)
        return;
    Row r{};
    r.diag = 0;
    for (int k = 0; k < 6; k++)
        r.col[k] = -1;
    int q[3];
    coords(id, c.n, q[0], q[1], q[2]);
    for (int a = 0; a < 3; a++)
        for (int side = 0; side < 2; side++) {
            int f[3] = {q[0], q[1], q[2]}, o[3] = {q[0], q[1], q[2]};
            f[a] += side;
            o[a] += side ? 1 : -1;
            int fi = index3(f[0], f[1], f[2], c.n + 1), k = 3 * fi + a;
            if (ms[k] <= 1e-14 || ml[k] <= 1e-14 || !freeFace(fi, a, c, false))
                continue;
            double b = .5 * normal[id][a], inv = 1 / ms[k] + 1 / ml[k];
            r.diag += b * b * inv;
            r.b += b * (vs[k] - vl[k]);
            if (o[a] >= 0 && o[a] < c.n) {
                int j = index3(o[0], o[1], o[2], c.n);
                r.col[2 * a + side] = j;
                r.off[2 * a + side] = b * .5 * normal[j][a] * inv;
            }
        }
    r.active = r.diag > 0;
    if (!r.active) {
        r.diag = 1;
        r.b = 0;
    }
    rows[id] = r;
}

struct ActiveContactRow {
    const Row *rows;
    HD bool operator()(int i) const {
        return rows[i].active != 0;
    }
};
struct ContactDot {
    const int *ids;
    const double *a;
    const double *b;
    HD double operator()(int slot) const {
        int i = ids[slot];
        return a[i] * b[i];
    }
};
__global__ void contactChooseFree(int n, const int *ids, const Row *rows, const double *x,
                                  int *flags) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n)
        return;
    int i = ids[slot];
    auto r = rows[i];
    double g = r.b - r.diag * x[i];
    for (int k = 0; k < 6; k++)
        if (r.col[k] >= 0)
            g -= r.off[k] * x[r.col[k]];
    flags[i] = x[i] + g / r.diag > 0;
}
__global__ void contactRestrict(int n, const int *ids, const int *flags, double *x) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < n) {
        int i = ids[slot];
        if (!flags[i])
            x[i] = 0;
    }
}
__global__ void contactLinearResidual(int n, const int *ids, const Row *rows, const int *flags,
                                      const double *x, double *residual, double *errors) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n)
        return;
    int i = ids[slot];
    auto row = rows[i];
    double r = row.b - row.diag * x[i];
    for (int k = 0; k < 6; k++)
        if (row.col[k] >= 0)
            r -= row.off[k] * x[row.col[k]];
    residual[i] = flags[i] ? r : 0;
    errors[slot] = flags[i] ? fabs(r) : 0;
}
__global__ void contactCGDirection(int n, const int *ids, const Row *rows, const double *r,
                                   double *z, double *p, double beta) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < n) {
        int i = ids[slot];
        z[i] = r[i] / rows[i].diag;
        p[i] = z[i] + beta * p[i];
    }
}
__global__ void contactCGAction(int n, const int *ids, const Row *rows, const int *flags,
                                const double *p, double *ap) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n)
        return;
    int i = ids[slot];
    auto r = rows[i];
    double v = r.diag * p[i];
    for (int k = 0; k < 6; k++)
        if (r.col[k] >= 0)
            v += r.off[k] * p[r.col[k]];
    ap[i] = flags[i] ? v : 0;
}
__global__ void contactCGUpdate(int n, const int *ids, double *x, double *r, const double *p,
                                const double *ap, double alpha) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < n) {
        int i = ids[slot];
        x[i] += alpha * p[i];
        r[i] -= alpha * ap[i];
    }
}
__global__ void contactCGPrecondition(int n, const int *ids, const Row *rows, const double *r,
                                      double *z) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < n) {
        int i = ids[slot];
        z[i] = r[i] / rows[i].diag;
    }
}
__global__ void contactKKT(int n, const int *ids, const Row *rows, const double *x,
                           double *errors) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n)
        return;
    int i = ids[slot];
    auto r = rows[i];
    double gap = contactGapPrecise(r, i, x);
    errors[slot] = fmax(fmax(0., -x[i] * r.diag), x[i] > 0 ? fabs(gap) : fmax(0., gap));
}
__global__ void contactJacobiActive(int n, const int *ids, const Row *rows, const double *x,
                                    double *next) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n)
        return;
    int i = ids[slot];
    auto r = rows[i];
    double ax = r.diag * x[i];
    for (int j = 0; j < 6; j++)
        if (r.col[j] >= 0)
            ax += r.off[j] * x[r.col[j]];
    next[i] = fmax(0., x[i] + .5 * (r.b - ax) / r.diag);
}
__global__ void contactResidualActive(int n, const int *ids, const Row *rows, const double *x,
                                      double *out) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n)
        return;
    int i = ids[slot];
    auto r = rows[i];
    double gap = contactGapPrecise(r, i, x);
    out[slot] = x[i] > 0 ? fabs(gap) : fmax(0., gap);
}
__global__ void contactExtrapolateActive(int n, const int *ids, const double *candidate,
                                         double *old, double *extrapolated, double beta) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n)
        return;
    int i = ids[slot];
    extrapolated[i] = (1 + beta) * candidate[i] - beta * old[i];
    old[i] = candidate[i];
}
__global__ void contactReturn(int size, Params c, const V *normals, const double *lambda,
                              const double *ms, const double *ml, double *vs, double *vl) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= size || ms[k] <= 1e-14 || ml[k] <= 1e-14 || !freeFace(k / 3, k % 3, c, false))
        return;
    int q[3];
    coords(k / 3, c.n + 1, q[0], q[1], q[2]);
    int a = k % 3;
    double impulse = 0;
    for (int side = 0; side < 2; side++) {
        int cell[3] = {q[0], q[1], q[2]};
        cell[a] -= side;
        if (cell[0] < 0 || cell[1] < 0 || cell[2] < 0 || cell[0] >= c.n || cell[1] >= c.n ||
            cell[2] >= c.n)
            continue;
        int j = index3(cell[0], cell[1], cell[2], c.n);
        impulse += .5 * normals[j][a] * lambda[j];
    }
    vs[k] -= impulse / ms[k];
    vl[k] += impulse / ml[k];
}
__global__ void mixtureVelocity(int size, const double *ms, const double *ml, const double *vs,
                                const double *vl, double *mass, double *vel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        mass[i] = ms[i] + ml[i];
        vel[i] = mass[i] > 0 ? (ms[i] * vs[i] + ml[i] * vl[i]) / mass[i] : 0.;
    }
}
__global__ void phasePressureReturn(int size, Params c, double dt, const double *total,
                                    const double *ms, const double *ml, const int *active,
                                    const double *pressure, const double *pressureLow, double *vs,
                                    double *vl) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size || total[i] <= 0 || !freeFace(i / 3, i % 3, c, true))
        return;
    int q[3];
    coords(i / 3, c.n + 1, q[0], q[1], q[2]);
    int a = i % 3, l[3] = {q[0], q[1], q[2]};
    l[a]--;
    int li = index3(l[0], l[1], l[2], c.n), ri = index3(q[0], q[1], q[2], c.n);
    double dp = pressureDifference(active[ri] ? pressure[ri] : 0, active[ri] ? pressureLow[ri] : 0,
                                   active[li] ? pressure[li] : 0, active[li] ? pressureLow[li] : 0);
    double volume = c.faceVolume ? c.faceVolume[i] : 1. / (double(c.n) * c.n * c.n),
           dv = -dt * c.n * volume * dp / total[i];
    // Same acceleration preserves phase-relative normal velocity and gives
    // exactly the existing pressure correction to the mass-weighted mixture.
    if (ms[i] > 0)
        vs[i] += dv;
    if (ml[i] > 0)
        vl[i] += dv;
}
