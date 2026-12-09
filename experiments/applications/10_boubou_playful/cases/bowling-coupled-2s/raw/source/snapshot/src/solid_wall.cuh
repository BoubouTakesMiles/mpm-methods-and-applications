#pragma once
// Frictionless unilateral solid contact in the grid mass metric.
// B samples the SAME cubic MAC velocity used by gather for advection and F.
// min 1/2 dv^T M dv subject to B(v+dv) >= wall endpoint speed.
// Its dual has lambda>=0, A=B M^-1 B^T, b=target-Bv, dv=M^-1 B^T lambda.
// There is no attractive impulse and no tangential friction coefficient.
struct SolidWallRow {
    int particle = -1, object = -1;
    objects::Vec normal;
    double b = 0, bound = 0, diag = 0, target = 0;
};
__global__ void solidWallRows(int size, int surfaces, const Particle *particles, const Stencil *fs,
                              Params c, double dt, const double *velocity, SolidWallRow *rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size)
        return;
    SolidWallRow row;
    int p = i / surfaces, o = i % surfaces - (c.floor >= 0 ? 1 : 0);
    objects::Object floor;
    floor.normal[1] = 1;
    floor.center[1] = c.floor;
    const auto &object = o < 0 ? floor : sceneObjects[o];
    const auto &a = particles[p];
    objects::Vec x{{a.x[0], a.x[1], a.x[2]}};
    auto d = objects::distance(object, x, c.time + dt);
    double radius = footprintRadius(a, c), gap = d.value - radius;
    // Include an entire basis-support band, not only currently impacting samples.
    if (gap > 2. / c.n) {
        rows[i] = row;
        return;
    }
    row.particle = p;
    row.object = o;
    row.normal = d.normal;
    row.b = row.target = -gap / dt;
    for (int axis = 0; axis < 3; axis++)
        for (int s = 0; s < 64; s++) {
            auto st = fs[p * 192 + axis * 64 + s];
            row.b -= d.normal[axis] * st.w * velocity[3 * st.id + axis];
        }
    rows[i] = row;
}
struct SolidWallActive {
    const SolidWallRow *rows;
    HD bool operator()(int i) const {
        return rows[i].particle >= 0;
    }
};
__global__ void solidWallScatter(int count, const int *ids, const SolidWallRow *rows,
                                 const Stencil *fs, const double *lambda, double *impulse,
                                 bool absolute = false) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= count)
        return;
    int i = ids[slot];
    auto row = rows[i];
    for (int axis = 0; axis < 3; axis++)
        for (int s = 0; s < 64; s++) {
            auto st = fs[row.particle * 192 + axis * 64 + s];
            double b = row.normal[axis] * st.w;
            atomicAdd(impulse + 3 * st.id + axis, absolute ? fabs(b) : b * lambda[slot]);
        }
}
__global__ void solidWallBounds(int count, const int *ids, SolidWallRow *rows, const Stencil *fs,
                                const double *mass, const double *absoluteSum) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= count)
        return;
    auto &row = rows[ids[slot]];
    double bound = 0;
    for (int axis = 0; axis < 3; axis++)
        for (int s = 0; s < 64; s++) {
            auto st = fs[row.particle * 192 + axis * 64 + s];
            int k = 3 * st.id + axis;
            if (mass[k] > 0) {
                double b = row.normal[axis] * st.w;
                bound += fabs(b) * absoluteSum[k] / mass[k];
                row.diag += b * b / mass[k];
            }
        }
    row.bound = bound;
}
__global__ void solidWallAction(int count, const int *ids, const SolidWallRow *rows,
                                const Stencil *fs, const double *mass, const double *impulse,
                                double *result) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= count)
        return;
    auto row = rows[ids[slot]];
    double ax = 0;
    for (int axis = 0; axis < 3; axis++)
        for (int s = 0; s < 64; s++) {
            auto st = fs[row.particle * 192 + axis * 64 + s];
            int k = 3 * st.id + axis;
            if (mass[k] > 0)
                ax += row.normal[axis] * st.w * impulse[k] / mass[k];
        }
    result[slot] = ax;
}
__global__ void solidWallChoose(int count, const int *ids, const SolidWallRow *rows, double *lambda,
                                const double *ax, int *free) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    auto row = rows[ids[i]];
    free[i] = lambda[i] + (row.b - ax[i]) / row.diag > 0;
    if (!free[i])
        lambda[i] = 0;
}
__global__ void solidWallResidual(int count, const int *ids, const SolidWallRow *rows,
                                  const int *free, const double *ax, double *r, double *z,
                                  double *p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    auto row = rows[ids[i]];
    r[i] = free[i] ? row.b - ax[i] : 0;
    z[i] = r[i] / row.diag;
    p[i] = z[i];
}
__global__ void solidWallCGUpdate(int count, const int *ids, const SolidWallRow *rows,
                                  const int *free, double *lambda, double *r, double *z,
                                  const double *p, const double *ap, double alpha) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    if (free[i]) {
        lambda[i] += alpha * p[i];
        r[i] -= alpha * ap[i];
    }
    z[i] = r[i] / rows[ids[i]].diag;
}
__global__ void solidWallDirection(int count, const double *z, double *p, double beta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        p[i] = z[i] + beta * p[i];
}

__global__ void solidWallStepLength(int count, const double *base, const double *trial,
                                    double *length) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        length[i] = trial[i] < 0 ? base[i] / (base[i] - trial[i]) : 1.;
}
__global__ void solidWallFeasibleStep(int count, const double *base, double *trial, int *free,
                                      double alpha) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    double step = trial[i] < 0 ? base[i] / (base[i] - trial[i]) : 2.;
    trial[i] = fmax(0., base[i] + alpha * (trial[i] - base[i]));
    if (step <= alpha + 1e-14) {
        trial[i] = 0;
        free[i] = 0;
    }
}
__global__ void solidWallIterate(int count, const int *ids, const SolidWallRow *rows,
                                 const Stencil *fs, const double *mass, const double *impulse,
                                 const double *extrapolated, double *next, double *residual,
                                 bool check) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= count)
        return;
    auto row = rows[ids[slot]];
    double ax = 0;
    for (int axis = 0; axis < 3; axis++)
        for (int s = 0; s < 64; s++) {
            auto st = fs[row.particle * 192 + axis * 64 + s];
            int k = 3 * st.id + axis;
            if (mass[k] > 0)
                ax += row.normal[axis] * st.w * impulse[k] / mass[k];
        }
    double g = row.b - ax;
    if (check) {
        residual[slot] = extrapolated[slot] > 0 ? fabs(g) : fmax(0., g);
        return;
    }
    next[slot] = row.bound > 0 ? fmax(0., extrapolated[slot] + g / row.bound) : 0.;
}
__global__ void solidWallExtrapolate(int count, const double *next, double *old,
                                     double *extrapolated, double beta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        extrapolated[i] = next[i] + beta * (next[i] - old[i]);
        old[i] = next[i];
    }
}
__global__ void solidWallApply(int size, const double *mass, const double *impulse,
                               double *velocity) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size && mass[i] > 0)
        velocity[i] += impulse[i] / mass[i];
}
// Report grid contact impulse, not just the roundoff guard in particle contact.
__global__ void solidWallAccounting(int count, const int *ids, const SolidWallRow *rows,
                                    const double *lambda, const double *ax, double *floorTotals,
                                    double *objectTotals) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= count || lambda[slot] <= 0)
        return;
    auto row = rows[ids[slot]];
    double *totals = row.object < 0 ? floorTotals : objectTotals;
    for (int a = 0; a < 3; a++)
        atomicAdd(totals + a, lambda[slot] * row.normal[a]);
    atomicAdd(totals + 4, 1.);
    double change = lambda[slot] * (row.target - row.b + .5 * ax[slot]);
    atomicAdd(totals + 3, -change);
}
__global__ void solidWallWarmStart(int count, const int *ids, const double *history, double *lambda,
                                   double *extrapolated) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        lambda[i] = extrapolated[i] = history[ids[i]];
}
__global__ void solidWallSave(int count, const int *ids, const double *lambda, double *history) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        history[ids[i]] = lambda[i];
}
