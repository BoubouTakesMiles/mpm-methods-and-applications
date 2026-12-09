#pragma once
// Derivative of det((I+dt grad(v)) F). Same stencils as particle gather.
__global__ void particleBulkState(int count, const Particle *p, const Stencil *fs, const double *vs,
                                  const double *vl, Params c, double dt, M *cof,
                                  double *particlePressure, double *forceS, double *forceL,
                                  int *error) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count)
        return;
    auto a = p[id];
    const double *v = a.phase ? vl : vs;
    M inc = eye();
    for (int ax = 0; ax < 3; ax++)
        for (int s = 0; s < 64; s++) {
            auto w = fs[id * 192 + ax * 64 + s];
            for (int j = 0; j < 3; j++)
                inc(ax, j) += dt * v[3 * w.id + ax] * w.grad[j];
        }
    double d = det(inc), J = d * bulkVolumeRatio(a, c);
    if (!(d > 1e-6 && J > 1e-6 && isfinite(J))) {
        atomicExch(error, 11);
        return;
    }
    M C = J * tr(inverse(inc));
    cof[id] = C;
    double pressure = bulkModulus(a, c) * (1 - J);
    particlePressure[id] = pressure;
    double *force = a.phase ? forceL : forceS;
    for (int ax = 0; ax < 3; ax++)
        for (int s = 0; s < 64; s++) {
            auto w = fs[id * 192 + ax * 64 + s];
            double b = 0;
            for (int j = 0; j < 3; j++)
                b += C(ax, j) * w.grad[j];
            atomicAdd(force + 3 * w.id + ax, a.volume * pressure * b);
        }
}
__global__ void particleBulkTangent(int count, const Particle *p, const Stencil *fs, const M *cof,
                                    const double *root, const double *x, double *out, Params c,
                                    int phase) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count || p[id].phase != phase)
        return;
    M C = cof[id];
    double dilation = 0;
    for (int ax = 0; ax < 3; ax++)
        for (int s = 0; s < 64; s++) {
            auto w = fs[id * 192 + ax * 64 + s];
            double b = 0;
            for (int j = 0; j < 3; j++)
                b += C(ax, j) * w.grad[j];
            int k = 3 * w.id + ax;
            dilation += b * root[k] * x[k];
        }
    double factor = bulkModulus(p[id], c) * p[id].volume * dilation;
    for (int ax = 0; ax < 3; ax++)
        for (int s = 0; s < 64; s++) {
            auto w = fs[id * 192 + ax * 64 + s];
            double b = 0;
            for (int j = 0; j < 3; j++)
                b += C(ax, j) * w.grad[j];
            atomicAdd(out + 3 * w.id + ax, factor * b);
        }
}
__global__ void bulkFinish(int n, const double *root, const double *x, double *out, double dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = x[i] + dt * dt * root[i] * out[i];
}
__global__ void bulkResidual(int n, const double *root, const double *force, const double *action,
                             const double *contact, double *out, double dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = root[i] > 0 ? dt * root[i] * force[i] + contact[i] - action[i] : 0;
}
__global__ void bulkContactVelocity(int n, const double *root, const double *contact, double *v,
                                    double direction) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        v[i] += direction * root[i] * contact[i];
}
__global__ void bulkExportPressure(int count, const Particle *p, const Stencil *cs,
                                   const double *pp, double *sum, double *weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    for (int s = 0; s < 64; s++) {
        auto w = cs[64 * i + s];
        atomicAdd(sum + w.id, w.w * p[i].volume * pp[i]);
        atomicAdd(weight + w.id, w.w * p[i].volume);
    }
}
__global__ void bulkNormalizePressure(int n, double *p, const double *w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        p[i] = w[i] > 0 ? p[i] / w[i] : 0;
}
