#pragma once
// Pi = W^T diag(1/sum(W V)) W diag(V), with old-step volume weights.
// The transpose, not another forward smoothing pass, distributes energy forces.
__global__ void avgGeometry(int n, const Particle *p, const Stencil *cs, double *volume,
                            double *weights) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    volume[i] = (p[i].phase && !p[i].spray) ? physicalVolume(p[i]) : 0;
    for (int j = 0; j < 64; j++) {
        auto w = cs[i * 64 + j];
        atomicAdd(weights + w.id, w.w * volume[i]);
    }
}
__global__ void avgKinematics(int n, const Particle *p, const Stencil *fs, const double *vs,
                              const double *vl, Params c, double dt, M *cofactor, double *J,
                              int *error) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    if (p[i].spray) {
        J[i] = 1;
        cofactor[i] = M{};
        return;
    }
    M inc = eye();
    auto vel = p[i].phase ? vl : vs;
    for (int a = 0; a < 3; a++)
        for (int j = 0; j < 64; j++) {
            auto w = fs[192 * i + 64 * a + j];
            for (int k = 0; k < 3; k++)
                inc(a, k) += dt * vel[3 * w.id + a] * w.grad[k];
        }
    double d = det(inc);
    J[i] = d * bulkVolumeRatio(p[i], c);
    if (!(d > 1e-6 && J[i] > 1e-6 && isfinite(J[i]))) {
        atomicExch(error, 11);
        return;
    }
    cofactor[i] = J[i] * tr(inverse(inc));
}
__global__ void avgScatter(int n, const Particle *p, const Stencil *cs, const double *volume,
                           const double *value, double *grid, bool transpose) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !p[i].phase || p[i].spray)
        return;
    double v = value[i] * (transpose ? 1 : volume[i]);
    for (int j = 0; j < 64; j++) {
        auto w = cs[64 * i + j];
        atomicAdd(grid + w.id, w.w * v);
    }
}
__global__ void avgNormalize(int n, const int *shared, const double *wa, const double *wb,
                             double *a, double *b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    if (b && shared && shared[i] && wa[i] > 0 && wb[i] > 0) {
        double v = (a[i] + b[i]) / (wa[i] + wb[i]);
        a[i] = b[i] = v;
    } else {
        a[i] = wa[i] > 0 ? a[i] / wa[i] : 0;
        if (b)
            b[i] = wb[i] > 0 ? b[i] / wb[i] : 0;
    }
}
__global__ void avgGather(int n, const Particle *p, const Stencil *cs, const double *volume,
                          const double *grid, double *value, bool transpose) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    double v = 0;
    if (p[i].phase && !p[i].spray) {
        for (int j = 0; j < 64; j++) {
            auto w = cs[64 * i + j];
            v += w.w * grid[w.id];
        }
        if (transpose)
            v *= volume[i];
    }
    value[i] = v;
}
__global__ void avgPressure(int n, const Particle *p, const double *Jbar, double *value,
                            double *compressionMask, double K, bool tangent) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    if (p[i].spray) {
        value[i] = 0;
        compressionMask[i] = 0;
        return;
    }
    if (!tangent)
        compressionMask[i] = Jbar[i] < 1 ? 1 : 0;
    value[i] = p[i].phase ? p[i].volume * K *
                                (tangent ? compressionMask[i] * Jbar[i] : fmax(0., 1 - Jbar[i]))
                          : 0;
}
__global__ void avgForce(int n, const Particle *p, const Stencil *fs, const M *cof, const double *J,
                         const double *value, Params c, double *solid, double *liquid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || p[i].spray)
        return;
    double v = p[i].phase ? value[i] : p[i].volume * bulkModulus(p[i], c) * (1 - J[i]);
    auto out = p[i].phase ? liquid : solid;
    for (int a = 0; a < 3; a++)
        for (int j = 0; j < 64; j++) {
            auto w = fs[192 * i + 64 * a + j];
            double g = 0;
            for (int k = 0; k < 3; k++)
                g += cof[i](a, k) * w.grad[k];
            atomicAdd(out + 3 * w.id + a, v * g);
        }
}
__global__ void avgDirection(int n, const Particle *p, const Stencil *fs, const M *cof,
                             const double *root, const double *x, double *value) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    double v = 0;
    if (p[i].phase && !p[i].spray)
        for (int a = 0; a < 3; a++)
            for (int j = 0; j < 64; j++) {
                auto w = fs[192 * i + 64 * a + j];
                double g = 0;
                for (int k = 0; k < 3; k++)
                    g += cof[i](a, k) * w.grad[k];
                v += g * root[3 * w.id + a] * x[3 * w.id + a];
            }
    value[i] = v;
}
__global__ void avgTangentReturn(int n, const Particle *p, const Stencil *fs, const M *cof,
                                 const double *value, double *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !p[i].phase || p[i].spray)
        return;
    for (int a = 0; a < 3; a++)
        for (int j = 0; j < 64; j++) {
            auto w = fs[192 * i + 64 * a + j];
            double g = 0;
            for (int k = 0; k < 3; k++)
                g += cof[i](a, k) * w.grad[k];
            atomicAdd(out + 3 * w.id + a, value[i] * g);
        }
}
struct AveragedBulk {
    int n, nc;
    Particle *p;
    Stencil *cs;
    Buffer<double> volume, weights, grid, J, bar, value, temp, compressionMask;
    Buffer<M> cof;
    AveragedBulk(int count, int cells, Particle *particles, Stencil *st)
        : n(count), nc(cells), p(particles), cs(st), volume(n), weights(nc), grid(nc), J(n), bar(n),
          value(n), temp(n), compressionMask(n), cof(n) {
        weights.zero();
        avgGeometry<<<blocks(n), threads>>>(n, p, cs, volume.p, weights.p);
    }
    void scatter(const double *in, bool transpose) {
        grid.zero();
        avgScatter<<<blocks(n), threads>>>(n, p, cs, volume.p, in, grid.p, transpose);
    }
    void gather(double *out, bool transpose) {
        avgGather<<<blocks(n), threads>>>(n, p, cs, volume.p, grid.p, out, transpose);
    }
};

// Diagnostic constitutive pressure, not the transpose-distributed force coefficient.
__global__ void avgDiagnosticPressure(int n, const Particle *p, const double *J, const double *bar,
                                      double *out, Params c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = bulkModulus(p[i], c) * (p[i].phase ? fmax(0., 1 - bar[i]) : 1 - J[i]);
}
