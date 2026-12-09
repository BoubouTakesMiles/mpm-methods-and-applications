#pragma once
__global__ void integratedMaskNormals(int n, V *normal, const int *mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !mask[i])
        normal[i] = V{};
}
__global__ void integratedContactCheck(int n, const int *ids, const Row *rows, const double *lambda,
                                       double *out) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n)
        return;
    int i = ids[s];
    auto r = rows[i];
    out[s] = fmax(fmax(0., -lambda[i] * r.diag), lambda[i] > 0 ? fabs(r.b) : fmax(0., r.b));
}
// SAT intersection of the existing volume-preserving particle domains.
// Liquid domains are axis-aligned cubes; solids use their deformed boxes.
bool integratedIntersect(const Particle &a, const Particle &b, double point[3]) {
    auto shape = [](const Particle &p) {
        return p.phase ? cbrt(physicalVolume(p)) * eye() : cbrt(p.volume) * (p.f * p.fp);
    };
    M A = shape(a), B = shape(b);
    V edges[6], delta;
    for (int j = 0; j < 3; j++) {
        delta[j] = b.x[j] - a.x[j];
        for (int k = 0; k < 3; k++) {
            edges[j][k] = A(k, j);
            edges[3 + j][k] = B(k, j);
        }
    }
    auto cross = [](V x, V y) {
        return V{{x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]}};
    };
    auto separated = [&](V axis) {
        double d = 0, rr = 0, norm = 0;
        for (int k = 0; k < 3; k++) {
            d += axis[k] * delta[k];
            norm += axis[k] * axis[k];
        }
        if (norm < 1e-40)
            return false;
        for (auto e : edges) {
            double v = 0;
            for (int k = 0; k < 3; k++)
                v += axis[k] * e[k];
            rr += .5 * fabs(v);
        }
        return fabs(d) > rr + 1e-12 * sqrt(norm);
    };
    for (int k = 0; k < 3; k++) {
        if (separated(cross(edges[(k + 1) % 3], edges[(k + 2) % 3])))
            return false;
        if (separated(cross(edges[3 + (k + 1) % 3], edges[3 + (k + 2) % 3])))
            return false;
    }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            if (separated(cross(edges[i], edges[3 + j])))
                return false;
    for (int k = 0; k < 3; k++) {
        double ra = 0, rb = 0;
        for (int j = 0; j < 3; j++) {
            ra += .5 * fabs(A(k, j));
            rb += .5 * fabs(B(k, j));
        }
        point[k] = .5 * (std::max(a.x[k] - ra, b.x[k] - rb) + std::min(a.x[k] + ra, b.x[k] + rb));
    }
    return true;
}
