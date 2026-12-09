// Experimental common pressure-work operator for separate phase velocities.
// All phase impulses are retained and replaced in coordinate minimization.
__global__ void domainOccupancy(const Particle *p, int count, Params c, int *occupied) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count)
        return;
    const auto a = p[id];
    int n = 4 * c.n;
    M A = a.phase ? cbrt(physicalVolume(a)) * eye() : cbrt(a.volume) * (a.f * a.fp),
      inv = inverse(A);
    double extent[3]{};
    int low[3], high[3];
    for (int j = 0; j < 3; j++) {
        for (int k = 0; k < 3; k++)
            extent[j] += .5 * fabs(A(j, k));
        low[j] = max(0, int(ceil((a.x[j] - extent[j]) * n - .5 - 1e-9)));
        high[j] = min(n - 1, int(floor((a.x[j] + extent[j]) * n - .5 + 1e-9)));
    }
    for (int x = low[0]; x <= high[0]; x++)
        for (int y = low[1]; y <= high[1]; y++)
            for (int z = low[2]; z <= high[2]; z++) {
                V d{{(x + .5) / n - a.x[0], (y + .5) / n - a.x[1], (z + .5) / n - a.x[2]}};
                bool inside = true;
                for (int j = 0; j < 3; j++) {
                    double q = 0;
                    for (int k = 0; k < 3; k++)
                        q += inv(j, k) * d[k];
                    inside &= fabs(q) <= .5 + 1e-10;
                }
                if (inside)
                    atomicExch(occupied + index3(x, y, z, n), 1);
            }
}
__global__ void geometricMask(int size, Params c, const int *occupied, const double *mass,
                              int *active) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= size)
        return;
    int x, y, z;
    coords(id, c.n, x, y, z);
    int hits = 0;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 4; k++)
                hits += occupied[index3(4 * x + i, 4 * y + j, 4 * z + k, 4 * c.n)];
    bool ok = hits > 32 && !c.solidCells[id] && x > 0 && y > 0 && z > 0 && x < c.n - 1 &&
              y < c.n - 1 && z < c.n - 1;
    for (int a = 0; a < 3; a++) {
        int q[3] = {x, y, z}, hi[3] = {x, y, z};
        hi[a]++;
        ok &= mass[index3(q[0], q[1], q[2], c.n + 1) * 3 + a] > 1e-14 &&
              mass[index3(hi[0], hi[1], hi[2], c.n + 1) * 3 + a] > 1e-14;
    }
    active[id] = ok;
}
__global__ void phaseVolumes(const Particle *p, int count, const Stencil *fs, const Stencil *cs,
                             double *solid, double *liquid, double *solidCells, double *totalCells,
                             double *solidJ) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count)
        return;
    auto a = p[id];
    double volume = physicalVolume(a), J = det(a.f);
    for (int s = 0; s < 64; s++) {
        auto cell = cs[id * 64 + s];
        atomicAdd(totalCells + cell.id, cell.w * volume);
        if (!a.phase) {
            atomicAdd(solidCells + cell.id, cell.w * volume);
            atomicAdd(solidJ + cell.id, cell.w * volume * J);
        }
        for (int axis = 0; axis < 3; axis++) {
            auto st = fs[id * 192 + axis * 64 + s];
            atomicAdd((a.phase ? liquid : solid) + 3 * st.id + axis, st.w * volume);
        }
    }
}
GPU void phaseFractions(int k, const double *solid, const double *liquid, double &a, double &b) {
    double total = solid[k] + liquid[k];
    a = total > 0 ? solid[k] / total : 0;
    b = total > 0 ? liquid[k] / total : 0;
}
__global__ void variationalRows(int size, Params c, double dt, const double *ms, const double *ml,
                                const double *vs, const double *vl, const double *solid,
                                const double *liquid, const double *sc, const double *tc,
                                const double *sj, const double *cm, const double *cj,
                                const int *active, const double *accumulated, Row *rows) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= size)
        return;
    Row r{};
    r.active = active[id];
    r.diag = 1;
    for (int k = 0; k < 6; k++)
        r.col[k] = -1;
    if (r.active) {
        double J = c.incompressibleWater ? (sc[id] > 0 ? sj[id] / sc[id] : 1) : cj[id] / cm[id];
        double fraction = c.incompressibleWater ? (tc[id] > 0 ? sc[id] / tc[id] : 0) : 1;
        double compliance = c.bulk > 0 ? fraction / (c.bulk * J * dt) : 0;
        r.diag = compliance;
        r.b = compliance * (c.bulk * (1 - J) - accumulated[id]);
        int q[3];
        coords(id, c.n, q[0], q[1], q[2]);
        for (int axis = 0; axis < 3; axis++)
            for (int side = 0; side < 2; side++) {
                int face[3] = {q[0], q[1], q[2]}, other[3] = {q[0], q[1], q[2]};
                face[axis] += side;
                other[axis] += side ? 1 : -1;
                int f = index3(face[0], face[1], face[2], c.n + 1), k = 3 * f + axis;
                double a, b;
                phaseFractions(k, solid, liquid, a, b);
                r.b += (side ? -1 : 1) * c.n * (a * vs[k] + b * vl[k]);
                if (!freeFace(f, axis, c, true))
                    continue;
                double mobility = (ms[k] > 0 ? a * a / ms[k] : 0) + (ml[k] > 0 ? b * b / ml[k] : 0),
                       coefficient = dt * mobility / c.n;
                r.diag += coefficient;
                int neighbor = index3(other[0], other[1], other[2], c.n), slot = 2 * axis + side;
                if (active[neighbor]) {
                    r.col[slot] = neighbor;
                    r.off[slot] = -coefficient;
                }
            }
        if (!(r.diag > 0)) {
            r.active = 0;
            r.diag = 1;
            r.b = 0;
        }
    }
    rows[id] = r;
}
__global__ void variationalReturn(int size, Params c, double dt, const double *ms, const double *ml,
                                  const double *solid, const double *liquid, const int *active,
                                  const double *pressure, const double *low, double *vs,
                                  double *vl) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= size || !freeFace(k / 3, k % 3, c, true))
        return;
    int q[3];
    coords(k / 3, c.n + 1, q[0], q[1], q[2]);
    int a = k % 3, left[3] = {q[0], q[1], q[2]};
    left[a]--;
    int l = index3(left[0], left[1], left[2], c.n), r = index3(q[0], q[1], q[2], c.n);
    double dp = pressureDifference(active[r] ? pressure[r] : 0, active[r] ? low[r] : 0,
                                   active[l] ? pressure[l] : 0, active[l] ? low[l] : 0);
    double sf, lf;
    phaseFractions(k, solid, liquid, sf, lf);
    double impulse = -dt * dp / (double(c.n) * c.n);
    if (ms[k] > 0)
        vs[k] += sf * impulse / ms[k];
    if (ml[k] > 0)
        vl[k] += lf * impulse / ml[k];
}
__global__ void accumulatePressure(int size, double *total, const double *increment,
                                   const double *low) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size)
        total[i] += increment[i] + low[i];
}
