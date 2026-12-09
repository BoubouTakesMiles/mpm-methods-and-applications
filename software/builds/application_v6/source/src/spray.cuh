#pragma once
// Geometrically isolated, fully liquid samples are ballistic spray. Swept AABB
// separation is conservative for the existing cube/deformed-box domains.
// A half-spacing liquid-liquid guard avoids classifying dense sampling gaps
// as air. Ice contact has only a roundoff guard: empty ice gaps must not couple.
__global__ void sprayBins(Particle *p, int count, Params c, double dt, int *heads, int *links,
                          V *centers, V *extents, double *maximum) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count)
        return;
    auto a = p[id];
    M shape = a.phase ? cbrt(physicalVolume(a)) * eye() : cbrt(a.volume) * (a.f * a.fp);
    V center, extent;
    for (int j = 0; j < 3; j++) {
        double shift = dt * (a.v[j] + dt * c.gravity[j]);
        center[j] = a.x[j] + .5 * shift;
        extent[j] = .5 * fabs(shift);
        for (int k = 0; k < 3; k++)
            extent[j] += .5 * fabs(shape(j, k));
        atomicMax(reinterpret_cast<unsigned long long *>(maximum + j),
                  __double_as_longlong(extent[j]));
    }
    atomicMax(reinterpret_cast<unsigned long long *>(maximum + 3),
              __double_as_longlong(cbrt(a.volume)));
    centers[id] = center;
    extents[id] = extent;
    int q[3];
    for (int j = 0; j < 3; j++)
        q[j] = max(0, min(c.n - 1, int(floor(center[j] * c.n))));
    int cell = index3(q[0], q[1], q[2], c.n);
    links[id] = atomicExch(heads + cell, id);
}
__global__ void classifySpray(Particle *p, int count, Params c, const int *heads, const int *links,
                              const V *centers, const V *extents, const double *maximum, int *flags,
                              double *accounting) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count)
        return;
    auto a = p[id];
    bool isolated = a.phase && a.enthalpy >= c.latent;
    double spacing = cbrt(a.volume);
    V mid = centers[id], extent = extents[id];
    if (isolated) {
        int lo[3], hi[3];
        for (int j = 0; j < 3; j++) {
            double reach = extent[j] + maximum[j] + .25 * (spacing + maximum[3]);
            lo[j] = max(0, min(c.n - 1, int(floor((mid[j] - reach) * c.n))));
            hi[j] = max(0, min(c.n - 1, int(floor((mid[j] + reach) * c.n))));
        }
        for (int x = lo[0]; x <= hi[0] && isolated; x++)
            for (int y = lo[1]; y <= hi[1] && isolated; y++)
                for (int z = lo[2]; z <= hi[2] && isolated; z++) {
                    for (int other = heads[index3(x, y, z, c.n)]; other >= 0; other = links[other])
                        if (other != id) {
                            double squared = 0;
                            for (int j = 0; j < 3; j++) {
                                double gap = fmax(0., fabs(mid[j] - centers[other][j]) - extent[j] -
                                                          extents[other][j]);
                                squared += gap * gap;
                            }
                            double margin =
                                p[other].phase ? .25 * (spacing + cbrt(p[other].volume)) : 1e-12;
                            if (squared <= margin * margin) {
                                isolated = false;
                                break;
                            }
                        }
                }
    }
    flags[id] = isolated;
    p[id].spray = isolated;
    if (isolated) {
        atomicAdd(accounting, 1.);
        atomicAdd(accounting + 6, a.mass);
    }
    if (isolated && !a.spray)
        atomicAdd(accounting + 1, 1.);
    if (!isolated && a.spray)
        atomicAdd(accounting + 2, 1.);
}
GPU Particle advanceSpray(Particle a, Params c, double dt, int *error, double *floorTotals,
                          double *objectTotals) {
    V before = a.v;
    for (int j = 0; j < 3; j++)
        a.v[j] += dt * c.gravity[j];
    objects::Vec x{{a.x[0], a.x[1], a.x[2]}}, v{{a.v[0], a.v[1], a.v[2]}};
    objects::Stats fs{}, os{};
    if (!objects::advance(x, v, a.mass, footprintRadius(a, c), dt, c.time, sceneObjects,
                          c.objectCount, c.floor, c.stickyFloor, fs, os))
        atomicExch(error, 9);
    for (int j = 0; j < 3; j++) {
        a.x[j] = x[j];
        a.v[j] = v[j];
        atomicAdd(floorTotals + j, fs.impulse[j]);
        atomicAdd(objectTotals + j, os.impulse[j]);
        if (c.sprayAccounting) {
            double residual = fabs(a.mass * (a.v[j] - before[j]) - a.mass * dt * c.gravity[j] -
                                   fs.impulse[j] - os.impulse[j]);
            atomicMax(reinterpret_cast<unsigned long long *>(c.sprayAccounting + 3 + j),
                      __double_as_longlong(residual));
            atomicAdd(c.sprayAccounting + 8 + j, fs.impulse[j] + os.impulse[j]);
        }
    }
    atomicAdd(floorTotals + 3, fs.loss);
    atomicAdd(floorTotals + 4, fs.hits);
    atomicAdd(objectTotals + 3, os.loss);
    atomicAdd(objectTotals + 4, os.hits);
    if (c.sprayAccounting)
        atomicAdd(c.sprayAccounting + 7, fs.hits + os.hits);
    return a;
}
