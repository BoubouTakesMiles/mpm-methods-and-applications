#pragma once
// Voxel MAC pressure boundaries. Geometry is evaluated at the current absolute
// scene time. Free-slip ghost samples mirror tangential velocity; sticky ghosts
// mirror all velocity components about the prescribed surface velocity.
GPU objects::Vec facePosition(int id, int axis, Params c) {
    int q[3];
    coords(id, c.n + 1, q[0], q[1], q[2]);
    objects::Vec x;
    for (int j = 0; j < 3; j++)
        x[j] = (q[j] + (j == axis ? 0. : .5)) / c.n;
    return x;
}
struct GridSurface {
    double distance = 1e30;
    objects::Vec normal, velocity;
    bool sticky = false;
    int object = -1;
};
GPU GridSurface gridSurface(objects::Vec x, Params c) {
    GridSurface best;
    if (c.floor >= 0) {
        best.distance = x[1] - c.floor;
        best.normal[1] = 1;
        best.sticky = c.stickyFloor;
    }
    for (int i = 0; i < c.objectCount; i++) {
        const auto &o = sceneObjects[i];
        auto d = objects::distance(o, x, c.time);
        if (d.value < best.distance) {
            best.distance = d.value;
            best.normal = d.normal;
            best.velocity = objects::surfaceVelocity(o,c.time);
            best.sticky = o.sticky != 0;
            best.object = i;
        }
    }
    return best;
}
__global__ void classifySolidCells(int size, Params c, int *solid) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= size)
        return;
    int q[3];
    coords(id, c.n, q[0], q[1], q[2]);
    objects::Vec x{{(q[0] + .5) / c.n, (q[1] + .5) / c.n, (q[2] + .5) / c.n}};
    solid[id] = gridSurface(x, c).distance <= 1e-12;
}
__global__ void classifyBoundaryFaces(int size, Params c, const int *solid, int *kinds,
                                      double *velocity) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= size)
        return;
    int a = k % 3, q[3];
    coords(k / 3, c.n + 1, q[0], q[1], q[2]);
    bool physical = q[a] > 0 && q[a] < c.n;
    for (int j = 0; j < 3; j++)
        if (j != a)
            physical &= q[j] < c.n;
    if (!physical) {
        kinds[k] = 3;
        velocity[k] = 0;
        return;
    }
    int lo[3] = {q[0], q[1], q[2]};
    lo[a]--;
    bool left = solid[index3(lo[0], lo[1], lo[2], c.n)],
         right = solid[index3(q[0], q[1], q[2], c.n)];
    auto surface = gridSurface(facePosition(k / 3, a, c), c);
    kinds[k] = left && right ? 2 : (left || right || surface.distance < -1e-12 ? 1 : 0);
    velocity[k] = surface.velocity[a];
}
__global__ void imposeWallFaces(int size, Params c, double *v) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < size && (c.boundaryKinds[k] == 1 || c.boundaryKinds[k] == 3))
        v[k] = c.boundaryVelocity[k];
}
GPU double sampleOutside(objects::Vec x, int axis, Params c, const double *mass,
                         const double *source, double fallback) {
    int base[3];
    double f[3];
    for (int j = 0; j < 3; j++) {
        double q = x[j] * c.n - (j == axis ? 0. : .5);
        base[j] = int(floor(q));
        f[j] = q - base[j];
    }
    double value = 0, weight = 0;
    for (int dx = 0; dx < 2; dx++)
        for (int dy = 0; dy < 2; dy++)
            for (int dz = 0; dz < 2; dz++) {
                int p[3] = {base[0] + dx, base[1] + dy, base[2] + dz};
                if (p[0] < 0 || p[1] < 0 || p[2] < 0 || p[0] > c.n || p[1] > c.n || p[2] > c.n)
                    continue;
                int k = 3 * index3(p[0], p[1], p[2], c.n + 1) + axis;
                if (c.boundaryKinds[k] >= 2 || mass[k] <= 1e-14)
                    continue;
                double w = (dx ? f[0] : 1 - f[0]) * (dy ? f[1] : 1 - f[1]) * (dz ? f[2] : 1 - f[2]);
                value += w * source[k];
                weight += w;
            }
    return weight > 1e-14 ? value / weight : fallback;
}
__global__ void extendWallGhosts(int size, Params c, const double *mass, const double *source,
                                 double *target) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= size || c.boundaryKinds[k] != 2)
        return;
    auto x = facePosition(k / 3, k % 3, c);
    auto surface = gridSurface(x, c);
    // Ghost reflection is about the velocity at the physical surface, which
    // is zero for every static boundary.
    auto mirror = objects::add(x, objects::mul(-2 * fmin(surface.distance, 0.), surface.normal));
    objects::Vec v;
    for (int a = 0; a < 3; a++)
        v[a] = sampleOutside(mirror, a, c, mass, source, surface.velocity[a]);
    auto relative = objects::add(v, objects::mul(-1, surface.velocity));
    v = surface.sticky ? objects::add(objects::mul(2, surface.velocity), objects::mul(-1, v))
                       : objects::add(v, objects::mul(-2 * objects::dot(relative, surface.normal),
                                                      surface.normal));
    // A ghost overwrite is not an orthogonal grid projection. Bound it by
    // the original local speed relative to the wall, preventing stationary
    // boundaries from adding mass-weighted grid kinetic energy.
    double wall = surface.velocity[k % 3], limit = fabs(source[k] - wall);
    target[k] = wall + fmin(limit, fmax(-limit, v[k % 3] - wall));
}
// MELT 2014 section 5.7: integrate the cubic face basis over interior MAC
// cells. Along the face axis the four cell integrals are (1,11,11,1)/24;
// transverse integrals are (1,76,230,76,1)/384. Their product has units h^3.
__global__ void pressureControlVolumes(int size, Params c, const int *active, double *volume) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= size)
        return;
    int a = k % 3, q[3];
    coords(k / 3, c.n + 1, q[0], q[1], q[2]);
    const double along[4] = {1. / 24, 11. / 24, 11. / 24, 1. / 24};
    const double across[5] = {1. / 384, 76. / 384, 230. / 384, 76. / 384, 1. / 384};
    double sum = 0;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 5; j++)
            for (int l = 0; l < 5; l++) {
                int cell[3];
                cell[a] = q[a] + i - 2;
                cell[(a + 1) % 3] = q[(a + 1) % 3] + j - 2;
                cell[(a + 2) % 3] = q[(a + 2) % 3] + l - 2;
                if (cell[0] >= 0 && cell[1] >= 0 && cell[2] >= 0 && cell[0] < c.n &&
                    cell[1] < c.n && cell[2] < c.n &&
                    active[index3(cell[0], cell[1], cell[2], c.n)])
                    sum += along[i] * across[j] * across[l];
            }
    volume[k] = sum / (double(c.n) * c.n * c.n);
}
