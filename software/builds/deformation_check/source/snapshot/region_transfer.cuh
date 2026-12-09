// Experimental geometry-connected transfer regions. Uses exactly the same
// domain and sampling rule as domainOccupancy, with face-connected subvoxels.
GPU int regionRoot(int *parent, int p) {
    int q;
    while ((q = atomicAdd(parent + p, 0)) != p)
        p = q;
    return p;
}
GPU void regionUnion(int *parent, int a, int b) {
    for (;;) {
        a = regionRoot(parent, a);
        b = regionRoot(parent, b);
        if (a == b)
            return;
        int hi = max(a, b), lo = min(a, b);
        if (atomicCAS(parent + hi, hi, lo) == hi)
            return;
    }
}
__global__ void regionParents(int count, int *parent) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        parent[i] = i;
}
__global__ void regionDomains(const Particle *p, int count, Params c, int *owner, int *parent,
                              bool join) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count)
        return;
    auto a = p[id];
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
                if (inside) {
                    int k = index3(x, y, z, n);
                    if (join) {
                        int other = owner[k];
                        if (other >= 0)
                            regionUnion(parent, id, other);
                    } else
                        atomicCAS(owner + k, -1, id);
                }
            }
}
__global__ void regionNeighbors(int size, int n, const int *owner, int *parent) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size || owner[i] < 0)
        return;
    int x, y, z;
    coords(i, n, x, y, z);
    int offsets[3] = {n * n, n, 1}, q[3] = {x, y, z};
    for (int a = 0; a < 3; a++)
        if (q[a] + 1 < n) {
            int other = owner[i + offsets[a]];
            if (other >= 0)
                regionUnion(parent, owner[i], other);
        }
}
__global__ void regionLabels(int count, int *parent, int *labels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        labels[i] = regionRoot(parent, i);
}
__global__ void regionExtract(int count, const int *ids, const Particle *all, Particle *part) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        part[i] = all[ids[i]];
}
__global__ void regionInsert(int count, const int *ids, const Particle *part, Particle *all) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        all[ids[i]] = part[i];
}
