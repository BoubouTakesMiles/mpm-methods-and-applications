// Local identification of two liquid velocity traces, in mass-scaled coordinates.
// No unilateral contact, gap penalty, or restitution is used.
__global__ void connectProject(int n, const int *mask, const double *mass, double *x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !mask[i])
        return;
    double a = mass[i], b = mass[n + i];
    if (a <= 0 || b <= 0)
        return;
    double qa = sqrt(a / (a + b)), qb = sqrt(b / (a + b)), v = qa * x[i] + qb * x[n + i];
    x[i] = qa * v;
    x[n + i] = qb * v;
}
__global__ void connectResidual(int n, const double *root, const double *force, const double *x,
                                const double *base, double *r, double dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        r[i] = root[i] > 0 ? dt * root[i] * force[i] - x[i] + base[i] : 0;
}
