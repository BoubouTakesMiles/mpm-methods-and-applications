#pragma once
// Certify the original FP64 matrix equation while retaining product and sum
// roundoff. This changes arithmetic, not the equation or its acceptance limit.
GPU void contactAccumulate(double a, double x, double &sum, double &correction) {
    double product = __dmul_rn(a, x), error = __fma_rn(a, x, -product);
    double next = __dadd_rn(sum, product), part = __dsub_rn(next, sum);
    correction = __dadd_rn(correction, __dadd_rn(__dadd_rn(__dsub_rn(sum, __dsub_rn(next, part)),
                                                           __dsub_rn(product, part)),
                                                 error));
    sum = next;
}
GPU double contactGapPrecise(const Row &row, int i, const double *x) {
    double sum = row.b, correction = 0;
    contactAccumulate(-row.diag, x[i], sum, correction);
    for (int k = 0; k < 6; k++)
        if (row.col[k] >= 0)
            contactAccumulate(-row.off[k], x[row.col[k]], sum, correction);
    return __dadd_rn(sum, correction);
}
