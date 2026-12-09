#pragma once
// Rare deterministic fallback for ill-conditioned phase-contact QPs.
// Solves the unchanged nonnegative quadratic program with a feasible active set.
// No diagonal compliance, mass cutoff, or relaxed contact tolerance is added.
template <class RowType>
bool feasibleContactFallback(const std::vector<RowType> &rows, const std::vector<int> &ids, int n,
                             std::vector<double> &lambda, double target = 5e-9) {
    if (n > 2048)
        return false;
    std::vector<int> map(rows.size(), -1), free;
    std::vector<double> scale(n), H(size_t(n) * n, 0), b(n), x(n, 0), g(n), candidate(n),
        physical(n);
    std::vector<char> passive(n, 0);
    for (int i = 0; i < n; i++) {
        map[ids[i]] = i;
        scale[i] = sqrt(rows[ids[i]].diag);
        b[i] = rows[ids[i]].b / scale[i];
    }
    for (int i = 0; i < n; i++) {
        H[size_t(i) * n + i] = 1;
        auto r = rows[ids[i]];
        for (int k = 0; k < 6; k++)
            if (r.col[k] >= 0 && map[r.col[k]] >= 0) {
                int j = map[r.col[k]];
                H[size_t(i) * n + j] = r.off[k] / scale[i] / scale[j];
            }
    }
    // H is a factorization aid, not the equation used to certify convergence.
    // Scaling and converting impulses back to FP64 can amplify rounding enough
    // that H*x appears converged while the original A*lambda is not.
    auto originalGap = [&](int i) {
        auto r = rows[ids[i]];
        double sum = r.b, correction = 0;
        auto subtract = [&](double a, double v) {
            double product = -a * v, productError = std::fma(-a, v, -product);
            double next = sum + product, part = next - sum;
            correction += ((sum - (next - part)) + (product - part)) + productError;
            sum = next;
        };
        subtract(r.diag, physical[i]);
        for (int k = 0; k < 6; k++)
            if (r.col[k] >= 0 && map[r.col[k]] >= 0)
                subtract(r.off[k], physical[map[r.col[k]]]);
        return sum + correction;
    };
    auto gradient = [&]() {
        physical = x;
        for (int i = 0; i < n; i++)
            g[i] = originalGap(i) / scale[i];
    };
    for (int outer = 0; outer < 8 * n; outer++) {
        gradient();
        int enter = -1;
        double greatest = 0;
        for (int i = 0; i < n; i++)
            if (!passive[i] && g[i] > greatest) {
                greatest = g[i];
                enter = i;
            }
        double error = 0;
        for (int i = 0; i < n; i++)
            error = std::max(error, scale[i] * (x[i] > 0 ? fabs(g[i]) : std::max(0., g[i])));
        if (error <= target) {
            for (int i = 0; i < n; i++)
                lambda[ids[i]] = x[i];
            return true;
        }
        if (enter < 0)
            return false;
        passive[enter] = 1;
        for (int inner = 0; inner < 4 * n; inner++) {
            free.clear();
            for (int i = 0; i < n; i++)
                if (passive[i])
                    free.push_back(i);
            int m = int(free.size());
            std::vector<double> L(size_t(m) * m, 0), z(m), rhs(m);
            for (int i = 0; i < m; i++)
                for (int j = 0; j <= i; j++) {
                    double v = H[size_t(free[i]) * n + free[j]];
                    for (int k = 0; k < j; k++)
                        v = std::fma(-L[size_t(i) * m + k], L[size_t(j) * m + k], v);
                    if (i == j) {
                        if (!(v > 0))
                            return false;
                        L[size_t(i) * m + j] = sqrt(v);
                    } else
                        L[size_t(i) * m + j] = v / L[size_t(j) * m + j];
                }
            auto solve = [&](std::vector<double> &v) {
                for (int i = 0; i < m; i++) {
                    for (int j = 0; j < i; j++)
                        v[i] = std::fma(-L[size_t(i) * m + j], v[j], v[i]);
                    v[i] /= L[size_t(i) * m + i];
                }
                for (int i = m - 1; i >= 0; i--) {
                    for (int j = i + 1; j < m; j++)
                        v[i] = std::fma(-L[size_t(j) * m + i], v[j], v[i]);
                    v[i] /= L[size_t(i) * m + i];
                }
            };
            for (int i = 0; i < m; i++)
                z[i] = b[free[i]];
            solve(z);
            // Keep impulses in original units between corrections: repeated scaled
            // round trips can lose the correction at these condition numbers.
            std::fill(physical.begin(), physical.end(), 0);
            for (int i = 0; i < m; i++)
                physical[free[i]] = z[i] / scale[free[i]];
            for (int refine = 0; refine < 3; refine++) {
                for (int i = 0; i < m; i++)
                    rhs[i] = originalGap(free[i]) / scale[free[i]];
                solve(rhs);
                for (int i = 0; i < m; i++)
                    physical[free[i]] += rhs[i] / scale[free[i]];
            }
            candidate = physical;
            bool feasible = true;
            for (int i : free)
                if (candidate[i] <= 0)
                    feasible = false;
            if (feasible) {
                x = candidate;
                break;
            }
            double alpha = 1;
            int leave = -1;
            for (int i : free)
                if (candidate[i] <= 0) {
                    double a = x[i] / (x[i] - candidate[i]);
                    if (a < alpha) {
                        alpha = a;
                        leave = i;
                    }
                }
            if (leave < 0)
                return false;
            for (int i = 0; i < n; i++)
                x[i] = std::max(0., x[i] + alpha * (candidate[i] - x[i]));
            x[leave] = 0;
            passive[leave] = 0;
        }
    }
    return false;
}
