#pragma once
// Rare fallback: solve the same mass-metric contact projection in velocity
// space. QR avoids squaring the Jacobian condition number and applies Q*y
// directly instead of subtracting large opposing Lagrange impulses.
struct PrimalContactRow {
    std::vector<std::pair<int, double>> c;
    double b = 0;
};
struct PrimalContactStats {
    int iterations = 0, active = 0;
    double residual = 0;
};
inline double contactAccurateDot(const double *a, const double *b, int n) {
    double sum = 0, err = 0;
    for (int i = 0; i < n; i++) {
        double v = a[i] * b[i], e = std::fma(a[i], b[i], -v), next = sum + v, part = next - sum;
        err += (sum - (next - part)) + (v - part) + e;
        sum = next;
    }
    return sum + err;
}
inline double primalGap(const PrimalContactRow &r, const std::vector<double> &du) {
    double sum = r.b, err = 0;
    for (auto a : r.c) {
        double v = a.second * du[a.first], e = std::fma(a.second, du[a.first], -v), next = sum + v,
               part = next - sum;
        err += (sum - (next - part)) + (v - part) + e;
        sum = next;
    }
    return sum + err;
}
inline bool primalContactProjection(const std::vector<PrimalContactRow> &rows, int dimensions,
                                    std::vector<double> &lambda, std::vector<double> &du,
                                    double target, PrimalContactStats &stats,
                                    const std::vector<double> *seed = nullptr) {
    int n = int(rows.size());
    lambda.assign(n, 0);
    du.assign(dimensions, 0);
    if (!n)
        return true;
    std::vector<double> scale(n), g(n);
    std::vector<char> passive(n, 0);
    std::vector<int> active;
    for (int i = 0; i < n; i++) {
        double norm = 0;
        for (auto a : rows[i].c)
            norm = std::hypot(norm, a.second);
        if (!(norm > 0))
            return false;
        scale[i] = norm;
    }
    // Warm starts are dual feasible; resolve their active set for the NEW rhs.
    bool warmFirst = false;
    if (seed) {
        if (seed->size() != size_t(n))
            return false;
        for (int i = 0; i < n; i++) {
            if (!std::isfinite((*seed)[i]) || (*seed)[i] < 0)
                return false;
            lambda[i] = (*seed)[i];
            passive[i] = lambda[i] > 0;
            warmFirst = warmFirst || passive[i];
        }
        std::vector<double> compensation(dimensions, 0);
        for (int i = 0; i < n; i++)
            if (lambda[i] > 0)
                for (auto a : rows[i].c) {
                    double v = -a.second * lambda[i], e = std::fma(-a.second, lambda[i], -v),
                           next = du[a.first] + v, part = next - du[a.first];
                    compensation[a.first] += (du[a.first] - (next - part)) + (v - part) + e;
                    du[a.first] = next;
                }
        for (int j = 0; j < dimensions; j++)
            du[j] += compensation[j];
    }
    auto equalityProjection = [&](std::vector<double> &candidate, std::vector<double> &correction) {
        active.clear();
        for (int i = 0; i < n; i++)
            if (passive[i])
                active.push_back(i);
        int m = int(active.size()), d = dimensions;
        if (m > d)
            return false;
        std::vector<double> qr(size_t(m) * d, 0), tau(m), rhs(m), y(m), mu(m);
        for (int j = 0; j < m; j++) {
            int row = active[j];
            rhs[j] = rows[row].b / scale[row];
            for (auto a : rows[row].c)
                qr[size_t(j) * d + a.first] = a.second / scale[row];
        }
        for (int k = 0; k < m; k++) {
            double *col = qr.data() + size_t(k) * d;
            double norm = 0;
            for (int i = k; i < d; i++)
                norm = std::hypot(norm, col[i]);
            if (!(norm > 0))
                return false;
            double old = col[k], alpha = -std::copysign(norm, old), denom = old - alpha;
            tau[k] = (alpha - old) / alpha;
            col[k] = alpha;
            for (int i = k + 1; i < d; i++)
                col[i] /= denom;
            for (int j = k + 1; j < m; j++) {
                double *other = qr.data() + size_t(j) * d;
                double val = other[k] + contactAccurateDot(col + k + 1, other + k + 1, d - k - 1);
                val *= tau[k];
                other[k] -= val;
                for (int i = k + 1; i < d; i++)
                    other[i] = std::fma(-val, col[i], other[i]);
            }
        }
        auto solveTranspose = [&](const std::vector<double> &b, std::vector<double> &v) {
            v = b;
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < i; j++)
                    v[i] = std::fma(-qr[size_t(i) * d + j], v[j], v[i]);
                v[i] /= qr[size_t(i) * d + i];
            }
        };
        auto solveUpper = [&](std::vector<double> &v) {
            for (int i = m - 1; i >= 0; i--) {
                for (int j = i + 1; j < m; j++)
                    v[i] = std::fma(-qr[size_t(j) * d + i], v[j], v[i]);
                v[i] /= qr[size_t(i) * d + i];
            }
        };
        auto applyQ = [&](const std::vector<double> &v, std::vector<double> &out) {
            out.assign(d, 0);
            for (int i = 0; i < m; i++)
                out[i] = -v[i];
            for (int k = m - 1; k >= 0; k--) {
                double *col = qr.data() + size_t(k) * d;
                double val = tau[k] * (out[k] + contactAccurateDot(col + k + 1, out.data() + k + 1,
                                                                   d - k - 1));
                out[k] -= val;
                for (int i = k + 1; i < d; i++)
                    out[i] = std::fma(-val, col[i], out[i]);
            }
        };
        solveTranspose(rhs, y);
        mu = y;
        solveUpper(mu);
        applyQ(y, correction);
        // Refine primal equalities; do not reconstruct the correction from lambda.
        for (int refinement = 0; refinement < 3; refinement++) {
            double err = 0;
            for (int j = 0; j < m; j++) {
                rhs[j] = primalGap(rows[active[j]], correction);
                err = std::max(err, std::abs(rhs[j]));
                rhs[j] /= scale[active[j]];
            }
            if (err <= .1 * target)
                break;
            solveTranspose(rhs, y);
            std::vector<double> delta;
            applyQ(y, delta);
            for (int i = 0; i < d; i++)
                correction[i] += delta[i];
            solveUpper(y);
            for (int j = 0; j < m; j++)
                mu[j] += y[j];
        }
        candidate.assign(n, 0);
        for (int j = 0; j < m; j++)
            candidate[active[j]] = mu[j] / scale[active[j]];
        return std::all_of(candidate.begin(), candidate.end(),
                           [](double x) { return std::isfinite(x); }) &&
               std::all_of(correction.begin(), correction.end(),
                           [](double x) { return std::isfinite(x); });
    };
    for (int outer = 0; outer < 8 * n + 32; outer++) {
        int enter = -1;
        double greatest = 0, error = 0;
        for (int i = 0; i < n; i++) {
            g[i] = primalGap(rows[i], du);
            error = std::max(error, lambda[i] > 0 ? std::abs(g[i]) : std::max(0., g[i]));
            if (!passive[i] && g[i] / scale[i] > greatest) {
                greatest = g[i] / scale[i];
                enter = i;
            }
        }
        stats.iterations = outer;
        stats.residual = error;
        stats.active = int(std::count(passive.begin(), passive.end(), char(1)));
        if (!warmFirst) {
            if (error <= target)
                return true;
            if (enter < 0)
                return false;
            passive[enter] = 1;
        }
        warmFirst = false;
        bool accepted = false;
        for (int inner = 0; inner < 4 * n + 32; inner++) {
            std::vector<double> candidate, delta;
            if (!equalityProjection(candidate, delta))
                return false;
            bool feasible = true;
            for (int i : active)
                if (candidate[i] <= 0)
                    feasible = false;
            if (feasible) {
                lambda.swap(candidate);
                du.swap(delta);
                accepted = true;
                break;
            }
            double alpha = 1;
            int leave = -1;
            for (int i : active)
                if (candidate[i] <= 0) {
                    double step = lambda[i] / (lambda[i] - candidate[i]);
                    if (step < alpha) {
                        alpha = step;
                        leave = i;
                    }
                }
            if (leave < 0)
                return false;
            for (int i = 0; i < n; i++)
                lambda[i] = std::max(0., lambda[i] + alpha * (candidate[i] - lambda[i]));
            for (int i = 0; i < dimensions; i++)
                du[i] += alpha * (delta[i] - du[i]);
            lambda[leave] = 0;
            passive[leave] = 0;
        }
        if (!accepted)
            return false;
    }
    return false;
}
