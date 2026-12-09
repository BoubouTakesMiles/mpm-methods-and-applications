// Included inside connectedMixed. Rare fallback for the same convex projection.
// Assemble ALL pair constraints in the common mass-weighted velocity space.
// Solve independent row/DOF components with the existing primal QR active set.
// Restore Dykstra corrections from global multipliers; acceptance still occurs
// only in the caller's unchanged fixed-point and applied-contact checks.
// Cache is scoped to one mechanical timestep. Reuse only an identical matrix
// and global DOF map; rhs may change across nonlinear/projection calls.
std::vector<PrimalContactRow> previousContactRows;
std::vector<int> previousContactInverse;
std::vector<double> previousContactLambda;
auto simultaneousProjection = [&](const double *source, double *result,
                                  std::vector<std::unique_ptr<Buffer<double>>> &correction) {
    auto solveStarted = std::chrono::steady_clock::now();
    std::vector<double> initial(dofs);
    CHECK(cudaMemcpy(initial.data(), source, dofs * sizeof(double), cudaMemcpyDeviceToHost));
    struct Owner {
        int pair, cell;
    };
    std::vector<Owner> owners;
    std::vector<PrimalContactRow> rows;
    std::vector<int> map(dofs, -1), inverse;
    auto column = [&](int key) {
        if (map[key] < 0) {
            map[key] = int(inverse.size());
            inverse.push_back(key);
        }
        return map[key];
    };
    for (int k = 0; k < int(pairs.size()); k++) {
        auto &pair = pairs[k];
        setupPair(pair, source);
        phaseNormals<<<blocks(nc), threads>>>(nc, c, cm.p, cms.p, normals.p);
        if (pair.mask)
            integratedMaskNormals<<<blocks(nc), threads>>>(nc, normals.p, pair.mask->p);
        contactRows<<<blocks(nc), threads>>>(nc, c, normals.p, sm.p, lm.p, sv.p, lv.p, pr.p);
        auto gridRows = pr.download();
        auto nr = normals.download();
        auto ms = sm.download(), ml = lm.download();
        auto kinds = boundaryKinds.download();
        for (int id = 0; id < nc; id++)
            if (gridRows[id].active) {
                PrimalContactRow row;
                int q[3] = {id / (c.n * c.n), (id / c.n) % c.n, id % c.n};
                for (int a = 0; a < 3; a++)
                    for (int side = 0; side < 2; side++) {
                        int f[3] = {q[0], q[1], q[2]};
                        f[a] += side;
                        int face = 3 * ((f[0] * (c.n + 1) + f[1]) * (c.n + 1) + f[2]) + a;
                        if (ms[face] <= 1e-14 || ml[face] <= 1e-14 || kinds[face] || nr[id][a] == 0)
                            continue;
                        double b = .5 * nr[id][a];
                        int ka = offset(pair.s, 0) + face,
                            kb = offset(pair.l, pair.solidSolid ? 0 : 1) + face;
                        row.c.emplace_back(column(ka), b / sqrt(ms[face]));
                        row.c.emplace_back(column(kb), -b / sqrt(ml[face]));
                    }
                double sum = 0, err = 0;
                for (auto a : row.c) {
                    double x = initial[inverse[a.first]], v = a.second * x,
                           e = std::fma(a.second, x, -v), next = sum + v, part = next - sum;
                    err += (sum - (next - part)) + (v - part) + e;
                    sum = next;
                }
                row.b = sum + err;
                rows.push_back(std::move(row));
                owners.push_back({k, id});
            }
    }
    int n = int(rows.size()), d = int(inverse.size());
    std::vector<int> parent(n), owner(d, -1);
    for (int i = 0; i < n; i++)
        parent[i] = i;
    auto root = [&](int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    for (int i = 0; i < n; i++)
        for (auto a : rows[i].c) {
            if (owner[a.first] >= 0)
                parent[root(i)] = root(owner[a.first]);
            else
                owner[a.first] = i;
        }
    std::map<int, std::vector<int>> groups;
    for (int i = 0; i < n; i++)
        groups[root(i)].push_back(i);
    const double preciseTarget = std::min(2e-9, .01 * std::max(1e-12, .05 * target));
    bool reuse = previousContactInverse == inverse && previousContactRows.size() == rows.size() &&
                 previousContactLambda.size() == rows.size();
    for (int i = 0; reuse && i < n; i++)
        reuse = previousContactRows[i].c == rows[i].c;
    int warmGroups = 0, coldRetries = 0;
    std::vector<double> lambda(n), du(d);
    bool ok = true;
    int largest = 0, iterations = 0;
    double residual = 0;
    {
        std::ofstream dump(diagnosticPrefix + ".global_projection_input.txt");
        dump << std::setprecision(17) << n << " " << d << " " << preciseTarget << "\n";
        for (int i = 0; i < n; i++) {
            dump << owners[i].pair << " " << owners[i].cell << " " << rows[i].b << " "
                 << rows[i].c.size();
            for (auto a : rows[i].c)
                dump << " " << a.first << " " << a.second;
            dump << "\n";
        }
    }
    for (auto &group : groups) {
        largest = std::max(largest, int(group.second.size()));
        std::vector<int> localMap(d, -1), localInverse;
        std::vector<PrimalContactRow> localRows;
        for (int i : group.second) {
            PrimalContactRow row;
            row.b = rows[i].b;
            for (auto a : rows[i].c) {
                if (localMap[a.first] < 0) {
                    localMap[a.first] = int(localInverse.size());
                    localInverse.push_back(a.first);
                }
                row.c.emplace_back(localMap[a.first], a.second);
            }
            localRows.push_back(std::move(row));
        }
        std::vector<double> l, u;
        PrimalContactStats stats;
        std::vector<double> seed;
        if (reuse) {
            for (int i : group.second)
                seed.push_back(previousContactLambda[i]);
            warmGroups++;
        }
        bool solved = primalContactProjection(localRows, int(localInverse.size()), l, u,
                                              preciseTarget, stats, reuse ? &seed : nullptr);
        if (!solved && reuse) {
            coldRetries++;
            iterations += stats.iterations;
            stats = PrimalContactStats{};
            solved = primalContactProjection(localRows, int(localInverse.size()), l, u,
                                             preciseTarget, stats);
        }
        if (!solved) {
            ok = false;
            residual = std::max(residual, stats.residual);
            break;
        }
        iterations += stats.iterations;
        residual = std::max(residual, stats.residual);
        for (int j = 0; j < int(group.second.size()); j++)
            lambda[group.second[j]] = l[j];
        for (int j = 0; j < int(localInverse.size()); j++)
            du[localInverse[j]] = u[j];
    }
    if (ok) {
        previousContactRows = rows;
        previousContactInverse = inverse;
        previousContactLambda = lambda;
        auto projected = initial;
        for (int i = 0; i < d; i++)
            projected[inverse[i]] += du[i];
        CHECK(cudaMemcpy(result, projected.data(), dofs * sizeof(double), cudaMemcpyHostToDevice));
        // Dykstra's stored correction is +B^T lambda, while du=-B^T lambda.
        for (int k = 0; k < int(pairs.size()); k++) {
            std::vector<double> corr(2 * nf, 0), warm(nc, 0);
            auto &pair = pairs[k];
            int first = offset(pair.s, 0), second = offset(pair.l, pair.solidSolid ? 0 : 1);
            for (int i = 0; i < n; i++)
                if (owners[i].pair == k) {
                    warm[owners[i].cell] = lambda[i];
                    for (auto a : rows[i].c) {
                        int key = inverse[a.first], local = key >= first && key < first + nf
                                                                ? key - first
                                                                : nf + key - second;
                        if (local < 0 || local >= 2 * nf)
                            throw std::runtime_error("Contact correction mapping error");
                        corr[local] += a.second * lambda[i];
                    }
                }
            correction[k]->upload(corr);
            pairs[k].lambda->upload(warm);
        }
    }
    std::ofstream log(diagnosticPrefix + ".global_projection.jsonl", std::ios::app);
    log << std::setprecision(17) << "{\"time\":" << c.time << ",\"rows\":" << n
        << ",\"dimensions\":" << d << ",\"components\":" << groups.size()
        << ",\"largest_component_rows\":" << largest << ",\"warm_groups\":" << warmGroups
        << ",\"cold_retries\":" << coldRetries << ",\"wall_seconds\":"
        << std::chrono::duration<double>(std::chrono::steady_clock::now() - solveStarted).count()
        << ",\"iterations\":" << iterations << ",\"target\":" << preciseTarget
        << ",\"residual\":" << residual << ",\"success\":" << (ok ? "true" : "false") << "}\n";
    return ok;
};
