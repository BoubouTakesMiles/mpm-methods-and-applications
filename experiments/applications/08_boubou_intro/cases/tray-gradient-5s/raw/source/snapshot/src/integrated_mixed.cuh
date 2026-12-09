// Included inside Solver. Same phase laws; persistent region fields and heat.
void connectedMixed(double dt) {
    std::vector<Solver *> ws;
    if (regionCount == 1)
        ws.push_back(this);
    else
        for (auto &w : regionSolvers)
            ws.push_back(w.get());
    int ng = int(ws.size());
    if (ng > 2 && !c.brittleFragments)
        throw std::runtime_error("Integrated test supports at most two persistent initial regions");
    int dofs = 2 * ng * nf;
    auto offset = [&](int k, int phase) { return (2 * k + phase) * nf; };
    Buffer<double> mass(dofs), base(dofs), x(dofs), res(dofs), delta(dofs), impulse(dofs),
        input(dofs), old(dofs), difference(dofs), linearWork(dofs), connectionMass(2 * nf),
        connectionWork(2 * nf);
    impulse.zero();
    std::vector<std::unique_ptr<AveragedBulk>> avg;
    auto state = particles.download();
    std::vector<bool> hasS(ng, false), hasL(ng, false);
    for (int k = 0; k < ng; k++) {
        auto &w = *ws[k];
        w.c.time = c.time;
        w.error.zero();
        if (ng > 1) {
            w.floorTotals.zero();
            w.objectTotals.zero();
            regionExtract<<<blocks(w.count), threads>>>(w.count, regionMaps[k]->p, particles.p,
                                                        w.particles.p);
        }
        for (int id : regionMembership[k]) {
            hasS[k] = hasS[k] || state[id].phase == 0;
            hasL[k] = hasL[k] || (state[id].phase == 1 && !state[id].spray);
        }
        w.predictMechanical(dt, false);
        copy(nf, mass.p + offset(k, 0), w.sm.p);
        copy(nf, mass.p + offset(k, 1), w.lm.p);
        shearRhs<<<blocks(nf), threads>>>(nf, w.sroot.p, w.sv.p, base.p + offset(k, 0));
        shearRhs<<<blocks(nf), threads>>>(nf, w.lroot.p, w.lv.p, base.p + offset(k, 1));
        avg.push_back(std::make_unique<AveragedBulk>(w.count, nc, w.particles.p, w.cs.p));
    }
    if (ng > 1) {
        CHECK(cudaMemcpy(boundaryKinds.p, ws[0]->boundaryKinds.p, nf * sizeof(int),
                         cudaMemcpyDeviceToDevice));
    }
    struct Pair {
        int s, l;
        std::unique_ptr<Buffer<int>> mask;
        std::unique_ptr<Buffer<double>> lambda;
        bool solidSolid = false;
    };
    std::vector<Pair> pairs;
    std::vector<int> connected(nf), sharedPressure(nc), cross01(nc), cross10(nc);
    std::vector<std::vector<int>> internal(ng, std::vector<int>(nc));
    int wet = 0, crossContacts = 0;
    auto markCells = [&](double point[3], std::vector<int> &mask) {
        int lo[3];
        for (int j = 0; j < 3; j++)
            lo[j] = int(floor(point[j] * c.n - .5));
        for (int u = 0; u < 2; u++)
            for (int v = 0; v < 2; v++)
                for (int z = 0; z < 2; z++) {
                    int q[3] = {lo[0] + u, lo[1] + v, lo[2] + z};
                    if (q[0] >= 0 && q[1] >= 0 && q[2] >= 0 && q[0] < c.n && q[1] < c.n &&
                        q[2] < c.n)
                        mask[(q[0] * c.n + q[1]) * c.n + q[2]] = 1;
                }
    };
    if (ng == 2 && !c.brittleFragments) {
        auto hm = mass.download();
        auto kinds = ws[0]->boundaryKinds.download();
        // Conservative AABB broad phase only; exact reconstructed-domain checks follow.
        std::vector<std::vector<int>> bins(nc);
        std::vector<int> seen(count, -1);
        std::vector<std::pair<int, int>> possible;
        auto range = [&](int id, int low[3], int high[3]) {
            auto &a = state[id];
            M A = a.phase ? cbrt(physicalVolume(a)) * eye() : cbrt(a.volume) * (a.f * a.fp);
            for (int k = 0; k < 3; k++) {
                double extent = 0;
                for (int j = 0; j < 3; j++)
                    extent += .5 * fabs(A(k, j));
                low[k] = std::max(0, std::min(c.n - 1, int(floor((a.x[k] - extent) * c.n))));
                high[k] = std::max(0, std::min(c.n - 1, int(floor((a.x[k] + extent) * c.n))));
            }
        };
        for (int ib : regionMembership[1]) {
            int lo[3], hi[3];
            range(ib, lo, hi);
            for (int i = lo[0]; i <= hi[0]; i++)
                for (int j = lo[1]; j <= hi[1]; j++)
                    for (int k = lo[2]; k <= hi[2]; k++)
                        bins[(i * c.n + j) * c.n + k].push_back(ib);
        }
        for (int ia : regionMembership[0]) {
            int lo[3], hi[3];
            range(ia, lo, hi);
            for (int i = lo[0]; i <= hi[0]; i++)
                for (int j = lo[1]; j <= hi[1]; j++)
                    for (int k = lo[2]; k <= hi[2]; k++)
                        for (int ib : bins[(i * c.n + j) * c.n + k])
                            if (seen[ib] != ia) {
                                seen[ib] = ia;
                                possible.emplace_back(ia, ib);
                            }
        }
        for (auto pair : possible) {
            int ia = pair.first, ib = pair.second;
            auto &a = state[ia];
            auto &b = state[ib];
            double point[3];
            if (a.phase && b.phase) {
                double ra = .5 * cbrt(physicalVolume(a)), rb = .5 * cbrt(physicalVolume(b)),
                       gap = -1e30;
                for (int j = 0; j < 3; j++) {
                    gap = std::max(gap, fabs(a.x[j] - b.x[j]) - ra - rb);
                    point[j] = .5 * (std::max(a.x[j] - ra, b.x[j] - rb) +
                                     std::min(a.x[j] + ra, b.x[j] + rb));
                }
                if (gap > 0)
                    continue;
                wet++;
                markCells(point, sharedPressure);
                for (int axis = 0; axis < 3; axis++) {
                    int lo[3];
                    for (int j = 0; j < 3; j++)
                        lo[j] = int(floor(point[j] * c.n - (j == axis ? 0 : .5)));
                    for (int u = 0; u < 2; u++)
                        for (int v = 0; v < 2; v++)
                            for (int z = 0; z < 2; z++) {
                                int q[3] = {lo[0] + u, lo[1] + v, lo[2] + z};
                                if (q[0] < 0 || q[1] < 0 || q[2] < 0 || q[0] > c.n || q[1] > c.n ||
                                    q[2] > c.n)
                                    continue;
                                int f = 3 * ((q[0] * (c.n + 1) + q[1]) * (c.n + 1) + q[2]) + axis;
                                if (!kinds[f] && hm[offset(0, 1) + f] > 1e-14 &&
                                    hm[offset(1, 1) + f] > 1e-14)
                                    connected[f] = 1;
                            }
                }
            } else if (integratedIntersect(a, b, point)) {
                if (!a.phase && !b.phase)
                    throw std::runtime_error(
                        "Cross-region solid-solid contact is outside this experiment");
                markCells(point, a.phase ? cross10 : cross01);
                crossContacts++;
            }
        }
        copy(nf, connectionMass.p, ws[0]->lm.p);
        copy(nf, connectionMass.p + nf, ws[1]->lm.p);
    }

    // Fragments use independent solid fields; only intersecting material domains
    // activate compressive, frictionless contact. No tensile reattachment.
    if (c.brittleFragments && ng > 1) {
        std::vector<V> ext(count);
        for (int i = 0; i < count; i++) {
            M A = cbrt(state[i].volume) * (state[i].f * state[i].fp);
            for (int a = 0; a < 3; a++)
                for (int j = 0; j < 3; j++)
                    ext[i][a] += .5 * fabs(A(a, j));
        }
        for (int ka = 0; ka < ng; ka++)
            for (int kb = ka + 1; kb < ng; kb++) {
                std::vector<int> mask(nc);
                bool contact = false;
                for (int ia : regionMembership[ka])
                    for (int ib : regionMembership[kb]) {
                        bool apart = false;
                        for (int a = 0; a < 3; a++)
                            apart |= fabs(state[ia].x[a] - state[ib].x[a]) >
                                     ext[ia][a] + ext[ib][a] + 1e-12;
                        if (apart)
                            continue;
                        double point[3];
                        if (integratedIntersect(state[ia], state[ib], point)) {
                            markCells(point, mask);
                            contact = true;
                        }
                    }
                if (contact) {
                    Pair pair{ka, kb, std::make_unique<Buffer<int>>(nc),
                              std::make_unique<Buffer<double>>(nc), true};
                    pair.mask->upload(mask);
                    pair.lambda->zero();
                    pairs.push_back(std::move(pair));
                }
            }
    }
    // Apply the same geometric gate within an initial body as across bodies.
    for (int k = 0; k < ng; k++)
        if (hasS[k] && hasL[k])
            for (int ia : regionMembership[k])
                if (!state[ia].phase)
                    for (int ib : regionMembership[k])
                        if (state[ib].phase && !state[ib].spray) {
                            const auto &a = state[ia];
                            const auto &b = state[ib];
                            M A = cbrt(a.volume) * (a.f * a.fp);
                            double radius = .5 * cbrt(physicalVolume(b));
                            bool apart = false;
                            for (int axis = 0; axis < 3; axis++) {
                                double extent = radius;
                                for (int j = 0; j < 3; j++)
                                    extent += .5 * fabs(A(axis, j));
                                apart |= fabs(a.x[axis] - b.x[axis]) > extent + 1e-12;
                            }
                            if (apart)
                                continue;
                            double point[3];
                            if (integratedIntersect(a, b, point))
                                markCells(point, internal[k]);
                        }
    for (int ks = 0; ks < ng; ks++)
        for (int kl = 0; kl < ng; kl++)
            if (hasS[ks] && hasL[kl]) {
                auto &geometryMask = ks == kl ? internal[ks] : (ks == 0 ? cross01 : cross10);
                if (std::none_of(geometryMask.begin(), geometryMask.end(),
                                 [](int v) { return v != 0; }))
                    continue;
                Pair pair{ks, kl, nullptr, std::make_unique<Buffer<double>>(nc)};
                pair.lambda->zero();
                pair.mask = std::make_unique<Buffer<int>>(nc);
                pair.mask->upload(geometryMask);
                pairs.push_back(std::move(pair));
            }
    Buffer<int> connectionMask(nf), pressureShared(nc);
    connectionMask.upload(connected);
    pressureShared.upload(sharedPressure);
    bool connect = std::any_of(connected.begin(), connected.end(), [](int v) { return v != 0; });
    auto averaging = [&](bool tangent) {
        for (auto &a : avg)
            a->scatter(tangent ? a->temp.p : a->J.p, false);
        avgNormalize<<<blocks(nc), threads>>>(nc, ng == 2 ? pressureShared.p : nullptr,
                                              avg[0]->weights.p,
                                              ng == 2 ? avg[1]->weights.p : nullptr, avg[0]->grid.p,
                                              ng == 2 ? avg[1]->grid.p : nullptr);
        for (auto &a : avg) {
            a->gather(a->bar.p, false);
            avgPressure<<<blocks(a->n), threads>>>(a->n, a->p, a->bar.p, a->value.p,
                                                   a->compressionMask.p, c.bulk, tangent);
            a->scatter(a->value.p, true);
        }
        avgNormalize<<<blocks(nc), threads>>>(nc, ng == 2 ? pressureShared.p : nullptr,
                                              avg[0]->weights.p,
                                              ng == 2 ? avg[1]->weights.p : nullptr, avg[0]->grid.p,
                                              ng == 2 ? avg[1]->grid.p : nullptr);
        for (auto &a : avg)
            a->gather(a->value.p, true);
    };
    auto loadVelocities = [&](const double *field) {
        for (int k = 0; k < ng; k++) {
            auto &w = *ws[k];
            shearReturn<<<blocks(nf), threads>>>(nf, w.sroot.p, field + offset(k, 0), w.sv.p);
            shearReturn<<<blocks(nf), threads>>>(nf, w.lroot.p, field + offset(k, 1), w.lv.p);
            w.boundary(w.sv.p, w.sm.p);
            w.boundary(w.lv.p, w.lm.p);
        }
    };
    // Parent scratch buffers implement the unchanged two-phase normal constraint.
    auto setupPair = [&](Pair &pair, const double *field) {
        auto &sw = *ws[pair.s];
        auto &lw = *ws[pair.l];
        if (&sw != this)
            copy(nf, sm.p, sw.sm.p);
        if (&lw != this)
            copy(nf, lm.p, pair.solidSolid ? lw.sm.p : lw.lm.p);
        if (pair.solidSolid) {
            copy(nc, cms.p, sw.cms.p);
            mix(nc, cm.p, sw.cms.p, lw.cms.p, 1, 1);
        } else if (pair.s == pair.l) {
            if (&sw != this) {
                copy(nc, cms.p, sw.cms.p);
                copy(nc, cm.p, sw.cm.p);
            }
        } else {
            mix(nc, cm.p, lw.cm.p, lw.cms.p, 1, -1);
            mix(nc, cm.p, cm.p, sw.cms.p, 1, 1);
            copy(nc, cms.p, sw.cms.p);
        }
        shearReturn<<<blocks(nf), threads>>>(nf, sw.sroot.p, field + offset(pair.s, 0), sv.p);
        shearReturn<<<blocks(nf), threads>>>(nf, pair.solidSolid ? lw.sroot.p : lw.lroot.p,
                                             field + offset(pair.l, pair.solidSolid ? 0 : 1), lv.p);
    };
    auto checkPairs = [&](const double *field) {
        double maximum = 0;
        for (auto &pair : pairs) {
            setupPair(pair, field);
            phaseNormals<<<blocks(nc), threads>>>(nc, c, cm.p, cms.p, normals.p);
            if (pair.mask)
                integratedMaskNormals<<<blocks(nc), threads>>>(nc, normals.p, pair.mask->p);
            contactRows<<<blocks(nc), threads>>>(nc, c, normals.p, sm.p, lm.p, sv.p, lv.p, pr.p);
            auto first = thrust::make_counting_iterator(0);
            auto end =
                thrust::copy_if(thrust::device, first, first + nc,
                                thrust::device_pointer_cast(active.p), ActiveContactRow{pr.p});
            int contacts = int(end - thrust::device_pointer_cast(active.p));
            if (contacts) {
                integratedContactCheck<<<blocks(contacts), threads>>>(contacts, active.p, pr.p,
                                                                      pair.lambda->p, rhs.p);
                maximum = std::max(
                    maximum, thrust::reduce(thrust::device, thrust::device_pointer_cast(rhs.p),
                                            thrust::device_pointer_cast(rhs.p + contacts), 0.,
                                            thrust::maximum<double>()));
            }
        }
        return maximum;
    };
    double target = std::max(1e-10, 1e-9 * l2norm(dofs, base.p)), contactMaximum = 0;
    int projectionMax = 0;
#include "simultaneous_contact.cuh"
    auto projectConstraints = [&](const double *source, double *result) {
        copy(dofs, result, source);
        int constraints = int(pairs.size()) + (connect ? 1 : 0);
        if (!constraints)
            return;
        std::vector<std::unique_ptr<Buffer<double>>> correction;
        for (int j = 0; j < constraints; j++) {
            correction.push_back(std::make_unique<Buffer<double>>(2 * nf));
            correction.back()->zero();
        }
        double finalChange = 0, finalError = 0;
        for (int sweep = 0; sweep < 128; sweep++) {
            // Same 64-sweep fast path. On failure, solve the same projection globally,
            // then require the unchanged Dykstra fixed-point and applied-contact checks.
            if (sweep == 64) {
                if (!c.brittleFragments || connect ||
                    !simultaneousProjection(source, result, correction))
                    break;
            }
            copy(dofs, old.p, result);
            int slot = 0;
            if (connect) {
                int a = offset(0, 1), b = offset(1, 1);
                mix(nf, linearWork.p + a, result + a, correction[slot]->p, 1, 1);
                mix(nf, linearWork.p + b, result + b, correction[slot]->p + nf, 1, 1);
                copy(nf, connectionWork.p, linearWork.p + a);
                copy(nf, connectionWork.p + nf, linearWork.p + b);
                connectProject<<<blocks(nf), threads>>>(nf, connectionMask.p, connectionMass.p,
                                                        connectionWork.p);
                copy(nf, result + a, connectionWork.p);
                copy(nf, result + b, connectionWork.p + nf);
                mix(nf, correction[slot]->p, linearWork.p + a, result + a, 1, -1);
                mix(nf, correction[slot]->p + nf, linearWork.p + b, result + b, 1, -1);
                slot++;
            }
            for (auto &pair : pairs) {
                int a = offset(pair.s, 0), b = offset(pair.l, pair.solidSolid ? 0 : 1);
                mix(nf, linearWork.p + a, result + a, correction[slot]->p, 1, 1);
                mix(nf, linearWork.p + b, result + b, correction[slot]->p + nf, 1, 1);
                copy(nf, result + a, linearWork.p + a);
                copy(nf, result + b, linearWork.p + b);
                setupPair(pair, result);
                solveContact(pair.lambda->p, pair.mask ? pair.mask->p : nullptr, 2e-9);
                copy(nc, pair.lambda->p, solution.p);
                shearRhs<<<blocks(nf), threads>>>(nf, ws[pair.s]->sroot.p, sv.p,
                                                  result + offset(pair.s, 0));
                shearRhs<<<blocks(nf), threads>>>(
                    nf, pair.solidSolid ? ws[pair.l]->sroot.p : ws[pair.l]->lroot.p, lv.p,
                    result + offset(pair.l, pair.solidSolid ? 0 : 1));
                mix(nf, correction[slot]->p, linearWork.p + a, result + a, 1, -1);
                mix(nf, correction[slot]->p + nf, linearWork.p + b, result + b, 1, -1);
                slot++;
            }
            mix(dofs, difference.p, result, old.p, 1, -1);
            finalChange = l2norm(dofs, difference.p);
            if (sweep == 31 || sweep == 63 || sweep == 64 || sweep == 127) {
                double checked = checkPairs(result);
                std::ofstream trace(diagnosticPrefix + ".projection_trace.jsonl", std::ios::app);
                trace << std::setprecision(17) << "{\"time\":" << c.time
                      << ",\"sweep\":" << sweep + 1 << ",\"constraints\":" << constraints
                      << ",\"change\":" << finalChange
                      << ",\"change_target\":" << std::max(1e-12, .05 * target)
                      << ",\"applied_contact\":" << checked << ",\"contact_target\":1e-8}\n";
            }
            // One constraint is already its own projection: Dykstra cycling is only
            // needed for intersections. Requiring a repeated approximate projection
            // to be bitwise stationary imposes an unrelated, tighter stopping test.
            if (constraints == 1 || finalChange <= std::max(1e-12, .05 * target)) {
                finalError = checkPairs(result);
                if (finalError <= 1e-8) {
                    contactMaximum = std::max(contactMaximum, finalError);
                    projectionMax = std::max(projectionMax, sweep + 1);
                    return;
                }
            }
        }
        finalError = checkPairs(result);
        std::ostringstream message;
        message << std::scientific << std::setprecision(17)
                << "Mixed-region contact projection failed at " << c.time << " constraints "
                << constraints << " delta " << finalChange << " contact " << finalError;
        throw std::runtime_error(message.str());
    };
    auto shearContribution = [&](int k, const double *in, double *out) {
        auto &w = *ws[k];
        w.ff.zero();
        shearGather<<<blocks(w.count), threads>>>(w.particles.p, w.count, w.fs.p, w.sroot.p, in,
                                                  w.tangent.p, w.response.p);
        shearScatter<<<blocks(w.count), threads>>>(w.particles.p, w.count, w.fs.p, w.response.p,
                                                   w.ff.p);
        mix(nf, out, out, w.ff.p, 1, .5);
    };
    copy(dofs, x.p, base.p);
    projectConstraints(base.p, x.p);
    mix(dofs, impulse.p, x.p, base.p, 1, -1);
    auto evaluate = [&]() {
        loadVelocities(x.p);
        for (int k = 0; k < ng; k++) {
            auto &w = *ws[k];
            avgKinematics<<<blocks(w.count), threads>>>(w.count, w.particles.p, w.fs.p, w.sv.p,
                                                        w.lv.p, w.c, dt, avg[k]->cof.p, avg[k]->J.p,
                                                        w.error.p);
            w.check();
        }
        averaging(false);
        for (int k = 0; k < ng; k++) {
            auto &w = *ws[k];
            w.sf.zero();
            w.lf.zero();
            avgForce<<<blocks(w.count), threads>>>(w.count, w.particles.p, w.fs.p, avg[k]->cof.p,
                                                   avg[k]->J.p, avg[k]->value.p, c, w.sf.p, w.lf.p);
            for (int phase = 0; phase < 2; phase++) {
                int at = offset(k, phase);
                auto root = phase ? w.lroot.p : w.sroot.p;
                auto force = phase ? w.lf.p : w.sf.p;
                mix(nf, difference.p + at, x.p + at, base.p + at, 1, -1);
                CHECK(cudaMemset(linearWork.p + at, 0, nf * sizeof(double)));
                if (!phase && hasS[k])
                    shearContribution(k, difference.p + at, linearWork.p + at);
                bulkFinish<<<blocks(nf), threads>>>(nf, root, difference.p + at, linearWork.p + at,
                                                    dt);
                bulkResidual<<<blocks(nf), threads>>>(nf, root, force, linearWork.p + at,
                                                      impulse.p + at, res.p + at, dt);
            }
        }
        return l2norm(dofs, res.p);
    };
    double residual = 0;
    int iterations = 0;
    Krylov solve(dofs);
    for (int it = 0; it <= 64; it++) {
        residual = evaluate();
        iterations = it;
        if (residual <= target)
            break;
        if (it == 64) {
            std::ostringstream message;
            message << std::scientific << residual << " target " << target;
            throw std::runtime_error("Integrated mixed nonlinear residual failed: " +
                                     message.str());
        }
        auto action = [&](const double *in, double *result) {
            CHECK(cudaMemset(result, 0, dofs * sizeof(double)));
            for (int k = 0; k < ng; k++) {
                auto &w = *ws[k];
                avgDirection<<<blocks(w.count), threads>>>(w.count, w.particles.p, w.fs.p,
                                                           avg[k]->cof.p, w.lroot.p,
                                                           in + offset(k, 1), avg[k]->temp.p);
            }
            averaging(true);
            for (int k = 0; k < ng; k++) {
                auto &w = *ws[k];
                avgTangentReturn<<<blocks(w.count), threads>>>(w.count, w.particles.p, w.fs.p,
                                                               avg[k]->cof.p, avg[k]->value.p,
                                                               result + offset(k, 1));
                if (hasS[k]) {
                    particleBulkTangent<<<blocks(w.count), threads>>>(
                        w.count, w.particles.p, w.fs.p, avg[k]->cof.p, w.sroot.p, in + offset(k, 0),
                        result + offset(k, 0), c, 0);
                    shearContribution(k, in + offset(k, 0), result + offset(k, 0));
                }
                bulkFinish<<<blocks(nf), threads>>>(nf, w.sroot.p, in + offset(k, 0),
                                                    result + offset(k, 0), dt);
                bulkFinish<<<blocks(nf), threads>>>(nf, w.lroot.p, in + offset(k, 1),
                                                    result + offset(k, 1), dt);
            }
        };
        delta.zero();
        solve.cr(dofs, action, res.p, delta.p, std::max(1e-12, .05 * target), false);
        mix(dofs, x.p, x.p, delta.p, 1, 1);
        mix(dofs, input.p, x.p, impulse.p, 1, -1);
        projectConstraints(input.p, x.p);
        mix(dofs, impulse.p, x.p, input.p, 1, -1);
    }
    double connectionError = 0;
    if (connect) {
        auto values = x.download(), masses = mass.download();
        for (int i = 0; i < nf; i++)
            if (connected[i])
                connectionError =
                    std::max(connectionError,
                             fabs(values[offset(0, 1) + i] / sqrt(masses[offset(0, 1) + i]) -
                                  values[offset(1, 1) + i] / sqrt(masses[offset(1, 1) + i])));
        if (connectionError > 1e-8)
            throw std::runtime_error("Integrated liquid connection velocity constraint failed");
    }
    loadVelocities(x.p);
    mixedSteps++;
    mixedRatioMax = std::max(mixedRatioMax, residual / target);
    mixedContactMax = std::max(mixedContactMax, contactMaximum);
    if (ng > 1) {
        pressure.zero();
        fv.zero();
        fm.zero();
        controlVolume.zero();
    }
    for (int k = 0; k < ng; k++) {
        auto &w = *ws[k];
        w.followupStress(dt, *avg[k]);
        w.finishMechanical(dt);
        w.check();
        if (ng > 1) {
            regionInsert<<<blocks(w.count), threads>>>(w.count, regionMaps[k]->p, w.next.p, next.p);
            mix(5, floorTotals.p, floorTotals.p, w.floorTotals.p, 1, 1);
            mix(6, objectTotals.p, objectTotals.p, w.objectTotals.p, 1, 1);
        }
    }
    std::ofstream log(diagnosticPrefix + ".mixed.jsonl", std::ios::app);
    log << std::setprecision(17) << "{\"time\":" << c.time << ",\"regions\":" << ng
        << ",\"wet_pairs\":" << wet << ",\"cross_phase_domain_contacts\":" << crossContacts
        << ",\"phase_contact_pairs\":" << pairs.size() << ",\"nonlinear_iterations\":" << iterations
        << ",\"residual\":" << residual << ",\"target\":" << target
        << ",\"contact_residual\":" << contactMaximum << ",\"projection_sweeps\":" << projectionMax
        << "}\n";
}
