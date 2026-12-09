#include "mpm_core.cuh"
#include "checkpoint.cuh"
#include <cstdlib>

// Run outline: read and validate input, configure the solver, advance time, then write diagnostics.
int main(int argc, char **argv) {
    try {
        // Restore checkpoint arguments before parsing the simulation input.
        checkpoint::init(argc, argv);
        int devices = 0;
        CHECK(cudaGetDeviceCount(&devices));
        if (devices == 0)
            throw std::runtime_error("CUDA GPU required; no CPU fallback");
        CHECK(cudaSetDevice(0));
        cudaDeviceProp prop;
        CHECK(cudaGetDeviceProperties(&prop, 0));
        std::cout << "MPM | device " << prop.name << std::endl;
        if (argc == 2 && std::string(argv[1]) == "--device")
            return 0;
        if (argc < 6 || argc > 11)
            throw std::runtime_error(
                "Usage: capstone_mpm input.txt output_prefix steps dt stride [coupled|mechanics|heat] [free-slip|sticky] [progress_offset total_steps switch_step]");
        {
            std::ifstream probe(argv[1]);
            std::string format;
            probe >> format;
            if (format == "MPM3")
                throw std::runtime_error("Multi-material input is not supported in capstone3");
        }
        std::ifstream in(argv[1]);
        std::string magic;
        int count;
        Params c;
        in >> magic >> count >> c.n >> c.tn >> c.floor >> c.mu >> c.bulk >> c.viscosity >>
            c.thetaC >> c.thetaS >> c.cp >> c.tm >> c.latent >> c.k >> c.beta >> c.plate >>
            c.ambient;
        for (int j = 0; j < 3; j++)
            in >> c.gravity[j];
        if ((magic != "MPM1" && magic != "MPM2" && magic != "MPM4") || count < 1 ||
            count > 10000000 || c.n < 8 || c.n > 256 || c.tn < 8 || c.tn > 256)
            throw std::runtime_error("Invalid input header");
        if (!(c.mu > 0 && c.bulk >= 0 && c.viscosity >= 0 && c.cp > 0 && c.tm > 0 && c.latent > 0 &&
              c.k >= 0 && c.thetaC >= 0 && c.thetaC < 1 && c.thetaS >= 0 && c.beta == 1))
            throw std::runtime_error(
                "Invalid parameters; this port preserves the active conservative FLIP beta=1 method");
        if (magic == "MPM2" || magic == "MPM4") {
            in >> c.transfer[0] >> c.transfer[1] >> c.picFraction[0] >> c.picFraction[1];
            for (int phase = 0; phase < 2; phase++)
                if ((c.transfer[phase] != 0 && c.transfer[phase] != 1) ||
                    !std::isfinite(c.picFraction[phase]) || c.picFraction[phase] < 0 ||
                    c.picFraction[phase] > 1)
                    throw std::runtime_error("Invalid transfer settings");
        }
        if (magic == "MPM4") {
            c.phaseDensity = true;
            in >> c.rhoSolid >> c.rhoLiquid;
            if (!in || !std::isfinite(c.rhoSolid) || !std::isfinite(c.rhoLiquid) ||
                c.rhoSolid <= 0 || c.rhoLiquid <= 0)
                throw std::runtime_error("Invalid phase densities");
        }
        // Read particle state in the order defined by the MPM input format.
        std::vector<Particle> initial(count);
        for (auto &a : initial) {
            for (double &x : a.x.a)
                in >> x;
            for (double &v : a.v.a)
                in >> v;
            in >> a.mass >> a.volume;
            for (double &f : a.f.a)
                in >> f;
            for (double &f : a.fp.a)
                in >> f;
            in >> a.enthalpy >> a.phase;
            if (magic == "MPM2" || magic == "MPM4")
                for (double &v : a.affine.a)
                    in >> v;
            if (!(a.mass > 0 && a.volume > 0 && (a.phase == 0 || a.phase == 1)))
                throw std::runtime_error("Invalid particle");
        }
        if (!in)
            throw std::runtime_error("Truncated input");
        if (c.phaseDensity)
            for (const auto &a : initial) {
                double expected = equilibriumVolume(a.mass, a.enthalpy, c);
                if (!std::isfinite(a.enthalpy) || !std::isfinite(a.volume) ||
                    fabs(a.volume - expected) > 1e-10 * expected)
                    throw std::runtime_error(
                        "MPM4 particle equilibrium volume disagrees with mass/enthalpy/densities");
            }
        // Optional mechanical geometry appended to the legacy particle input.
        std::vector<objects::Object> geometry;
        std::string marker;
        if (in >> marker) {
            if (marker != "OBJECTS1" || !(in >> c.objectCount) || c.objectCount < 0 ||
                c.objectCount > objects::capacity)
                throw std::runtime_error("Invalid OBJECTS1 header");
            geometry.resize(c.objectCount);
            for (auto &o : geometry) {
                in >> o.kind >> o.sticky;
                for (double &x : o.center.x)
                    in >> x;
                for (double &x : o.size.x)
                    in >> x;
                for (double &x : o.normal.x)
                    in >> x;
                double removal;
                in >> removal;
                if (!in || removal < 1e30 || !std::isfinite(removal))
                    throw std::runtime_error("Only permanent static objects are supported");
                if (!in || o.kind < 0 || o.kind > 3 || (o.sticky != 0 && o.sticky != 1))
                    throw std::runtime_error("Invalid object record");
                for (int j = 0; j < 3; j++)
                    if (!std::isfinite(o.center[j]) || !std::isfinite(o.size[j]) ||
                        !std::isfinite(o.normal[j]))
                        throw std::runtime_error("Nonfinite object geometry");
                if (o.kind == 0 && fabs(objects::length(o.normal) - 1) > 1e-10)
                    throw std::runtime_error("Plane normal must be unit length");
                if ((o.kind > 0 && o.size[0] <= 0) ||
                    (o.kind == 1 && (o.size[1] <= 0 || o.size[2] <= 0)) ||
                    (o.kind == 3 && o.size[1] <= 0))
                    throw std::runtime_error("Object dimensions must be positive");
            }
            std::string extra;
            if (in >> extra)
                throw std::runtime_error("Unexpected data after objects");
            if (!geometry.empty())
                CHECK(cudaMemcpyToSymbol(sceneObjects, geometry.data(),
                                         geometry.size() * sizeof(objects::Object)));
        }
        c.time = argc > 8 ? std::stoi(argv[8]) * std::stod(argv[4]) : 0;
        for (const auto &a : initial)
            for (const auto &o : geometry)
                if (objects::distance(o, objects::Vec{{a.x[0], a.x[1], a.x[2]}}, c.time).value <
                    footprintRadius(a, c) - 1e-10)
                    throw std::runtime_error("Initial particle footprint penetrates an object");

        const std::string contact = argc > 7 ? argv[7] : "free-slip";
        if (contact != "free-slip" && contact != "sticky")
            throw std::runtime_error("Floor contact must be free-slip or sticky");
        c.stickyFloor = contact == "sticky";
        int steps = std::stoi(argv[3]), stride = std::stoi(argv[5]);
        double dt = std::stod(argv[4]);
        if (steps < 1 || stride < 1 || !std::isfinite(dt) || dt <= 0)
            throw std::runtime_error("Invalid run controls");
        std::string mode = argc > 6 ? argv[6] : "coupled";
        if (mode != "coupled" && mode != "heat" && mode != "mechanics")
            throw std::runtime_error("Invalid mode");
        for (auto a : initial) {
            for (double v : a.affine.a)
                if (!std::isfinite(v))
                    throw std::runtime_error("Nonfinite affine velocity");
            for (double x : a.x.a)
                if (!std::isfinite(x))
                    throw std::runtime_error("Nonfinite position");
            for (double v : a.v.a)
                if (!std::isfinite(v))
                    throw std::runtime_error("Nonfinite velocity");
            for (double f : a.f.a)
                if (!std::isfinite(f))
                    throw std::runtime_error("Nonfinite elastic state");
            for (double f : a.fp.a)
                if (!std::isfinite(f))
                    throw std::runtime_error("Nonfinite plastic state");
            if (!std::isfinite(a.enthalpy) || a.enthalpy < -c.cp * c.tm || det(a.f) <= 1e-6 ||
                det(a.fp) <= 1e-6 || !std::isfinite(a.mass) || !std::isfinite(a.volume))
                throw std::runtime_error("Invalid initial state");
        }
        std::string prefix = argv[2];
        if (!checkpoint::resuming &&
            (std::ifstream(prefix + ".bin") || std::ifstream(prefix + ".json")))
            throw std::runtime_error("Output already exists; use a new prefix");
        // Phase is fixed in mechanics mode. Coupled/mixed scenes retain the fluid
        // boundary solve; do not switch their pressure domain during a phase change.
        c.materialGridContact =
            mode == "mechanics" && std::all_of(initial.begin(), initial.end(),
                                               [](const Particle &p) { return p.phase == 0; });
        c.solidWallContact = c.materialGridContact && !c.stickyFloor &&
                             std::all_of(geometry.begin(), geometry.end(),
                                         [](const objects::Object &o) { return !o.sticky; });
        c.incompressibleWater = std::getenv("CAPSTONE_WATER_MODE") &&
                                std::string(std::getenv("CAPSTONE_WATER_MODE")) == "incompressible";
        // Isolated experiment: no new input format, opt-in via recorded environment.
        if (const char *xi = std::getenv("CAPSTONE_COURSE_XI")) {
            c.coursePlasticity = true;
            c.hardeningXi = std::stod(xi);
            if (!std::isfinite(c.hardeningXi) || c.hardeningXi < 0)
                throw std::runtime_error("Invalid course hardening xi");
            if (mode != "mechanics" || std::any_of(initial.begin(), initial.end(),
                                                   [](const Particle &p) { return p.phase != 0; }))
                throw std::runtime_error("Course prototype supports solid-only mechanics tests");
            if (checkpoint::resuming)
                throw std::runtime_error("Course prototype resume is not tested; use a fresh run");
        }
        if (const char *mode = std::getenv("CAPSTONE_TOTAL_BULK")) {
            if (std::string(mode) != "1" || !c.coursePlasticity)
                throw std::runtime_error(
                    "Hybrid total bulk requires CAPSTONE_TOTAL_BULK=1 and course solid-only mode");
            c.hybridTotalBulk = true;
        }
        if (const char *threshold = std::getenv("CAPSTONE_BRITTLE_STRAIN")) {
            c.brittleStretch = std::stod(threshold);
            if (!c.hybridTotalBulk || !(c.brittleStretch > 0 && c.brittleStretch < 1))
                throw std::runtime_error(
                    "Brittle prototype requires hybrid solid-only mode and strain in (0,1)");
            for (auto &p : initial)
                if (fabs(det(p.fp) - 1) > 1e-12)
                    throw std::runtime_error(
                        "Brittle prototype starts with undeformed plastic history");
            c.brittleFragments = true;
        }
        // Allocate solver state and restore saved buffers when resuming.
        Solver solver(c, initial);
        solver.diagnosticPrefix = prefix;
        if (checkpoint::resuming) {
            checkpoint::solver(checkpoint::restored, solver);
            if (c.phaseDensity) {
                uint64_t size, hash;
                checkpoint::get(checkpoint::restored, size);
                checkpoint::get(checkpoint::restored, hash);
                if (std::filesystem::file_size(prefix + ".phase.bin") != size ||
                    checkpoint::hashFile(prefix + ".phase.bin") != hash)
                    throw std::runtime_error("Phase-volume output changed since checkpoint");
            }
            checkpoint::finishRestore();
        }
        std::ofstream phaseOut;
        if (c.phaseDensity) {
            if (!checkpoint::resuming && std::ifstream(prefix + ".phase.bin"))
                throw std::runtime_error("Phase output already exists");
            phaseOut.open(prefix + ".phase.bin",
                          std::ios::binary |
                              (checkpoint::resuming ? std::ios::app : std::ios::trunc));
            if (!phaseOut)
                throw std::runtime_error("Cannot create phase-volume output");
        }
        auto phaseSnapshot = [&](const std::vector<Particle> &state) {
            if (c.phaseDensity)
                for (const auto &a : state) {
                    double row[4] = {a.mass, a.volume, physicalVolume(a),
                                     liquidFraction(a.enthalpy, c)};
                    phaseOut.write(reinterpret_cast<char *>(row), sizeof(row));
                }
            if (c.phaseDensity && !phaseOut)
                throw std::runtime_error("Phase-volume write failed");
        };
        std::ofstream out(prefix + ".bin",
                          std::ios::binary |
                              (checkpoint::resuming ? std::ios::app : std::ios::trunc));
        if (!out)
            throw std::runtime_error("Cannot create output");
        if (!checkpoint::resuming) {
            snapshot(out, initial);
            phaseSnapshot(initial);
            out.flush();
            phaseOut.flush();
        }
        size_t freeBytes, totalBytes;
        CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
        const int offset = argc > 8 ? std::stoi(argv[8]) : 0,
                  total = argc > 9 ? std::stoi(argv[9]) : steps,
                  switchStep = argc > 10 ? std::stoi(argv[10]) : steps;
        if (offset < 0 || total < offset + steps || switchStep < 0 || switchStep > total)
            throw std::runtime_error("Invalid progress controls");
        const char *stage =
            mode == "mechanics" ? "flow" : (offset >= switchStep ? "cooling" : "heating");
        sceneio::progress("MPM", stage, offset + checkpoint::savedStep, total,
                          (offset + checkpoint::savedStep) * dt, total * dt);
        auto runStarted = std::chrono::steady_clock::now();
        // Advance one time step at a time; write frames at the requested stride.
        for (int i = checkpoint::savedStep + 1; i <= steps; i++) {
            solver.step(dt, mode != "heat", mode != "mechanics");
            {
                std::ofstream perf(prefix + ".performance.jsonl", std::ios::app);
                perf << std::setprecision(17) << "{\"completed_time\":" << i * dt
                     << ",\"wall_seconds\":"
                     << std::chrono::duration<double>(std::chrono::steady_clock::now() - runStarted)
                            .count()
                     << "}\n";
            }
            if (i % stride == 0 || i == steps) {
                auto state = solver.particles.download();
                snapshot(out, state);
                phaseSnapshot(state);
                out.flush();
                phaseOut.flush();
            }
            if (i % 100 == 0 || i == steps)
                sceneio::progress("MPM", stage, offset + i, total, (offset + i) * dt, total * dt);
            if (checkpoint::requested && i < steps) {
                checkpoint::save(out, i, [&](std::ostream &state) {
                    checkpoint::solver(state, solver);
                    if (c.phaseDensity) {
                        phaseOut.flush();
                        checkpoint::put(
                            state, uint64_t(std::filesystem::file_size(prefix + ".phase.bin")));
                        checkpoint::put(state, checkpoint::hashFile(prefix + ".phase.bin"));
                    }
                });
                return 77;
            }
        }
        out.close();
        if (c.phaseDensity)
            phaseOut.close();
        auto save = [&](const char *suffix, const Buffer<double> &b) {
            auto v = b.download();
            std::ofstream f(prefix + suffix, std::ios::binary);
            f.write(reinterpret_cast<char *>(v.data()), v.size() * sizeof(double));
        };
        if (mode != "heat") {
            save(".pressure.bin", solver.pressure);
            save(".face_velocity.bin", solver.fv);
            save(".face_mass.bin", solver.fm);
            save(".face_control_volume.bin", solver.controlVolume);
        }
        if (mode != "mechanics")
            save(".heat_delta.bin", solver.delta);
        // Final affine field is required for exact stage/restart handoff. Keep the
        // established 26-value visualization snapshots backward compatible.
        {
            std::ofstream affineOut(prefix + ".affine.bin", std::ios::binary);
            for (const auto &a : solver.particles.download())
                affineOut.write(reinterpret_cast<const char *>(a.affine.a), 9 * sizeof(double));
            if (!affineOut)
                throw std::runtime_error("Affine checkpoint write failed");
        }
        int runtimeVersion, driverVersion;
        CHECK(cudaRuntimeGetVersion(&runtimeVersion));
        CHECK(cudaDriverGetVersion(&driverVersion));
        auto heat = solver.heatTotals.download();
        auto floor = solver.floorTotals.download();
        auto objects = solver.objectTotals.download();
        double initialMass = 0, finalMass = 0;
        for (const auto &a : initial)
            initialMass += a.mass;
        auto finalParticles = solver.particles.download();
        for (int i = 0; i < count; i++) {
            finalMass += finalParticles[i].mass;
            if (finalParticles[i].mass != initial[i].mass)
                throw std::runtime_error("Particle mass changed");
        }
        double referenceVolume = 0, materialVolume = 0, liquidVolume = 0;
        for (const auto &a : finalParticles) {
            referenceVolume += a.volume;
            double volume = a.volume * det(a.f) * det(a.fp);
            materialVolume += volume;
            if (a.phase)
                liquidVolume += volume;
        }
        // Record final diagnostics and the numerical options used by this run.
        std::ofstream report(prefix + ".json");
        report
            << std::setprecision(17) << "{\n\"backend\":\"CUDA FP64\",\"device\":\"" << prop.name
            << "\",\"runtime_version\":" << runtimeVersion
            << ",\"driver_version\":" << driverVersion << ",\"particles\":" << count
            << ",\"steps\":" << steps << ",\"dt\":" << dt << ",\"stride\":" << stride
            << ",\"floor_contact\":\"" << contact << "\""
            << ",\"floor_model\":\"isotropic_sample_radius_particle_impact\",\"floor_radius_scale\":0.5"
            << ",\"floor_impulse_x\":" << floor[0] << ",\"floor_impulse_y\":" << floor[1]
            << ",\"floor_impulse_z\":" << floor[2]
            << ",\"floor_impact_kinetic_loss_J\":" << floor[3]
            << ",\"floor_impact_count\":" << floor[4] << ",\"object_count\":" << c.objectCount
            << ",\"object_contact_model\":\"static_sweeps\""
            << ",\"object_impulse_x\":" << objects[0] << ",\"object_impulse_y\":" << objects[1]
            << ",\"object_impulse_z\":" << objects[2]
            << ",\"object_impact_kinetic_loss_J\":" << objects[3]
            << ",\"object_impact_count\":" << objects[4]
            << ",\"object_prescribed_work_J\":" << objects[5]
            << ",\"object_loss_frame\":\"surface_relative\""
            << ",\"wall_seconds\":" << solver.wallSeconds
            << ",\"device_timeline_ms\":" << solver.gpuMs
            << ",\"device_free_bytes_after_allocation\":" << freeBytes
            << ",\"boundary_heat_J\":" << heat[0] << ",\"grid_heat_change_J\":" << heat[1]
            << ",\"particle_heat_change_J\":" << heat[2]
            << ",\"transfer_residual_J\":" << heat[2] - heat[1]
            << ",\"grid_energy_residual_J\":" << heat[1] - heat[0]
            << ",\"pressure_residual\":" << solver.pressureInfo.residual
            << ",\"pressure_target\":" << solver.pressureInfo.target
            << ",\"pressure_iterations\":" << solver.pressureInfo.iterations
            << ",\"shear_residual\":" << solver.shearInfo.residual
            << ",\"shear_target\":" << solver.shearInfo.target
            << ",\"shear_iterations\":" << solver.shearInfo.iterations
            << ",\"phase_contact_residual\":" << solver.contactError
            << ",\"phase_contact_iterations\":" << solver.contactIterations
            << ",\"phase_contact_refinements\":" << solver.contactRefinements
            << ",\"pressure_boundary\":\""
            << (c.solidWallContact
                    ? "solid_material_grid_unilateral_contact"
                    : (c.materialGridContact ? "solid_material_grid_unilateral_particle_contact"
                                             : "static_voxel_mac_energy_bounded_ghosts"))
            << "\",\"pressure_density\":\"cubic_integrated_interior_control_volume\""
            << ",\"reference_material_volume_m3\":" << referenceVolume
            << ",\"material_volume_m3\":" << materialVolume
            << ",\"liquid_material_volume_m3\":" << liquidVolume
            << ",\"solid_wall_max_kkt_residual\":" << solver.wallResidualMax
            << ",\"solid_wall_max_iterations\":" << solver.wallIterations
            << ",\"phase_velocity_fields\":2,\"transfer_solid\":\""
            << (c.transfer[0] == 0 ? "apic" : "picflip") << "\",\"transfer_liquid\":\"" << "asflip"
            << "\""
            << ",\"pic_fraction_solid\":" << c.picFraction[0]
            << ",\"input_pic_fraction_liquid_unused\":" << c.picFraction[1]
            << ",\"advection\":\"asflip_beta_gated_particle_correction\",\"liquid_expansion_reset\":true,\"asflip_alpha\":0.97,\"water_pressure_model\":\"averaged_compression_only\",\"affine_checkpoint\":\"row_major_C_9_fp64\""
            << ",\"phase_density\":" << (c.phaseDensity ? "true" : "false")
            << ",\"rho_solid_kg_m3\":" << c.rhoSolid << ",\"rho_liquid_kg_m3\":" << c.rhoLiquid
            << ",\"initial_mass_kg\":" << initialMass << ",\"final_mass_kg\":" << finalMass
            << ",\"particle_mass_unchanged\":true"
            << ",\"integrated_mixed_steps\":" << solver.mixedSteps
            << ",\"integrated_mixed_residual_ratio_max\":" << solver.mixedRatioMax
            << ",\"integrated_contact_residual_max\":" << solver.mixedContactMax
            << ",\"variational_incompressible_water\":"
            << (c.incompressibleWater ? "true" : "false")
            << ",\"coupled_iterations\":" << solver.coupledIterations
            << ",\"coupled_residual\":" << solver.coupledResidual
            << ",\"thermal_residual\":" << solver.heatInfo.residual
            << ",\"thermal_target\":" << solver.heatInfo.target
            << ",\"separated_region_transfer\":true,\"local_connected_liquid\":true,\"region_subcells_per_axis\":4"
            << ",\"final_region_count\":" << solver.regionCount
            << ",\"max_region_count\":" << solver.maxRegionCount
            << ",\"split_steps\":" << solver.splitSteps << ",\"single_grid_diagnostics_available\":"
            << (solver.regionCount == 1 ? "true" : "false")
            << ",\"thermal_iterations\":" << solver.heatInfo.iterations << "\n}\n";
        report.close();
        if (!report)
            throw std::runtime_error("Final report write failed");
        checkpoint::finished();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
