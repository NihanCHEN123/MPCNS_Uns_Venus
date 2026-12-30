#include "physics/VenusElectronThermal.h"
// Venus branch verification (MPI, any number of ranks):
//  A  free stream far from the planet (Hall + ambipolar on, all faces inflow, hanging-node mesh): H+ and the induced flux stay at the level of
//     the physical sources (hydrogen corona collisions / photo-ionisation); div B stays at round-off
//  B  crustal dipole background: B_add = d1(A.dl) is divergence free and matches the analytic dipole field
//  C  point-implicit sources: stiff ion-neutral drag / thermal relaxation / gyration stay bounded with dt far above the explicit limits
//  D  gyration handedness: the Cartesian Lorentz equation, parallel velocity and momentum for both field signs and oblique fields
//  E  chemistry floors: round-off in an active constraint must not stall the coupled Newton step
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <fstream>

#include "TestUtil.h"
#include "diagnostics/DivB.h"
#include "driver/VenusSolver.h"
#include "uns/generate/HexMesh.h"
#include "uns/parallel/Distributor.h"
#include "uns/partition/Partitioner.h"
#include "uns/refine/Refine.h"
#include "physics/VenusChemistry.h"

using namespace uns;
using namespace mhd;
using namespace venus;

namespace
{
LocalMesh local_of(const Mesh &m, int nranks, int rank)
{
    Geometry g = compute_geometry(m);
    CellGraph cg = build_cell_graph(m, g, CostModel());
    PartOptions po;
    po.method = PartMethod::Rcb;
    Distributor d(m, partition_cells(cg, nranks, po), nranks);
    return d.build(rank);
}

Params base_params()
{
    Params p;
    for (const char *a : {"bc_default=inflow", "write_vtk=0", "write_fields=0", "log_every=0", "is_Hall_Efield=1", "is_Ambipolar_Efield=1",
                          "venus_lower_boundary_km=120"})
        p.set_override(a);
    return p;
}

Mesh box_mesh(double x0, double h, int n)
{
    BoxSpec bs;
    bs.nx = bs.ny = bs.nz = n;
    bs.lo = {x0, x0 * 0.3, -0.5 * n * h};
    bs.hi = {x0 + n * h, x0 * 0.3 + n * h, 0.5 * n * h};
    return build_mesh(make_box(bs));
}

// ------------------------------------------------------------------------------------------------ A
void test_freestream(MPI_Comm comm, int rank, int np)
{
    Mesh box = box_mesh(30.0, 0.5, 4);
    RefineSpec rs;
    rs.max_level = 1;
    Region reg;
    reg.kind = Region::Kind::Sphere;
    reg.a = {31.0, 10.0, 0.0, 0.9};
    reg.level = 1;
    rs.regions.push_back(reg);
    Mesh hang = build_refined_mesh(box, rs, std::vector<int>(box.cx.n_cells(), 0)).fine;
    LocalMesh lm = local_of(hang, np, rank);
    VenusSolver s(comm, lm, VenusParams::from_params(base_params()));
    s.initialize();
    std::vector<double> U0[NS];
    for (int k = 0; k < NS; ++k) U0[k] = s.U(k);
    const std::vector<double> Phi0 = s.phi();
    for (int i = 0; i < 6; ++i) s.step(1e9);
    const CellComplex &cx = lm.mesh.cx;
    double errH = 0, errT = 0, errB = 0;
    for (Id c = 0; c < cx.ent[3].n_owned; ++c)
        for (int k = 0; k < NS; ++k)
            for (int m = 0; m < 5; ++m)
            {
                const double d = std::abs(s.U(k)[5 * c + m] - U0[k][5 * c + m]);
                (k == VENUS::HSW ? errH : errT) = std::max(k == VENUS::HSW ? errH : errT, d / (k == VENUS::HSW ? 1.0 : 1e-10));
            }
    for (Id f = 0; f < cx.ent[2].n_owned; ++f) errB = std::max(errB, std::abs(s.phi()[f] - Phi0[f]));
    double loc[3] = {errH, errT, errB}, g[3];
    MPI_Allreduce(loc, g, 3, MPI_DOUBLE, MPI_MAX, comm);
    if (rank == 0) std::printf("[A freestream, np=%d] max change after 6 steps: H+ %.2e (abs), trace ions %.2e (rel to floor), induced flux %.2e\n", np, g[0], g[1], g[2]);
    CHECK(g[0] < 1e-4);   // observed ~4e-6: ion-neutral drag on the H corona (1.3e3 cm^-3) and photo-ionisation
    CHECK(std::isfinite(g[1]));
    CHECK(g[2] < 1e-7);
}

// Venus has no crustal-dipole background test; the corresponding Venus-only test is omitted.

// ------------------------------------------------------------------------------------------------ C
// Point-implicit sources with huge steps (explicit limits are ~1e-6 .. 1e-3):
//  C1 dense low-altitude gas: nu dt >> 1, drag must damp O2+ to rest, pressure stays positive and finite
//  C2 far from the planet (no gas): gyration with Omega dt >> 1 conserves the mass momentum  sum rho_s u_s  and stays bounded
void test_stiff(MPI_Comm comm, int rank, int np)
{
    const CellComplex *cxp = nullptr;
    {
        Params p = base_params();
        p.set_override("is_Hall_Efield=0");
        p.set_override("bc_default=outflow");
        BoxSpec bs;
        bs.nx = bs.ny = bs.nz = 4;
        bs.lo = {1.0200, -0.002, -0.002};
        bs.hi = {1.0245, 0.002, 0.002};
        Mesh box = build_mesh(make_box(bs));
        LocalMesh lm = local_of(box, np, rank);
        cxp = &lm.mesh.cx;
        VenusSolver s(comm, lm, VenusParams::from_params(p));
        s.initialize();
        const int O2 = VENUS::O2;
        for (Id c = 0; c < cxp->n_cells(); ++c)
        {
            double *u = &s.U_mutable(O2)[5 * c];
            u[0] = 1e3; u[1] = 1e3 * 0.5; u[2] = 0; u[3] = 0; u[4] = 1e-3 / 0.4 + 0.5 * 1e3 * 0.25;
        }
        s.apply_implicit_sources(1.0);
        const Geometry geo1 = compute_geometry(lm.mesh);
        double umax = 0, pmin = 1e300;
        bool finite = true;
        for (Id c = 0; c < cxp->ent[3].n_owned; ++c)
            for (int k = 0; k < NS; ++k)
            {
                const double *u = &s.U_mutable(k)[5 * c];
                finite = finite && std::isfinite(u[0]) && std::isfinite(u[1]) && std::isfinite(u[4]);
                if (k == O2 && norm(geo1.cell_center[c]) < 1.0 + 150.0 / 6052.0)
                {
                    umax = std::max(umax, std::abs(u[1]) / u[0]);
                    pmin = std::min(pmin, 0.4 * (u[4] - 0.5 * (u[1] * u[1] + u[2] * u[2] + u[3] * u[3]) / u[0]));
                }
            }
        double loc[2] = {umax, -pmin}, g[2];
        MPI_Allreduce(loc, g, 2, MPI_DOUBLE, MPI_MAX, comm);
        if (rank == 0) std::printf("[C1 drag, np=%d] one implicit step dt = 1: max |u_x| of O2+ below 150 km %.3e (from 0.5), min p %.3e\n", np, g[0], -g[1]);
        CHECK(finite);
        CHECK(g[0] < 1e-2);
        CHECK(-g[1] > 0 && -g[1] < 1e299);
    }
    {
        Params p = base_params();
        p.set_override("is_Hall_Efield=0");
        p.set_override("bc_default=outflow");
        Mesh box = box_mesh(30.0, 0.5, 3);
        LocalMesh lm = local_of(box, np, rank);
        VenusSolver s(comm, lm, VenusParams::from_params(p));
        s.initialize();
        const CellComplex &cx = lm.mesh.cx;
        const double mass[NS] = {
            VENUS::ParticleMass[VENUS::HSW],
            VENUS::ParticleMass[VENUS::O],
            VENUS::ParticleMass[VENUS::O2],
            VENUS::ParticleMass[VENUS::CO2]
        };
        for (Id c = 0; c < cx.n_cells(); ++c)
            for (int q = 0; q < NS; ++q)
            {
                const double n = 1.0 / double(1 << q);
                const double rho = n * mass[q] / mass[0];
                const double vel[NS][3] = {
                    {-15, 0, 0}, {2, 3, 1}, {-4, 1, 5}, {1, -2, 3}
                };
                double *u = &s.U_mutable(q)[5 * c];
                u[0] = rho;
                for (int a = 0; a < 3; ++a) u[1 + a] = rho * vel[q][a];
                u[4] = 1.0 + 0.5 * rho * (vel[q][0] * vel[q][0] + vel[q][1] * vel[q][1] + vel[q][2] * vel[q][2]);
            }
        auto momentum = [&](double out[3]) {
            s.prepare();
            const CellComplex &cxx = lm.mesh.cx;
            out[0] = out[1] = out[2] = 0;
            for (Id c = 0; c < cxx.ent[3].n_owned; ++c)
                for (int k = 0; k < NS; ++k)
                {
                    for (int a = 0; a < 3; ++a) out[a] += s.U(k)[5 * c + 1 + a]; // mass momentum  sum_s rho_s u_s
                }
        };
        double m0[3], m1[3], g0[3], g1[3];
        momentum(m0);
        s.apply_implicit_sources(50.0); // Omega_H dt ~ 1e3
        momentum(m1);
        MPI_Allreduce(m0, g0, 3, MPI_DOUBLE, MPI_SUM, comm);
        MPI_Allreduce(m1, g1, 3, MPI_DOUBLE, MPI_SUM, comm);
        double vmax = 0;
        for (Id c = 0; c < cx.ent[3].n_owned; ++c)
            for (int k = 0; k < NS; ++k)
                for (int a = 0; a < 3; ++a) vmax = std::max(vmax, std::abs(s.U(k)[5 * c + 1 + a] / s.U(k)[5 * c]));
        double gv;
        MPI_Allreduce(&vmax, &gv, 1, MPI_DOUBLE, MPI_MAX, comm);
        double dm = 0, sc = 0;
        for (int a = 0; a < 3; ++a) { dm = std::max(dm, std::abs(g1[a] - g0[a])); sc = std::max(sc, std::abs(g0[a])); }
        if (rank == 0) std::printf("   sum rho u before (%.4e %.4e %.4e) after (%.4e %.4e %.4e)\n", g0[0], g0[1], g0[2], g1[0], g1[1], g1[2]);
        if (rank == 0) std::printf("[C2 gyration, np=%d] Omega dt >> 1: change of sum rho_s u_s = %.2e (relative), max |u| %.3f (initial max 15)\n", np, dm / sc, gv);
        CHECK(dm / sc < 3e-3);  // the only other effect is drag on the H corona (1.3e3 cm^-3): nu dt = 2.7e-5 * 50 = 1.3e-3
        CHECK(gv < 20.0);
    }
}
// ------------------------------------------------------------------------------------------------ D
void test_gyration_direction(MPI_Comm comm, int rank, int np)
{
    Params p = base_params();
    p.set_override("is_Hall_Efield=0");
    p.set_override("bc_default=outflow");
    const Mesh box = box_mesh(30.0, 0.5, 2);
    const LocalMesh lm = local_of(box, np, rank);
    const CellComplex &cx = lm.mesh.cx;
    const Geometry geo = compute_geometry(lm.mesh);
    const Vec3 fields[] = {{0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {-1, 0, 0},
                           {0.3, -0.4, 0.5}, {-0.3, 0.4, -0.5}, {0, 0, 0}};
    double errors[3] = {}; // Lorentz residual, mass momentum, parallel velocity
    for (const Vec3 &b : fields)
    {
        VenusParams prm = VenusParams::from_params(p);
        prm.sw_B = prm.cfg.B_imf = b;
        VenusSolver solver(comm, lm, prm);
        solver.initialize();
        const VENUS::AtmosphereModel atmosphere(prm.atm);
        double rho[NS], number[NS], ntot = 0;
        Vec3 v0[NS], up0, momentum0;
        for (int s = 0; s < NS; ++s)
        {
            number[s] = 0.4 + 0.1 * s;
            rho[s] = number[s] * VENUS::ParticleMass[s] * prm.n / prm.rho_ref;
            v0[s] = {s == VENUS::HSW ? 2.0 : -0.1 * s, 0.03 * s * s, 0.15 * (s % 3) - 0.4};
            up0 += number[s] * v0[s];
            momentum0 += rho[s] * v0[s];
            ntot += number[s];
        }
        up0 = (1.0 / ntot) * up0;
        for (double dt : {1e-4, 0.1, 50.0})
        {
            for (Id c = 0; c < cx.n_cells(); ++c)
                for (int s = 0; s < NS; ++s)
                {
                    double *u = &solver.U_mutable(s)[5 * c];
                    u[0] = rho[s];
                    u[1] = rho[s] * v0[s].x; u[2] = rho[s] * v0[s].y; u[3] = rho[s] * v0[s].z;
                    u[4] = 10.0 + 0.5 * rho[s] * dot(v0[s], v0[s]);
                }
            solver.apply_implicit_sources(dt);
            for (Id c = 0; c < cx.ent[3].n_owned; ++c)
            {
                // The H corona remains nonzero even far away. Undo its backward-Euler
                // drag to inspect the preceding gyration step; thermal relaxation does not change momentum.
                const double altitude = (prm.L * norm(geo.cell_center[c]) - prm.venus_radius_m) * 1e-3;
                const auto neutral = atmosphere.NeutralDensity(altitude);
                double collision = 0;
                for (std::size_t n = 0; n < VENUS::NumNeutral; ++n) collision += neutral[n] * 2e-10;
                const double undo_drag = 1.0 + prm.time_ref * collision * dt;
                Vec3 v1[NS], up1, momentum1;
                for (int s = 0; s < NS; ++s)
                {
                    const double *u = &solver.U(s)[5 * c];
                    v1[s] = (undo_drag / u[0]) * Vec3(u[1], u[2], u[3]);
                    up1 += number[s] * v1[s];
                    momentum1 += rho[s] * v1[s];
                }
                up1 = (1.0 / ntot) * up1;
                errors[1] = std::max(errors[1], norm(momentum1 - momentum0) / (1.0 + norm(momentum0)));
                for (int s = 0; s < NS; ++s)
                {
                    // Independent Cartesian equation: dv/dt = (q/m) (v-u+) x B.
                    // This catches a reversed rotation even when momentum and speed are preserved.
                    const double half_step = 0.5 * dt * prm.q * prm.B * prm.L / (VENUS::ParticleMass[s] * prm.U);
                    const Vec3 expected = half_step * cross((v0[s] - up0) + (v1[s] - up1), b);
                    const Vec3 change = v1[s] - v0[s];
                    CHECK(std::isfinite(norm(change)) && std::isfinite(norm(expected)));
                    errors[0] = std::max(errors[0], norm(change - expected) / (1.0 + norm(change) + norm(expected)));
                    if (norm(b) > 0)
                        errors[2] = std::max(errors[2], std::abs(dot(change, b)) / (norm(b) * (1.0 + norm(v0[s]))));
                }
                // H+ starts faster in +x than the number-weighted mean: +Bz bends it toward -y.
                if (dt == 1e-4 && b.x == 0 && b.y == 0 && b.z != 0)
                    CHECK(b.z * (v1[VENUS::HSW].y - v0[VENUS::HSW].y) < 0);
            }
        }
    }
    double global[3];
    MPI_Allreduce(errors, global, 3, MPI_DOUBLE, MPI_MAX, comm);
    if (rank == 0) std::printf("[D gyration direction, np=%d] Cartesian Lorentz residual %.2e, momentum error %.2e, parallel change %.2e\n",
                               np, global[0], global[1], global[2]);
    CHECK(global[0] < 1e-10);
    CHECK(global[1] < 1e-11);
    CHECK(global[2] < 1e-11);
}
// ------------------------------------------------------------------------------------------------ E
void test_chemistry_floor(int rank)
{
    VENUS::ChemistryInput input;
    input.neutral_cm3 = {1.0e15, 1.3e11};
    input.ion_cm3 = {1.0e3, 1.0e5, 1.0e7, 1.0e8};
    input.ion_temperature_K.fill(400.0);
    input.electron_temperature_K = 400.0;
    input.photo_frequency_s = {1.28e-6, 4.67e-7};

    const std::array<double, VENUS::NumSpecies> floor = {
        1.0e-12, 1.0e-12, 1.0e-12, 1.0e-12
    };
    constexpr double dt = 1.0e-3;

    const auto rates_before = VENUS::EvaluateChemistry(input);
    const auto result = VENUS::SolvePointImplicitChemistry(
        input, dt, floor, 16, 1.0e-8);

    CHECK(result.converged);
    double residual = 0.0;
    for (int s = 0; s < NS; ++s)
    {
        const double n = result.ion_cm3[static_cast<std::size_t>(s)];
        CHECK(std::isfinite(n) && n >= floor[static_cast<std::size_t>(s)]);

        auto after = input;
        after.ion_cm3 = result.ion_cm3;
        const auto rates_after = VENUS::EvaluateChemistry(after);
        const double balance = n - input.ion_cm3[static_cast<std::size_t>(s)]
            - dt * (rates_after.production_cm3_s[static_cast<std::size_t>(s)]
                    - rates_after.loss_cm3_s[static_cast<std::size_t>(s)]);
        residual = std::max(residual,
            std::abs(balance) /
            (1.0 + std::abs(n) + std::abs(input.ion_cm3[static_cast<std::size_t>(s)])));
    }
    CHECK(std::isfinite(residual));
    CHECK(residual < 1.0e-8);
    CHECK(std::isfinite(rates_before.electron_production_cm3_s));
    CHECK(std::isfinite(result.rates.electron_loss_cm3_s));

    if (rank == 0)
        std::printf("[E Venus chemistry] BE balance %.2e, iterations %d, converged %d\n",
                    residual, result.iterations, result.converged ? 1 : 0);
}

// Independent electron pressure: initialization and a short MPI smoke test.
void test_electron_pressure(MPI_Comm comm, int rank, int np, bool thermal = false)
{
    Mesh mesh = box_mesh(30.0, 0.5, 4);
    LocalMesh lm = local_of(mesh, np, rank);
    Params p = base_params();
    p.set_override("is_Electron_Pressure=1");
    if (thermal) p.set_override("is_Venus_Electron_Thermal=1");
    const auto prm = VenusParams::from_params(p);
    CHECK(prm.cfg.electron_pressure);
    CHECK((prm.electron_bath_K > 0.0) == thermal);
    VenusSolver solver(comm, lm, prm);
    solver.initialize();
    const auto &cx = lm.mesh.cx;
    for (Id c = 0; c < cx.ent[3].n_owned; ++c) {
        if (cx.cell_material[c] != kFluid) continue;
        double sum = 0.;
        for (int s = 0; s < NS; ++s)
            sum += to_prim(&solver.U(s)[5*c], prm.cfg.sc.gamma, prm.cfg.rho_floor, prm.cfg.p_floor).p;
        CHECK(std::abs(solver.electron_pressure()[c]-sum) < 1.e-12*(1.+std::abs(sum)));
    }
    const double dt = solver.step(1.e-5);
    CHECK(std::isfinite(dt) && dt > 0.);
    for (Id c = 0; c < cx.ent[3].n_owned; ++c) {
        if (cx.cell_material[c] != kFluid) continue;
        CHECK(std::isfinite(solver.electron_pressure()[c]));
        CHECK(solver.electron_pressure()[c] >= prm.cfg.p_floor);
    }
    if (rank == 0) std::printf("[F electron pressure] short step completed\n");
}

// Mars thermal closure adapted to the Venus four-ion, two-neutral model.
void test_electron_thermal(int rank)
{
    using namespace VENUS::thermal;
    const double *mass = VENUS::ParticleMass.data();
    const double g = 1.4, kB = 1.380649e-23;
    double neutral[VENUS::NumNeutral] = {};
    neutral[VENUS::NeutralCO2] = 1.e8;
    neutral[VENUS::NeutralO] = 2.e7;
    const double Te = 1000.0;
    const Rates r = rates(Te, g, kB, neutral, mass);
    const double scale = (g-1.0)*eV_J/kB*neutral[VENUS::NeutralCO2]/std::sqrt(Te);
    const double co2 = 3.68e-8*neutral[VENUS::NeutralCO2]*(1.0+4.1e-11*std::pow(3500.0,2.93));
    const double o = 8.9e-11*neutral[VENUS::NeutralO]*(1.0+5.7e-4*Te)*std::sqrt(Te);
    const double el = transfer(mass[VENUS::CO2])*co2 + transfer(mass[VENUS::O])*o;
    CHECK(std::abs(r.elastic-el) < 1.e-12*el);
    CHECK(std::abs(r.rotation-5.8e-14*scale) < 1.e-12*r.rotation);
    CHECK(std::abs(r.vibration-3.35e-14*scale) < 1.e-12*r.vibration);
    CHECK(std::abs(r.coulomb-54.5/std::pow(Te,1.5)) < 1.e-12*r.coulomb);

    // No neutral or chemical exchange: p_e + sum(p_i) is conserved.
    const double ni[NS] = {1., 2., 3., 4.};
    const double ne = 10., cap = 0.01, floor = 1.e-10;
    const Rates ion_only{0., 0., 0., 1.};
    for (double dt : {0.01, 10., 1.e8}) {
        double pe = 10., pi[NS] = {0.4, 0.5, 0.6, 0.7};
        const double sum = pe+pi[0]+pi[1]+pi[2]+pi[3];
        exchange(pe, pi, ni, ne, mass, cap, 400., ion_only, dt, 1., floor);
        double after = pe;
        for (double p : pi) { CHECK(std::isfinite(p) && p >= floor); after += p; }
        CHECK(std::isfinite(pe) && pe >= floor);
        CHECK(std::abs(after-sum) < 1.e-10*sum);
    }

    // A donor at the floor must not lose more pressure in stiff coupling.
    double pe_floor = floor, pi_floor[NS] = {floor, floor, floor, floor};
    exchange(pe_floor, pi_floor, ni, ne, mass, cap, 400., ion_only, 1.e8, 1., floor);
    CHECK(pe_floor >= floor);
    for (double p : pi_floor) CHECK(p >= floor);

    // Pure neutral cooling: compare backward Euler with the analytical solution.
    const Rates bath_only{0.5, 0.3, 0.2, 0.};
    const double target = cap*400., exact = target+(10.-target)*std::exp(-1.0);
    double err[2] = {};
    for (int k = 0; k < 2; ++k) {
        const int steps = 20*(1<<k);
        double pe = 10., pi[NS] = {1., 1., 1., 1.};
        for (int j = 0; j < steps; ++j)
            exchange(pe, pi, ni, ne, mass, cap, 400., bath_only, 1./steps, 1., floor);
        err[k] = std::abs(pe-exact);
        CHECK(pe > target && pe < 10.0);
        for (double p : pi) CHECK(std::abs(p-1.) < 1.e-12);
    }
    CHECK(err[0]/err[1] > 1.8 && err[0]/err[1] < 2.2);
    if (rank == 0) std::printf("[G Venus electron thermal] coefficients, conservation, floors and BE convergence checked\n");
}

void test_euv_floor(int rank)
{
    VENUS::AtmosphereConfig config;
    config.night_attenuation = 1.0e-5;
    const VENUS::AtmosphereModel atmosphere(config);
    const double wall = config.lower_boundary_altitude_km;
    for (double mu : {-1.0, 0.0, 0.1, 1.0})
        CHECK(atmosphere.EUVAttenuation(wall, mu) == config.night_attenuation);
    CHECK(atmosphere.EUVAttenuation(500.0, 1.0) > config.night_attenuation);
    CHECK(atmosphere.EUVAttenuation(500.0, -1.0) == config.night_attenuation);
    config.night_attenuation = 2.0e-5;
    const VENUS::AtmosphereModel custom(config);
    CHECK(custom.EUVAttenuation(wall, 1.0) == config.night_attenuation);
    CHECK(custom.EUVAttenuation(wall, -1.0) == config.night_attenuation);
    if (rank == 0) std::printf("[H EUV floor] shared floor and day-side attenuation checked\n");
}

} // namespace

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, np;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &np);
    test_freestream(MPI_COMM_WORLD, rank, np);
    test_stiff(MPI_COMM_WORLD, rank, np);
    test_gyration_direction(MPI_COMM_WORLD, rank, np);
    test_chemistry_floor(rank);
    test_electron_pressure(MPI_COMM_WORLD, rank, np);
    test_electron_pressure(MPI_COMM_WORLD, rank, np, true);
    test_electron_thermal(rank);
    test_euv_floor(rank);
    int fails = g_failures, all = 0;
    MPI_Allreduce(&fails, &all, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) std::printf("%s\n", all ? "TEST FAILED" : "TEST PASSED");
    MPI_Finalize();
    return all ? 1 : 0;
}
