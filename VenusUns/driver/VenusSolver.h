#pragma once

// Venus branch of MPCNS_Uns:
// Four-ion Hall-MHD model:
// H_SW+, O+, O2+, CO2+.
//
// H_SW+ remains at species index 0.
// Planetary H+ is excluded in the current model.
//
// Numerical framework:
//   fluid      one five-equation Euler fluid per ion
//   sources    electromagnetic forces, gravity and ion-neutral interactions
//   chemistry  Venus-specific photochemical source terms
//   induction  ideal UCT + ambipolar + semi-implicit Hall
//   boundaries inner wall and outer solar-wind farfield
//   time       forward Euler, CFL-controlled

#include <mpi.h>

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

#include "config/Config.h"
#include "boundary/BoundaryInfo.h"
#include "fluid/FluxRHS.h"
#include "fluid/Reconstruction.h"
#include "induction/EdgeEMF.h"
#include "induction/IdealEMF.h"
#include "induction/ImplicitInduction.h"
#include "physics/ElectronPressure.h"
#include "physics/VenusSpecies.h"
#include "physics/VenusAtmosphereModel.h"
#include "uns/comm/Exchanger.h"
#include "uns/core/Params.h"
#include "uns/geometry/Geometry.h"
#include "uns/parallel/LocalMesh.h"

namespace venus
{

using namespace mhd;

constexpr int NS = static_cast<int>(VENUS::NumSpecies);


// ------------------------------------------------------------
// Venus model parameters
// ------------------------------------------------------------

struct VenusParams
{
    // Generic configuration shared by Common modules.
    Config cfg;

    // Fundamental constants [SI].
    double kB = 1.380649e-23;
    double q  = 1.602176634e-19;
    double mu0 = 1.256637061e-6;
    double NA = 6.02214076e23;

    // Reference scales [SI].
    double L = 6.052e6;
    double U = 4.0e5;
    double T = 1.0e5;
    double B = 15.0e-9;
    double n = 17.0e6;

    // Derived reference scales.
    double rho_ref = 0.0;
    double p_ref = 0.0;
    double time_ref = 0.0;

    // Dimensionless physical coefficients.
    double hall_scale = 0.0;
    double pressure_scale = 0.0;
    double mag_scale = 0.0;

    // Numerical floors.
    double ne_floor = 1.0e-2;
    double rho_floor = 1.0e-10;
    double p_floor = 1.0e-10;

    // Upstream solar-wind H+.
    double sw_rho = 1.0;
    double sw_p = 1.0;

    uns::Vec3 sw_u;
    uns::Vec3 sw_B;
    // Venus neutral atmosphere.
    VENUS::AtmosphereConfig atm;
    // Inner boundary.
    double wall_T = 400.0;

    // Zero disables the local electron thermal-source module.
    double electron_bath_K = 0.0;

    // H_SW+ wall density:
    // rho_wall = 0.3 * upstream solar-wind density.
    double hsw_wall_density_ratio = 0.3;

    // Venus planetary parameters.
    double venus_radius_m = 6.052e6;
    double venus_GM = 3.24859e14;

    double lower_boundary_altitude_km = 120.0;
    double heliocentric_distance_au = 0.723;

    // Physical switches.
    bool hall = true;
    bool ambipolar = true;
    bool gravity = true;

    static VenusParams from_params(const uns::Params &p);
};


// ------------------------------------------------------------
// Venus four-fluid Hall-MHD solver
// ------------------------------------------------------------

class VenusSolver
{
public:

    VenusSolver(
        MPI_Comm comm,
        const uns::LocalMesh &lm,
        const VenusParams &prm
    );

    // Initial state, background magnetic field and atmosphere.
    void initialize();

    // Time integration.
    void run();

    double step(double dt_max);


    // --------------------------------------------------------
    // Diagnostics
    // --------------------------------------------------------

    struct Diag
    {
        double time = 0.0;
        double dt = 0.0;
        double div_b = 0.0;

        long step = 0;

        std::array<double, NS> mass{};
        std::array<double, NS> rho_min{};
        std::array<double, NS> rho_max{};
        std::array<double, NS> p_min{};
        std::array<double, NS> u_max{};

        double b_max = 0.0;
        double j_max = 0.0;

        double dt_x[3] = {0.0, 0.0, 0.0};
        int dt_kind = -1;
    };

    Diag diagnostics();

    void write_vtk();

    void write_global_fields(const std::string &path);


    // --------------------------------------------------------
    // Accessors
    // --------------------------------------------------------

    const std::vector<double> &U(int s) const
    {
        return U_[s];
    }

    const std::vector<double> &phi() const
    {
        return Phi_;
    }

    const std::vector<double> &phi_add() const
    {
        return PhiAdd_;
    }

    double time() const
    {
        return time_;
    }

    long steps() const
    {
        return nstep_;
    }

    void prepare();

    void apply_implicit_sources(double dt)
    {
        prepare();
        implicit_sources_(dt);
    }

    std::vector<double> &U_mutable(int s)
    {
        return U_[s];
    }

    double time_step_limit();

    const std::vector<double> &B_total_cell() const
    {
        return Btot_;
    }

    const std::vector<double> &electron_density() const
    {
        return ne_;
    }

    const std::vector<double> &electron_pressure() const { return pe_; }

    const std::vector<double> &ion_velocity() const
    {
        return uplus_;
    }


private:

    // --------------------------------------------------------
    // Background and boundary conditions
    // --------------------------------------------------------

    void build_background_();

    void build_atmosphere_();

    Prim wall_state_(uns::Id face, int s);


    // --------------------------------------------------------
    // Time integration and fluid equations
    // --------------------------------------------------------

    double local_dt_() const;

    mutable struct DtLimit
    {
        double dt = 1.0e300;
        uns::Vec3 x;
        int kind = -1;
    } lim_;

    void fluid_and_sources_(double dt);

    void emf_(std::vector<double> &E);

    void implicit_sources_(double dt);

    void chemistry_(double dt);

    void floors_();

    void log_(const Diag &d) const;


    // --------------------------------------------------------
    // MPI and mesh
    // --------------------------------------------------------

    MPI_Comm comm_;

    int rank_ = 0;

    const uns::LocalMesh &lm_;

    VenusParams prm_;

    Config cfg_;

    uns::Geometry geo_;

    uns::comm::Exchanger ex_;


    // --------------------------------------------------------
    // Shared MHD operators
    // --------------------------------------------------------

    EdgeEMF emf_asm_;

    BoundaryInfo bc_;

    Stencil stencil_;

    ImplicitInduction ind_;
    mhd::ElectronTransport electrons_;

    CellCurrent current_recon_;


    // --------------------------------------------------------
    // Fluid initialization and boundary states
    // --------------------------------------------------------

    std::vector<char> active_;
    VENUS::AtmosphereModel atmosphere_;

    // Four independent fluids:
    // 0: H_SW+
    // 1: O+
    // 2: O2+
    // 3: CO2+
    Prim fs_[NS];

    GhostFn ghost_;

    // Subsolar photochemical-equilibrium densities at the configured wall altitude.
    std::array<double, NS> wall_base_cm3_{};
    bool wall_base_ready_ = false;

    std::unordered_map<
        uns::Id,
        std::array<Prim, NS>
    > wall_cache_;


    // --------------------------------------------------------
    // Conserved and primitive fluid variables
    // --------------------------------------------------------

    std::vector<double> U_[NS];

    std::vector<double> W_[NS];

    std::vector<double> grad_[NS];

    std::vector<double> rhs_[NS];


    // --------------------------------------------------------
    // Magnetic field and current
    // --------------------------------------------------------

    std::vector<double> Phi_;

    std::vector<double> PhiAdd_;

    std::vector<double> PhiTot_;

    std::vector<double> BaddCell_;

    std::vector<double> Bind_;

    std::vector<double> Btot_;

    std::vector<double> J_;


    // --------------------------------------------------------
    // Electron and total-ion quantities
    // --------------------------------------------------------

    std::vector<double> uplus_;

    std::vector<double> ne_;

    std::vector<double> ne_eff_;

    std::vector<double> pe_;

    std::vector<double> dpe_;


    // --------------------------------------------------------
    // Venus neutral atmosphere
    // CO2 and O background densities.
    // Static one-dimensional atmospheric model.
    // --------------------------------------------------------

    std::vector<double> neutral_;

    std::vector<double> photo_;


    // --------------------------------------------------------
    // Ambipolar electric field
    // --------------------------------------------------------

    std::vector<std::int64_t> nptr_;

    std::vector<uns::Id> ncell_;

    void ambipolar_emf_(double *E) const;


    // --------------------------------------------------------
    // Time integration state
    // --------------------------------------------------------

    double time_ = 0.0;

    long nstep_ = 0;

    long gmres_total_ = 0;

    bool initialized_ = false;

    std::vector<std::pair<double, std::string>> pvd_;

};

} // namespace venus