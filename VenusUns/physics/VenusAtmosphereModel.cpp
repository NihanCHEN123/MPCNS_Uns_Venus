
#include "VenusAtmosphereModel.h"

#include <algorithm>
#include <cmath>

namespace VENUS
{

namespace
{

constexpr double KM_TO_CM = 1.0e5;

double norm3(const std::array<double, 3>& x)
{
    return std::sqrt(
        x[0] * x[0] +
        x[1] * x[1] +
        x[2] * x[2]
    );
}

double dot3(
    const std::array<double, 3>& a,
    const std::array<double, 3>& b)
{
    return
        a[0] * b[0] +
        a[1] * b[1] +
        a[2] * b[2];
}

}

// ------------------------------------------------------------
// Constructor
// ------------------------------------------------------------

AtmosphereModel::AtmosphereModel(AtmosphereConfig config)
    : config_(config)
{
    const double sn = norm3(config_.sun_direction);

    if (!(sn > 0.0))
    {
        config_.sun_direction = {1.0, 0.0, 0.0};
    }
    else
    {
        for (double& v : config_.sun_direction)
            v /= sn;
    }
}

// ------------------------------------------------------------
// CO2 neutral density
// ------------------------------------------------------------

double AtmosphereModel::NeutralCO2(
    double altitude_km) const
{
    const double z = std::max(
        altitude_km,
        config_.lower_boundary_altitude_km
    );

    return config_.co2_density_0 *
        std::exp(
            -(z - config_.z0_km) /
            config_.co2_scale_height_km
        );
}

// ------------------------------------------------------------
// O neutral density
// ------------------------------------------------------------

double AtmosphereModel::NeutralO(
    double altitude_km) const
{
    const double z = std::max(
        altitude_km,
        config_.lower_boundary_altitude_km
    );

    return config_.o_density_0 *
        std::exp(
            -(z - config_.z0_km) /
            config_.o_scale_height_km
        );
}

// ------------------------------------------------------------
// Both neutral species
// ------------------------------------------------------------

std::array<double, 2>
AtmosphereModel::NeutralDensity(
    double altitude_km) const
{
    return {
        NeutralCO2(altitude_km),
        NeutralO(altitude_km)
    };
}

// ------------------------------------------------------------
// Solar zenith angle cosine
// ------------------------------------------------------------

double AtmosphereModel::SolarZenithCosine(
    const std::array<double, 3>& position_m) const
{
    const double r = norm3(position_m);

    if (!(r > 0.0))
        return 0.0;

    return std::clamp(
        dot3(position_m, config_.sun_direction) / r,
        -1.0,
        1.0
    );
}

// ------------------------------------------------------------
// Optical depth
// ------------------------------------------------------------

double AtmosphereModel::OpticalDepth(
    double altitude_km,
    double cos_sza) const
{
    if (cos_sza <= 0.0)
        return 0.0;

    const auto n = NeutralDensity(altitude_km);

    // Scale heights: km -> cm
    const double Hco2 =
        config_.co2_scale_height_km * KM_TO_CM;

    const double Ho =
        config_.o_scale_height_km * KM_TO_CM;

    // Vertical optical depth
    const double tau_vertical =
        config_.co2_absorption_cm2 *
        n[0] * Hco2
        +
        config_.o_absorption_cm2 *
        n[1] * Ho;

    // Plane-parallel slant optical depth
    const double mu = std::max(
        cos_sza,
        config_.min_cosine
    );

    return tau_vertical / mu;
}

// ------------------------------------------------------------
// EUV attenuation
// ------------------------------------------------------------

double AtmosphereModel::EUVAttenuation(
    double altitude_km,
    double cos_sza) const
{
    // Apply the same configured EUV floor on both hemispheres.
    if (cos_sza <= 0.0)
        return config_.night_attenuation;

    const double tau = OpticalDepth(
        altitude_km,
        cos_sza
    );

    return std::max(std::exp(-std::min(tau, 700.0)),
                    config_.night_attenuation);
}

// ------------------------------------------------------------
// Full atmospheric state
// ------------------------------------------------------------

AtmosphereState AtmosphereModel::Evaluate(
    const std::array<double, 3>& position_m) const
{
    AtmosphereState state;

    const double r = norm3(position_m);

    const double altitude_km =
        (r - config_.venus_radius_m) * 1.0e-3;

    state.neutral_cm3 = NeutralDensity(altitude_km);

    state.cos_sza = SolarZenithCosine(position_m);

    state.optical_depth = OpticalDepth(
        altitude_km,
        state.cos_sza
    );

    state.euv_attenuation = EUVAttenuation(
        altitude_km,
        state.cos_sza
    );

    return state;
}

} // namespace VENUS
