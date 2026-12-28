
#pragma once

#include <array>

namespace VENUS
{

struct AtmosphereConfig
{
    // Venus parameters
    double venus_radius_m = 6.052e6;
    double lower_boundary_altitude_km = 120.0;
    //only calculates atmospheric density and EUV decay,
    //does not implement the inverse square correction for heliocentric distance
    double heliocentric_distance_au = 0.723;

    // Reference altitude
    double z0_km = 120.0;

    // Neutral density at z0 [cm^-3]
    double co2_density_0 = 1.0e15;
    double o_density_0 = 1.3e11;

    // Scale heights [km]
    double co2_scale_height_km = 5.1;
    double o_scale_height_km = 15.5;

    // Mean absorption cross sections [cm^2]
    double co2_absorption_cm2 = 2.6e-17;
    double o_absorption_cm2 = 1.5e-17;

    // Night-side EUV attenuation
    double night_attenuation = 1.0e-5;

    // Minimum cosine for numerical stability
    double min_cosine = 1.0e-3;

    // Direction pointing toward the Sun
    std::array<double, 3> sun_direction = {
        1.0, 0.0, 0.0
    };
};

struct AtmosphereState
{
    // Neutral densities [cm^-3]
    std::array<double, 2> neutral_cm3{};

    // EUV attenuation factor
    double euv_attenuation = 0.0;

    // Solar zenith angle cosine
    double cos_sza = 0.0;

    // Optical depth
    double optical_depth = 0.0;
};

class AtmosphereModel
{
public:

    explicit AtmosphereModel(
        AtmosphereConfig config = {}
    );

    const AtmosphereConfig& config() const
    {
        return config_;
    }

    double NeutralCO2(double altitude_km) const;

    double NeutralO(double altitude_km) const;

    std::array<double, 2> NeutralDensity(
        double altitude_km
    ) const;

    double SolarZenithCosine(
        const std::array<double, 3>& position_m
    ) const;

    double OpticalDepth(
        double altitude_km,
        double cos_sza
    ) const;

    double EUVAttenuation(
        double altitude_km,
        double cos_sza
    ) const;

    AtmosphereState Evaluate(
        const std::array<double, 3>& position_m
    ) const;

private:

    AtmosphereConfig config_;
};

} // namespace VENUS
