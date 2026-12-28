#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace VENUS
{

constexpr std::size_t NumSpecies = 4;

// Four independent ion fluids.
enum Species : std::size_t
{
    HSW = 0,    // Solar-wind H+
    O,          // Planetary O+
    O2,         // Planetary O2+
    CO2         // Planetary CO2+
};

inline constexpr std::array<std::string_view, NumSpecies>
SpeciesNames = {
    "H_SW",
    "O",
    "O2",
    "CO2"
};

// Particle masses [kg].
inline constexpr std::array<double, NumSpecies>
ParticleMass = {
    1.6735575e-27,
    2.6560e-26,
    5.3130e-26,
    7.3070e-26
};

// All species are singly charged positive ions.
inline constexpr std::array<int, NumSpecies>
ChargeNumber = {1, 1, 1, 1};

constexpr bool is_solar_wind(std::size_t s)
{
    return s == HSW;
}

constexpr bool is_planetary(std::size_t s)
{
    return s != HSW;
}

} // namespace VENUS