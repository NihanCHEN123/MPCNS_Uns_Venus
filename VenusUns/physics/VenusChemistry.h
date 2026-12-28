#pragma once

#include "VenusSpecies.h"

#include <array>
#include <cstddef>

namespace VENUS
{

constexpr std::size_t NumNeutral = 2;
constexpr std::size_t NumPhoto = 2;

enum Neutral : std::size_t
{
    NeutralCO2 = 0,
    NeutralO
};

enum PhotoChannel : std::size_t
{
    PhotoCO2 = 0,
    PhotoO
};

// All densities: cm^-3.
// Photoionization frequencies: s^-1.
// Temperatures: K.
struct ChemistryInput
{
    std::array<double, NumSpecies> ion_cm3{};
    std::array<double, NumNeutral> neutral_cm3{};

    std::array<double, NumSpecies> ion_temperature_K{};

    double electron_temperature_K = 400.0;

    // Solar-minimum photoionization frequencies.
    // Local SZA attenuation is applied by the atmosphere model.
    std::array<double, NumPhoto> photo_frequency_s = {
        1.28e-6,
        4.67e-7
    };
};

struct ChemistryRates
{
    std::array<double, NumSpecies> production_cm3_s{};
    std::array<double, NumSpecies> loss_cm3_s{};

    double electron_production_cm3_s = 0.0;
    double electron_loss_cm3_s = 0.0;
};

struct PointImplicitChemistryResult
{
    std::array<double, NumSpecies> ion_cm3{};
    ChemistryRates rates{};

    double relative_residual = 0.0;
    int iterations = 0;
    bool converged = false;
};

// Evaluate the Ma et al. (2013) solar-minimum reaction network.
ChemistryRates EvaluateChemistry(const ChemistryInput &input);

// Cell-local backward-Euler chemistry solver.
PointImplicitChemistryResult SolvePointImplicitChemistry(
    const ChemistryInput &input,
    double dt_s,
    const std::array<double, NumSpecies> &floor_cm3,
    int max_iterations = 10,
    double relative_tolerance = 1.0e-10
);

} // namespace VENUS