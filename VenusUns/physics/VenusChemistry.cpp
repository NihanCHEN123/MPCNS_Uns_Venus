#include "VenusChemistry.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace VENUS
{

namespace
{

inline double positive(double x)
{
    return std::max(x, 0.0);
}

// O+ + CO2 -> O2+ + CO
double k6(double Ti)
{
    Ti = std::max(Ti, 1.0);

    if (Ti <= 800.0)
        return 1.1e-9;

    return 1.1e-9 * std::pow(800.0 / Ti, 0.39);
}

// O2+ + e -> O + O
double k9(double Te)
{
    Te = std::max(Te, 1.0);

    if (Te <= 1200.0)
        return 1.95e-7 * std::pow(300.0 / Te, 0.7);

    return 7.38e-8 * std::pow(1200.0 / Te, 0.56);
}

// CO2+ + e -> CO + O
double k10(double Te)
{
    Te = std::max(Te, 1.0);

    return 3.50e-7 * std::pow(300.0 / Te, 0.5);
}

} // namespace

ChemistryRates EvaluateChemistry(const ChemistryInput &input)
{
    ChemistryRates out;

    // Neutral densities [cm^-3].
    const double nCO2 = positive(input.neutral_cm3[NeutralCO2]);
    const double nO   = positive(input.neutral_cm3[NeutralO]);

    // Ion densities [cm^-3].
    const double nHSW = positive(input.ion_cm3[HSW]);
    const double nOplus = positive(input.ion_cm3[O]);
    const double nO2plus = positive(input.ion_cm3[O2]);
    const double nCO2plus = positive(input.ion_cm3[CO2]);

    // Quasi-neutrality: all four ions are singly charged.
    const double ne =
        nHSW + nOplus + nO2plus + nCO2plus;

    const double Ti_O = input.ion_temperature_K[O];
    const double Te = input.electron_temperature_K;

    // Rate coefficients.
    constexpr double k4 = 1.64e-10;
    constexpr double k5 = 9.60e-11;
    constexpr double k8 = 3.75e-10;

    const double K6 = k6(Ti_O);
    const double K9 = k9(Te);
    const double K10 = k10(Te);

    // --------------------------------------------------
    // Eight chemical reaction rates [cm^-3 s^-1].
    // --------------------------------------------------

    // R1: CO2 + hv -> CO2+ + e
    const double R1 =
        positive(input.photo_frequency_s[PhotoCO2]) * nCO2;

    // R2: O + hv -> O+ + e
    const double R2 =
        positive(input.photo_frequency_s[PhotoO]) * nO;

    // R4: CO2+ + O -> O2+ + CO
    const double R4 =
        k4 * nCO2plus * nO;

    // R5: CO2+ + O -> O+ + CO2
    const double R5 =
        k5 * nCO2plus * nO;

    // R6: O+ + CO2 -> O2+ + CO
    const double R6 =
        K6 * nOplus * nCO2;

    // R8: H+ + O -> O+ + H
    const double R8 =
        k8 * nHSW * nO;

    // R9: O2+ + e -> O + O
    const double R9 =
        K9 * nO2plus * ne;

    // R10: CO2+ + e -> CO + O
    const double R10 =
        K10 * nCO2plus * ne;

    // --------------------------------------------------
    // Ion production and loss.
    // --------------------------------------------------

    // H_SW+
    out.production_cm3_s[HSW] = 0.0;
    out.loss_cm3_s[HSW] = R8;

    // O+
    out.production_cm3_s[O] = R2 + R5 + R8;
    out.loss_cm3_s[O] = R6;

    // O2+
    out.production_cm3_s[O2] = R4 + R6;
    out.loss_cm3_s[O2] = R9;

    // CO2+
    out.production_cm3_s[CO2] = R1;
    out.loss_cm3_s[CO2] = R4 + R5 + R10;

    // Electron production and loss.
    out.electron_production_cm3_s = R1 + R2;
    out.electron_loss_cm3_s = R9 + R10;

    return out;
}

namespace
{
using SpeciesVector = std::array<double, NumSpecies>;
using SpeciesMatrix = std::array<std::array<double, NumSpecies>, NumSpecies>;

double ChemistryResidual(const ChemistryInput &base, const SpeciesVector &state,
                         const SpeciesVector &initial, double dt_seconds,
                         const SpeciesVector &density_floor,
                         SpeciesVector &residual, ChemistryRates *rates_out,
                         std::array<bool, NumSpecies> *active_out = nullptr)
{
    ChemistryInput input = base;
    input.ion_cm3 = state;
    const ChemistryRates rates = EvaluateChemistry(input);

    double norm = 0.0;
    for (std::size_t s = 0; s < NumSpecies; ++s)
    {
        const double backward_euler_residual = state[s] - initial[s] - dt_seconds *
            (rates.production_cm3_s[s] - rates.loss_cm3_s[s]);
        const bool active = state[s] <= density_floor[s] * (1.0 + 1.0e-8) + 1.0e-30 &&
                            backward_euler_residual > 0.0;
        residual[s] = active ? state[s] - density_floor[s] : backward_euler_residual;
        if (active_out)
            (*active_out)[s] = active;

        const double scale = 1.0 + std::abs(initial[s]) + std::abs(state[s]);
        norm = std::max(norm, std::abs(residual[s]) / scale);
    }

    if (rates_out)
        *rates_out = rates;
    return norm;
}

bool SolveDenseSystem(SpeciesMatrix matrix, SpeciesVector rhs, SpeciesVector &solution)
{
    for (std::size_t column = 0; column < NumSpecies; ++column)
    {
        std::size_t pivot = column;
        for (std::size_t row = column + 1; row < NumSpecies; ++row)
        {
            if (std::abs(matrix[row][column]) > std::abs(matrix[pivot][column]))
                pivot = row;
        }

        if (!std::isfinite(matrix[pivot][column]) ||
            std::abs(matrix[pivot][column]) < 1.0e-14)
            return false;

        if (pivot != column)
        {
            std::swap(matrix[pivot], matrix[column]);
            std::swap(rhs[pivot], rhs[column]);
        }

        const double diagonal = matrix[column][column];
        for (std::size_t row = column + 1; row < NumSpecies; ++row)
        {
            const double factor = matrix[row][column] / diagonal;
            matrix[row][column] = 0.0;
            for (std::size_t q = column + 1; q < NumSpecies; ++q)
                matrix[row][q] -= factor * matrix[column][q];
            rhs[row] -= factor * rhs[column];
        }
    }

    for (int row = static_cast<int>(NumSpecies) - 1; row >= 0; --row)
    {
        double value = rhs[static_cast<std::size_t>(row)];
        for (std::size_t q = static_cast<std::size_t>(row) + 1; q < NumSpecies; ++q)
            value -= matrix[static_cast<std::size_t>(row)][q] * solution[q];
        solution[static_cast<std::size_t>(row)] =
            value / matrix[static_cast<std::size_t>(row)][static_cast<std::size_t>(row)];
    }
    return true;
}
} // namespace

// ------------------------------------------------------
// Point-implicit backward-Euler chemistry.
// Numerical solution follows the MarsUns Patankar/Newton framework,
// with all vectors and matrices sized by Venus::NumSpecies.
// ------------------------------------------------------
PointImplicitChemistryResult SolvePointImplicitChemistry(
    const ChemistryInput &input,
    double dt_seconds,
    const std::array<double, NumSpecies> &density_floor_cm3,
    int max_iterations,
    double relative_tolerance)
{
    PointImplicitChemistryResult result;
    SpeciesVector initial = input.ion_cm3;
    for (std::size_t s = 0; s < NumSpecies; ++s)
        initial[s] = std::max(initial[s], density_floor_cm3[s]);

    result.ion_cm3 = initial;
    result.rates = EvaluateChemistry(input);

    if (!(dt_seconds > 0.0) || !std::isfinite(dt_seconds))
    {
        result.converged = dt_seconds == 0.0;
        return result;
    }

    // Positive Patankar predictor: destruction is implicit from the outset.
    for (std::size_t s = 0; s < NumSpecies; ++s)
    {
        const double loss_coefficient = result.rates.loss_cm3_s[s] /
                                        std::max(initial[s], 1.0e-300);
        result.ion_cm3[s] = std::max(
            density_floor_cm3[s],
            (initial[s] + dt_seconds * result.rates.production_cm3_s[s]) /
                (1.0 + dt_seconds * loss_coefficient));
    }

    SpeciesVector residual{}, trial_residual{};
    for (int iteration = 0; iteration < max_iterations; ++iteration)
    {
        ChemistryRates rates;
        std::array<bool, NumSpecies> active{};
        const double norm = ChemistryResidual(
            input, result.ion_cm3, initial, dt_seconds,
            density_floor_cm3, residual, &rates, &active);

        result.iterations = iteration + 1;
        result.rates = rates;
        result.relative_residual = norm;
        if (std::isfinite(norm) && norm <= relative_tolerance)
        {
            result.converged = true;
            return result;
        }
        if (!std::isfinite(norm))
            return result;

        SpeciesMatrix jacobian{};
        for (std::size_t column = 0; column < NumSpecies; ++column)
        {
            SpeciesVector perturbed = result.ion_cm3;
            const double step = 1.0e-7 *
                std::max(std::abs(perturbed[column]), 1.0e-6);
            perturbed[column] += step;

            SpeciesVector perturbed_residual{};
            ChemistryResidual(input, perturbed, initial, dt_seconds,
                              density_floor_cm3, perturbed_residual, nullptr);
            for (std::size_t row = 0; row < NumSpecies; ++row)
            {
                jacobian[row][column] = active[row]
                    ? (row == column ? 1.0 : 0.0)
                    : (perturbed_residual[row] - residual[row]) / step;
            }
        }

        SpeciesVector delta{};
        SpeciesVector rhs{};
        for (std::size_t s = 0; s < NumSpecies; ++s)
            rhs[s] = -residual[s];
        if (!SolveDenseSystem(jacobian, rhs, delta))
            return result;

        // Enforce active floor rows exactly after pivoted elimination.
        for (std::size_t s = 0; s < NumSpecies; ++s)
        {
            if (active[s])
                delta[s] = density_floor_cm3[s] - result.ion_cm3[s];
        }

        double alpha = 1.0;
        for (std::size_t s = 0; s < NumSpecies; ++s)
        {
            if (delta[s] < 0.0)
                alpha = std::min(alpha,
                    (result.ion_cm3[s] - density_floor_cm3[s]) / (-delta[s]));
        }
        alpha = std::clamp(alpha, 1.0e-6, 1.0);

        bool accepted = false;
        for (int line_search = 0; line_search < 16; ++line_search)
        {
            SpeciesVector trial = result.ion_cm3;
            for (std::size_t s = 0; s < NumSpecies; ++s)
            {
                trial[s] = std::max(
                    density_floor_cm3[s], trial[s] + alpha * delta[s]);
            }

            const double trial_norm = ChemistryResidual(
                input, trial, initial, dt_seconds,
                density_floor_cm3, trial_residual, nullptr);
            if (std::isfinite(trial_norm) && trial_norm < norm)
            {
                result.ion_cm3 = trial;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted)
            return result;
    }

    SpeciesVector final_residual{};
    const double final_norm = ChemistryResidual(
        input, result.ion_cm3, initial, dt_seconds,
        density_floor_cm3, final_residual, &result.rates);
    result.relative_residual = final_norm;
    result.converged = std::isfinite(final_norm) &&
        final_norm <= relative_tolerance;
    return result;
}

} // namespace VENUS
