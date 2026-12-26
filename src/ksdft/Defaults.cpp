/******************************************************************************
 * Copyright (c) 2021.                                                        *
 * The Regents of the University of Michigan and DFT-EFE developers.          *
 *                                                                            *
 * This file is part of the DFT-EFE code.                                     *
 *                                                                            *
 * DFT-EFE is free software: you can redistribute it and/or modify            *
 *   it under the terms of the Lesser GNU General Public License as           *
 *   published by the Free Software Foundation, either version 3 of           *
 *   the License, or (at your option) any later version.                      *
 *                                                                            *
 * DFT-EFE is distributed in the hope that it will be useful, but             *
 *   WITHOUT ANY WARRANTY; without even the implied warranty                  *
 *   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.                     *
 *   See the Lesser GNU General Public License for more details.              *
 *                                                                            *
 * You should have received a copy of the GNU Lesser General Public           *
 *   License at the top level of DFT-EFE distribution.  If not, see           *
 *   <https://www.gnu.org/licenses/>.                                         *
 ******************************************************************************/

/*
 * @author Avirup Sircar
 */
#include <ksdft/Defaults.h>
#include <limits.h>
namespace dftefe
{
  namespace ksdft
  {
    /**
     * @brief Setting all the PoissonProblemDefaults
     */
    const linearAlgebra::PreconditionerType PoissonProblemDefaults::PC_TYPE =
      linearAlgebra::PreconditionerType::JACOBI;
    const size_type PoissonProblemDefaults::MAX_ITER       = 2e7;
    const double    PoissonProblemDefaults::ABSOLUTE_TOL   = 1e-10;
    const double    PoissonProblemDefaults::RELATIVE_TOL   = 1e-12;
    const double    PoissonProblemDefaults::DIVERGENCE_TOL = 1e10;

    /**
     * @brief Setting all the LinearEigenSolverDefaults
     */
    const double LinearEigenSolverDefaults::ILL_COND_TOL = 1e-14;
    const double LinearEigenSolverDefaults::LANCZOS_EXTREME_EIGENVAL_TOL = 1e-6;
    const double LinearEigenSolverDefaults::LANCZOS_BETA_TOL = 1e-14;
    const size_type LinearEigenSolverDefaults::LANCZOS_MAX_KRYLOV_SUBSPACE = 20;
    /**
     * @brief Setting all the ChebyshevPolynomialDegreeDefaults
     */
    const std::map<size_type, size_type>
      LinearEigenSolverDefaults::CHEBY_ORDER_LOOKUP{
        {10, 6},      {50, 9},       {100, 12},     {200, 16},
        {300, 19},    {500, 24}, // <= 500 ~> chebyshevOrder = 24
        {750, 30},    {1000, 39},    {1500, 50},    {2000, 53},
        {3000, 57},   {4000, 62},    {5000, 69},    {9000, 77},
        {14000, 104}, {20000, 119},  {30000, 162},  {50000, 300},
        {80000, 450}, {100000, 550}, {200000, 700}, {500000, 1000}};

    /**
     * @brief Setting all the NewtonRaphsonSolverDefaults
     *
     * MAX_ITER used to be 2e7,
     * BisectionSolver (see BisectionSolverDefaults below) always
     * localizes the root first, plain Newton-Raphson only has to polish
     * an already-good estimate and converges in a handful of iterations.
     */
    const size_type NewtonRaphsonSolverDefaults::MAX_ITER  = 1000;
    const double    NewtonRaphsonSolverDefaults::FORCE_TOL = 1e-14;

    /**
     * @brief Setting all the BisectionSolverDefaults
     */
    const size_type BisectionSolverDefaults::MAX_ITER = 100;
    const double    BisectionSolverDefaults::TOL      = 1e-9;

    /**
     * @brief Setting all the constants
     */
    const double Constants::BOLTZMANN_CONST_HARTREE = 3.166811429e-06;
    const double Constants::LDA_EXCHANGE_ENERGY_CONST =
      (-3.0 / 4) * std::pow((3 / utils::mathConstants::pi), (1.0 / 3));

    /**
     * @brief Setting all the LibxcDefaults
     */
    const double LibxcDefaults::DENSITY_ZERO_TOL = 1e-10;

    /**
     * @brief Setting all the KSDFTDefaults
     */
    template <utils::MemorySpace memorySpace>
    const size_type KSDFTDefaults<memorySpace>::MAX_WAVEFN_BATCH_SIZE = 400;
    template <utils::MemorySpace memorySpace>
    const size_type KSDFTDefaults<memorySpace>::MAX_KINENG_WAVEFN_BATCH_SIZE =
      100;
    template <utils::MemorySpace memorySpace>
    const size_type KSDFTDefaults<memorySpace>::MAX_DENSCOMP_WAVEFN_BATCH_SIZE =
      100;
    template <utils::MemorySpace memorySpace>
    const size_type KSDFTDefaults<memorySpace>::SCALAPACK_PARAL_PROCS = 0;
    template <utils::MemorySpace memorySpace>
    const size_type KSDFTDefaults<memorySpace>::SCALAPACK_BLOCK_SIZE = 32;

    template <>
    const size_type KSDFTDefaults<utils::MemorySpace::HOST>::CELL_BATCH_SIZE =
      1;
    template <>
    const size_type KSDFTDefaults<utils::MemorySpace::DEVICE>::CELL_BATCH_SIZE =
      50;

    template <>
    const size_type
      KSDFTDefaults<utils::MemorySpace::HOST>::CELL_BATCH_SIZE_GRAD_EVAL = 1;
    template <>
    const size_type
      KSDFTDefaults<utils::MemorySpace::DEVICE>::CELL_BATCH_SIZE_GRAD_EVAL = 50;

    template <>
    const size_type
      KSDFTDefaults<utils::MemorySpace::HOST>::CELL_BATCH_SIZE_ADAPTIVE_QUAD =
        1;
    template <>
    const size_type
      KSDFTDefaults<utils::MemorySpace::DEVICE>::CELL_BATCH_SIZE_ADAPTIVE_QUAD =
        50; // 20

    template class KSDFTDefaults<utils::MemorySpace::HOST>;
    template class KSDFTDefaults<utils::MemorySpace::DEVICE>;

    /**
     * @brief Setting all the ElectroHamiltonianDefaults
     */
    const double ElectroHamiltonianDefaults::ATOM_PARTITION_TOL_BETA = 1e-6;

    const atoms::TCIADataParams TCIADataDefaults::TCIA_PARAMS = {"", ""};
    const double                TCIADataDefaults::TRUNCATION_TOL = 1e-8;

    const size_type MaxSizeDefaults::SIZE_TYPE_MAX =
      std::numeric_limits<size_type>::max();

    /**
     * @brief Setting all the MixingDefaults
     */
    const double MixingDefaults::SPIN_MIXING_ENHANCEMENT_FACTOR = 1.0;
  } // end of namespace ksdft
} // end of namespace dftefe
