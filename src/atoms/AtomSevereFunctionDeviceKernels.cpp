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

#ifdef DFTEFE_WITH_DEVICE
#  include <utils/DeviceKernelLauncherHelpers.h>
#  include <utils/DeviceAPICalls.h>
#  include <utils/DeviceDataTypeOverloads.h>
#  include <atoms/AtomSevereFunction.h>
#  include <atoms/SphericalHarmonics.h>
#  include <cmath>

namespace dftefe
{
  namespace atoms
  {
    namespace
    {
      DFTEFE_CREATE_KERNEL(
        void,
        absBPlusRhoTimesVTotalKernel,
        {
          for (size_type iPoint = globalThreadId; iPoint < numPoints;
               iPoint += nThreadsPerBlock * nThreadBlock)
            {
              dftefe::utils::atomicAddWrapper(&q[iPoint],
                                              fabs(vtotal[iPoint] *
                                                   (b[iPoint] + rho[iPoint])));
            }
        },
        const size_type numPoints,
        const double *  vtotal,
        const double *  b,
        const double *  rho,
        double *        q);

      DFTEFE_CREATE_KERNEL(
        void,
        absBTimesVSmearKernel,
        {
          for (size_type iPoint = globalThreadId; iPoint < numPoints;
               iPoint += nThreadsPerBlock * nThreadBlock)
            {
              dftefe::utils::atomicAddWrapper(&q[iPoint],
                                              fabs(vsmear[iPoint] *
                                                   b[iPoint]));
            }
        },
        const size_type numPoints,
        const double *  vsmear,
        const double *  b,
        double *        q);

      DFTEFE_CREATE_KERNEL(
        void,
        accumulateKernel,
        {
          for (size_type iPoint = globalThreadId; iPoint < numPoints;
               iPoint += nThreadsPerBlock * nThreadBlock)
            {
              dftefe::utils::atomicAddWrapper(&dst[iPoint], src[iPoint]);
            }
        },
        const size_type numPoints,
        const double *  src,
        double *        dst);

      DFTEFE_CREATE_KERNEL(
        void,
        vSmearSqKernel,
        {
          for (size_type iPoint = globalThreadId; iPoint < numPoints;
               iPoint += nThreadsPerBlock * nThreadBlock)
            {
              dftefe::utils::atomicAddWrapper(&q[iPoint],
                                              vsmear[iPoint] * vsmear[iPoint]);
            }
        },
        const size_type numPoints,
        const double *  vsmear,
        double *        q);

      DFTEFE_CREATE_KERNEL(
        void,
        absVExtTimesOrbitalSqKernel,
        {
          for (size_type iPoint = globalThreadId; iPoint < numPoints;
               iPoint += nThreadsPerBlock * nThreadBlock)
            {
              dftefe::utils::atomicAddWrapper(
                &q[iPoint],
                fabs(orbital[iPoint] * orbital[iPoint] * vext[iPoint]));
            }
        },
        const size_type numPoints,
        const double *  orbital,
        const double *  vext,
        double *        q);

    } // namespace

    template <>
    void
    AtomSevereFunction<utils::MemorySpace::HOST>::evalDevice(
      size_type     numPoints,
      const double *t,
      double *      q) const
    {
      utils::throwException(
        false, "AtomSevereFunction<HOST>::evalDevice should not be called.");
    }

    template <>
    void
    AtomSevereFunction<utils::MemorySpace::DEVICE>::evalDevice(
      size_type     numPoints,
      const double *t,
      double *      q) const
    {
      if (!d_isComposite)
        {
          AtomSuperpositionFunction<utils::MemorySpace::DEVICE>::evalDevice(
            numPoints, d_atomSupType, d_constant, t, q);
          return;
        }

      utils::deviceSetValue(q, 0.0, numPoints);

      // launch only the spherical functions reaching these points; see
      // AtomSuperpositionFunction::sphericalDataIdsReachingBox
      std::vector<double> boxLo, boxHi;
      this->pointsBoundingBoxInMemorySpace(numPoints, t, boxLo, boxHi);
      // bTimesVSmear carries the smeared charge b as a factor, zero beyond
      // the smeared charge radius of every atom
      if (d_atomicType == AtomSevereFuncType::Atomic::bTimesVSmear &&
          !this->isAnyAtomWithinDistanceOfBox(boxLo,
                                              boxHi,
                                              d_smearedChargeRadius))
        return;
      const std::vector<size_type> sphericalDataIds =
        this->sphericalDataIdsReachingBox(boxLo, boxHi);

      const size_type blockSize = utils::DEVICE_BLOCK_SIZE;
      const size_type grid      = (numPoints + blockSize - 1) / blockSize;

      utils::MemoryStorage<double, utils::MemorySpace::DEVICE> sphericalStorage(
        numPoints);

      if (d_atomicType == AtomSevereFuncType::Atomic::bPlusRhoTimesVTotal)
        {
          utils::throwException(
            this->d_linAlgOpContext != nullptr,
            "AtomSevereFunction::bPlusRhoTimesVTotal evalDevice requires "
            "non-null LinAlgOpContext.");

          utils::MemoryStorage<double, utils::MemorySpace::DEVICE> bStorage(
            numPoints),
            rhoStorage(numPoints);

          d_b->template eval<utils::MemorySpace::DEVICE>(numPoints,
                                                         t,
                                                         bStorage.data());
          d_rho->evaluate(numPoints,
                          AtomSuperpositionFuncType::Identity,
                          t,
                          rhoStorage.data(),
                          1.0 / (Clm(0, 0) * Dm(0) * Qm(0, 0)));

          for (const size_type e : sphericalDataIds)
            {
              this->d_sphericalDataVecAll[e]->getValueDevice(
                numPoints,
                t,
                this->d_originsFlat.data() + e * this->d_dim,
                sphericalStorage.data());
              DFTEFE_LAUNCH_KERNEL(absBPlusRhoTimesVTotalKernel,
                                   grid,
                                   blockSize,
                                   0,
                                   numPoints,
                                   sphericalStorage.data(),
                                   bStorage.data(),
                                   rhoStorage.data(),
                                   q);
            }
        }
      else if (d_atomicType == AtomSevereFuncType::Atomic::bTimesVSmear)
        {
          // the nuclear self energy integrand: no spherical factor, so this
          // branch loops over the atoms rather than over the enrichments
          utils::MemoryStorage<double, utils::MemorySpace::DEVICE> bStorage(
            numPoints),
            vsmearStorage(numPoints), atomStorage(numPoints);

          d_b->template eval<utils::MemorySpace::DEVICE>(numPoints,
                                                         t,
                                                         bStorage.data());

          utils::deviceSetValue(vsmearStorage.data(), 0.0, numPoints);
          for (size_type iAtom = 0; iAtom < d_vsmearPerAtom.size(); ++iAtom)
            {
              d_vsmearPerAtom[iAtom]->template eval<utils::MemorySpace::DEVICE>(
                numPoints, t, atomStorage.data());
              DFTEFE_LAUNCH_KERNEL(accumulateKernel,
                                   grid,
                                   blockSize,
                                   0,
                                   numPoints,
                                   atomStorage.data(),
                                   vsmearStorage.data());
            }

          DFTEFE_LAUNCH_KERNEL(absBTimesVSmearKernel,
                               grid,
                               blockSize,
                               0,
                               numPoints,
                               vsmearStorage.data(),
                               bStorage.data(),
                               q);
        }
      else if (d_atomicType == AtomSevereFuncType::Atomic::vSmearSq)
        {
          // sum of the squares of the individual atomic smeared potentials,
          // so this branch loops over the atoms instead of the enrichments
          utils::MemoryStorage<double, utils::MemorySpace::DEVICE>
            vsmearStorage(numPoints);

          for (size_type iAtom = 0; iAtom < d_vsmearPerAtom.size(); ++iAtom)
            {
              d_vsmearPerAtom[iAtom]->template eval<utils::MemorySpace::DEVICE>(
                numPoints, t, vsmearStorage.data());
              DFTEFE_LAUNCH_KERNEL(vSmearSqKernel,
                                   grid,
                                   blockSize,
                                   0,
                                   numPoints,
                                   vsmearStorage.data(),
                                   q);
            }
        }
      else if (d_atomicType == AtomSevereFuncType::Atomic::gradVSmearSq)
        {
          utils::throwException(
            false,
            "AtomSevereFunction: gradVSmearSq cannot be evaluated because "
            "utils::SmearChargePotentialFunction provides no gradient.");
        }
      else if (d_atomicType == AtomSevereFuncType::Atomic::vExtTimesOrbitalSq)
        {
          utils::MemoryStorage<double, utils::MemorySpace::DEVICE> vextStorage(
            numPoints);

          d_vext->template eval<utils::MemorySpace::DEVICE>(numPoints,
                                                            t,
                                                            vextStorage.data());

          for (const size_type e : sphericalDataIds)
            {
              this->d_sphericalDataVecAll[e]->getValueDevice(
                numPoints,
                t,
                this->d_originsFlat.data() + e * this->d_dim,
                sphericalStorage.data());
              DFTEFE_LAUNCH_KERNEL(absVExtTimesOrbitalSqKernel,
                                   grid,
                                   blockSize,
                                   0,
                                   numPoints,
                                   sphericalStorage.data(),
                                   vextStorage.data(),
                                   q);
            }
        }
    }

  } // namespace atoms
} // namespace dftefe
#endif // DFTEFE_WITH_DEVICE
