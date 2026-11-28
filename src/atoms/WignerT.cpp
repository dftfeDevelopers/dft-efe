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

#include <atoms/WignerT.h>
#include <linearAlgebra/BlasLapack.h>
#include <linearAlgebra/Defaults.h>
#include <utils/Exceptions.h>
#include <cmath>

namespace dftefe
{
  namespace atoms
  {
    namespace
    {
      // Every complex matrix below is column major, A[j * n + i] = A_ij, so
      // that it is handed to blasLapack unchanged.

      void
      getLyMat(const size_type l, std::vector<std::complex<double>> &ly)
      {
        const size_type n = 2 * l + 1;
        ly.resize(n * n, std::complex<double>(0.0, 0.0));
        for (size_type i = 0; i < n; i++)
          {
            const int m1 = (int)i - (int)l;
            for (size_type j = 0; j < n; j++)
              {
                const int    m2 = (int)j - (int)l;
                const double t1 =
                  (m1 == m2 + 1) ?
                    std::sqrt((double)((l - m2) * (l + m2 + 1))) :
                    0.0;
                const double t2 =
                  (m1 == m2 - 1) ?
                    -std::sqrt((double)((l + m2) * (l - m2 + 1))) :
                    0.0;
                ly[j * n + i] = std::complex<double>(0.0, -0.5) * (t1 + t2);
              }
          }
      }

      // Complex to real spherical harmonic transform in the Condon-Shortley
      // convention, a verbatim port of TMatrix.py::getU. The (-1)^m factors
      // are what the strip in get() later removes.
      void
      getU(const size_type l, std::vector<std::complex<double>> &u)
      {
        const size_type n = 2 * l + 1;
        u.resize(n * n, std::complex<double>(0.0, 0.0));
        for (size_type i = 0; i < n; i++)
          {
            const int m1 = (int)i - (int)l;
            if (m1 == 0)
              continue;
            for (size_type j = 0; j < n; j++)
              {
                const int    m2      = (int)j - (int)l;
                const double k1      = (m1 == m2) ? 1.0 : 0.0;
                const double k2      = (m1 == -m2) ? 1.0 : 0.0;
                const double negOneM = std::pow(-1.0, m1);
                if (m1 < 0)
                  u[j * n + i] = std::complex<double>(0.0, 1.0) /
                                 std::sqrt(2.0) * (negOneM * k1 - k2);
                else
                  u[j * n + i] = (k1 + negOneM * k2) / std::sqrt(2.0);
              }
          }
        u[l * n + l] = std::complex<double>(1.0, 0.0);
      }

      // d_{m1 m2} = sum_mu t[mu] V_{m1 mu} conj(V_{m2 mu}). Passing
      // t[mu] = -i mu exp(-i mu beta) instead gives the beta derivative.
      void
      smallD(const size_type                          l,
             const std::vector<std::complex<double>> &v,
             const std::vector<std::complex<double>> &t,
             std::vector<std::complex<double>> &      d)
      {
        const size_type n = 2 * l + 1;
        d.resize(n * n, std::complex<double>(0.0, 0.0));
        for (size_type i = 0; i < n; i++)
          for (size_type j = 0; j < n; j++)
            {
              std::complex<double> sum(0.0, 0.0);
              for (size_type mu = 0; mu < n; mu++)
                sum += t[mu] * v[mu * n + i] * std::conj(v[mu * n + j]);
              d[j * n + i] = sum;
            }
      }

      void
      bigD(const size_type                          l,
           const double                             alpha,
           const double                             gamma,
           const std::vector<std::complex<double>> &d,
           std::vector<std::complex<double>> &      bigDMat)
      {
        const size_type n = 2 * l + 1;
        bigDMat.resize(n * n, std::complex<double>(0.0, 0.0));
        for (size_type i = 0; i < n; i++)
          {
            const int m1 = (int)i - (int)l;
            for (size_type j = 0; j < n; j++)
              {
                const int m2 = (int)j - (int)l;
                bigDMat[j * n + i] =
                  std::exp(std::complex<double>(0.0, -m1 * alpha)) *
                  d[j * n + i] *
                  std::exp(std::complex<double>(0.0, -m2 * gamma));
              }
          }
      }

      // T = Re(U D^T U^dagger), written into the row major out with the
      // Condon-Shortley strip sigma_m sigma_m' folded into the same pass.
      void
      composeAndStrip(const size_type                          l,
                      const std::vector<std::complex<double>> &u,
                      const std::vector<double> &              sigma,
                      const std::vector<std::complex<double>> &bigDMat,
                      double *                                 out,
                      const size_type                          stride)
      {
        const size_type                   n = 2 * l + 1;
        std::vector<std::complex<double>> tmp(n * n,
                                              std::complex<double>(0.0, 0.0));
        std::vector<std::complex<double>> tc(n * n,
                                             std::complex<double>(0.0, 0.0));
        linearAlgebra::blasLapack::gemm<std::complex<double>,
                                        std::complex<double>,
                                        utils::MemorySpace::HOST>(
          'N',
          'T',
          n,
          n,
          n,
          std::complex<double>(1.0, 0.0),
          u.data(),
          n,
          bigDMat.data(),
          n,
          std::complex<double>(0.0, 0.0),
          tmp.data(),
          n,
          *linearAlgebra::LinAlgOpContextDefaults::LINALG_OP_CONTXT_HOST);
        linearAlgebra::blasLapack::gemm<std::complex<double>,
                                        std::complex<double>,
                                        utils::MemorySpace::HOST>(
          'N',
          'C',
          n,
          n,
          n,
          std::complex<double>(1.0, 0.0),
          tmp.data(),
          n,
          u.data(),
          n,
          std::complex<double>(0.0, 0.0),
          tc.data(),
          n,
          *linearAlgebra::LinAlgOpContextDefaults::LINALG_OP_CONTXT_HOST);

        for (size_type i = 0; i < n; i++)
          for (size_type j = 0; j < n; j++)
            out[(i * n + j) * stride] =
              sigma[i] * sigma[j] * tc[j * n + i].real();
      }

    } // end of anonymous namespace

    WignerT::WignerT(const size_type lmax)
      : d_lmax(lmax)
      , d_lyEigVecs(lmax + 1)
      , d_u(lmax + 1)
      , d_sigma(lmax + 1)
    {
      for (size_type l = 0; l <= d_lmax; l++)
        {
          const size_type n = 2 * l + 1;
          getLyMat(l, d_lyEigVecs[l]);

          std::vector<double>        eigenValues(n, 0.0);
          linearAlgebra::LapackError lapackReturn =
            linearAlgebra::blasLapack::heevd<std::complex<double>,
                                             utils::MemorySpace::HOST>(
              'V',
              'L',
              n,
              d_lyEigVecs[l].data(),
              n,
              eigenValues.data(),
              *linearAlgebra::LinAlgOpContextDefaults::LINALG_OP_CONTXT_HOST);
          utils::throwException(lapackReturn.isSuccess,
                                "WignerT: the Ly eigendecomposition failed - " +
                                  lapackReturn.msg);

          // the Ly spectrum is -l, ..., l, so a drift here means the
          // eigendecomposition or the Ly assembly is wrong
          for (size_type mu = 0; mu < n; mu++)
            DFTEFE_AssertWithMsg(
              std::abs(eigenValues[mu] - ((double)mu - (double)l)) < 1e-10,
              "WignerT: the Ly eigenvalues are not -l, ..., l.");

          getU(l, d_u[l]);

          d_sigma[l].resize(n, 0.0);
          for (size_type i = 0; i < n; i++)
            d_sigma[l][i] = ((std::abs((int)i - (int)l) % 2) == 0) ? 1.0 : -1.0;
        }
    }

    void
    WignerT::get(const size_type      l,
                 const double         alpha,
                 const double         beta,
                 const double         gamma,
                 std::vector<double> &T) const
    {
      utils::throwException(l <= d_lmax,
                            "WignerT::get was asked for l = " +
                              std::to_string(l) +
                              ", beyond the lmax = " + std::to_string(d_lmax) +
                              " it was constructed with.");

      const size_type                   n = 2 * l + 1;
      std::vector<std::complex<double>> t(n, std::complex<double>(0.0, 0.0));
      for (size_type mu = 0; mu < n; mu++)
        t[mu] =
          std::exp(std::complex<double>(0.0, -((double)mu - (double)l) * beta));

      std::vector<std::complex<double>> d(0), bigDMat(0);
      smallD(l, d_lyEigVecs[l], t, d);
      bigD(l, alpha, gamma, d, bigDMat);

      T.resize(n * n, 0.0);
      composeAndStrip(l, d_u[l], d_sigma[l], bigDMat, T.data(), 1);
    }

    void
    WignerT::getDerivative(const size_type      l,
                           const double         alpha,
                           const double         beta,
                           const double         gamma,
                           std::vector<double> &TDer) const
    {
      utils::throwException(l <= d_lmax,
                            "WignerT::getDerivative was asked for l = " +
                              std::to_string(l) +
                              ", beyond the lmax = " + std::to_string(d_lmax) +
                              " it was constructed with.");

      const size_type                   n = 2 * l + 1;
      std::vector<std::complex<double>> t(n, std::complex<double>(0.0, 0.0));
      std::vector<std::complex<double>> tDer(n, std::complex<double>(0.0, 0.0));
      for (size_type mu = 0; mu < n; mu++)
        {
          const double muVal = (double)mu - (double)l;
          t[mu]    = std::exp(std::complex<double>(0.0, -muVal * beta));
          tDer[mu] = std::complex<double>(0.0, -muVal) * t[mu];
        }

      std::vector<std::complex<double>> d(0), dDer(0), bigDMat(0);
      smallD(l, d_lyEigVecs[l], t, d);
      smallD(l, d_lyEigVecs[l], tDer, dDer);

      TDer.resize(3 * n * n, 0.0);

      // alpha and gamma differentiate the two phase factors, pulling down
      // -i m1 and -i m2; beta differentiates inside the small d sum
      bigD(l, alpha, gamma, d, bigDMat);
      std::vector<std::complex<double>> scaled(n * n,
                                               std::complex<double>(0.0, 0.0));
      for (size_type i = 0; i < n; i++)
        for (size_type j = 0; j < n; j++)
          scaled[j * n + i] =
            std::complex<double>(0.0, -((double)i - (double)l)) *
            bigDMat[j * n + i];
      composeAndStrip(l, d_u[l], d_sigma[l], scaled, TDer.data() + 0, 3);

      bigD(l, alpha, gamma, dDer, bigDMat);
      composeAndStrip(l, d_u[l], d_sigma[l], bigDMat, TDer.data() + 1, 3);

      bigD(l, alpha, gamma, d, bigDMat);
      for (size_type i = 0; i < n; i++)
        for (size_type j = 0; j < n; j++)
          scaled[j * n + i] =
            std::complex<double>(0.0, -((double)j - (double)l)) *
            bigDMat[j * n + i];
      composeAndStrip(l, d_u[l], d_sigma[l], scaled, TDer.data() + 2, 3);
    }

    void
    WignerT::getEulerAnglesZYZ(const std::vector<double> &R,
                               double &                   alpha,
                               double &                   beta,
                               double &                   gamma)
    {
      // All 3x3 matrices here are row major, M[3*i + j] = M_ij.
      const double sinBeta = std::sqrt(R[2] * R[2] + R[5] * R[5]); // R02, R12
      beta                 = std::atan2(sinBeta, R[8]);            // R22
      if (sinBeta > 1e-10)
        {
          alpha = std::atan2(R[5], R[2]);  // R12, R02
          gamma = std::atan2(R[7], -R[6]); // R21, -R20
        }
      else if (R[8] > 0.0)
        {
          // beta = 0, so R is Rz(alpha + gamma)
          alpha = std::atan2(R[3], R[0]); // R10, R00
          gamma = 0.0;
        }
      else
        {
          // beta = pi, so R00 = -cos(alpha - gamma), R10 = -sin(...)
          alpha = std::atan2(-R[3], -R[0]);
          gamma = 0.0;
        }
    }

  } // end of namespace atoms
} // end of namespace dftefe
