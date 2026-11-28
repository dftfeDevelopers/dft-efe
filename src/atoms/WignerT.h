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

#ifndef dftefeWignerT_h
#define dftefeWignerT_h

#include <utils/TypeConfig.h>
#include <complex>
#include <vector>

namespace dftefe
{
  namespace atoms
  {
    /**
     * @brief Real spherical harmonic rotation matrices \f$T^l\f$ in dft-efe's
     * convention, i.e. without the Condon-Shortley phase. The strip is applied
     * inside get() and getDerivative(), so no caller can obtain an unstripped
     * object from this class.
     *
     * Convention: get(alpha, beta, gamma) returns \f$T^l(R^{-1})\f$, where
     * \f$R\f$ is the ZYZ rotation carrying the Euler angles alpha, beta, gamma,
     * so that
     * \f$\mathcal{Y}_{lm}(R^{-1}\hat{r}) = \sum_{m'} T^l_{mm'}
     * \mathcal{Y}_{lm'}(\hat{r})\f$.
     * A caller wanting \f$T^l(U^{-1})\f$ must therefore pass the Euler angles
     * of \f$U\f$, not of \f$U^{-1}\f$.
     */
    class WignerT
    {
    public:
      /**
       * @brief Constructor. Builds and caches, for every l in [0, lmax], the
       * Ly eigenvector matrix, the complex to real transform and the
       * Condon-Shortley sign vector.
       */
      WignerT(const size_type lmax);

      ~WignerT() = default;

      /**
       * @brief Returns \f$T^l(R^{-1})\f$, row major with
       * T[(m + l) * (2l + 1) + (mp + l)] holding \f$T^l_{m m'}\f$. T is
       * resized to \f$(2l+1)^2\f$.
       */
      void
      get(const size_type      l,
          const double         alpha,
          const double         beta,
          const double         gamma,
          std::vector<double> &T) const;

      /**
       * @brief Returns the derivative of get() with respect to alpha, beta and
       * gamma, with TDer[((m + l) * (2l + 1) + (mp + l)) * 3 + p] holding the
       * derivative along p. TDer is resized to \f$3(2l+1)^2\f$.
       */
      void
      getDerivative(const size_type      l,
                    const double         alpha,
                    const double         beta,
                    const double         gamma,
                    std::vector<double> &TDer) const;

      /**
       * @brief ZYZ Euler angles of a proper rotation R, row major, with
       * \f$R = R_z(\alpha) R_y(\beta) R_z(\gamma)\f$, which is what get()
       * takes. The gimbal lock branch picks \f$\gamma = 0\f$.
       */
      static void
      getEulerAnglesZYZ(const std::vector<double> &R,
                        double &                   alpha,
                        double &                   beta,
                        double &                   gamma);

    private:
      size_type                                      d_lmax;
      std::vector<std::vector<std::complex<double>>> d_lyEigVecs;
      std::vector<std::vector<std::complex<double>>> d_u;
      std::vector<std::vector<double>>               d_sigma;

    }; // end of class WignerT

  } // end of namespace atoms
} // end of namespace dftefe
#endif // dftefeWignerT_h
