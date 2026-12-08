#include "ScalarZeroFunctionReal.h"
#include <utils/TypeConfig.h>
#include <utils/MemoryManager.h>
#include <cmath>

namespace dftefe
{
  namespace utils
  {
    ScalarZeroFunctionReal::ScalarZeroFunctionReal()
    {}

    double
    ScalarZeroFunctionReal::operator()(const utils::Point &point) const
    {
      return 0.0;
    }

    std::vector<double>
    ScalarZeroFunctionReal::operator()(
      const std::vector<utils::Point> &points) const
    {
      const size_type     N = points.size();
      std::vector<double> returnValue(N, 0.0);
      for (size_type i = 0; i < N; ++i)
        returnValue[i] = 0.0;

      return returnValue;
    }

    void
    ScalarZeroFunctionReal::evalHost(size_type     numPoints,
                                     const double *t,
                                     double *      q) const
    {
      MemoryManager<double, MemorySpace::HOST>::setZero(numPoints, q);
    }

#ifdef DFTEFE_WITH_DEVICE
    void
    ScalarZeroFunctionReal::evalDevice(size_type     numPoints,
                                       const double *t,
                                       double *      q) const
    {
      MemoryManager<double, MemorySpace::DEVICE>::setZero(numPoints, q);
    }
#endif
  } // namespace utils
} // namespace dftefe
