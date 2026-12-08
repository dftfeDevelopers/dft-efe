#ifndef dftefeScalarZeroFunctionReal_h
#define dftefeScalarZeroFunctionReal_h

#include "ScalarSpatialFunction.h"
#include "MathConstants.h"
namespace dftefe
{
  namespace utils
  {
    class ScalarZeroFunctionReal : public ScalarSpatialFunctionReal
    {
    public:
      ScalarZeroFunctionReal();
      double
      operator()(const utils::Point &point) const override;
      std::vector<double>
      operator()(const std::vector<utils::Point> &points) const override;

    protected:
      void
      evalHost(size_type numPoints, const double *t, double *q) const override;

#ifdef DFTEFE_WITH_DEVICE
      void
      evalDevice(size_type     numPoints,
                 const double *t,
                 double *      q) const override;
#endif
    };

  } // namespace utils
} // namespace dftefe
#endif // dftefeScalarZeroFunctionReal_h
