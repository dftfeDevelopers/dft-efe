//#include <mpi.h>
// What is tested: a serial triangulation of a 10 x 10 x 10 box created with
// subdivisions {1,1,1}, which is a single cell spanning the whole box.

// Passes if: nLocalCells reports 1, the iterator visits exactly 1 cell, the
// cell returns 8 vertices whose every coordinate is either 0 or 10, and its
// diameter is 10*sqrt(3) = 17.32050807568877 to 1e-12.

#include <basis/TriangulationBase.h>
#include <basis/TriangulationDealiiSerial.h>
#include <basis/CellMappingBase.h>
#include <basis/LinearCellMappingDealii.h>
#include <utils/Point.h>
#include <utils/TypeConfig.h>
#include <vector>
#include <string>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <iostream>
#include <utils/Exceptions.h>
#include <memory>

void
printVertices(const std::vector<dftefe::utils::Point> &points)
{
  const unsigned int N = points.size();
  for (unsigned int i = 0; i < N; ++i)
    std::cout << points[i][0] << "\t" << points[i][1] << "\t" << points[i][2]
              << std::endl;
}

int
main()
{
  std::shared_ptr<dftefe::basis::TriangulationBase> triangulationBase =
    std::make_shared<dftefe::basis::TriangulationDealiiSerial<3>>();

  std::vector<dftefe::size_type>    subdivisions = {1, 1, 1};
  std::vector<bool>                 isPeriodicFlags(3, false);
  std::vector<dftefe::utils::Point> domainVectors(3,
                                                  dftefe::utils::Point(3, 0.0));
  domainVectors[0][0] = 10.0;
  domainVectors[1][1] = 10.0;
  domainVectors[2][2] = 10.0;
  triangulationBase->initializeTriangulationConstruction();
  triangulationBase->createUniformParallelepiped(subdivisions,
                                                 domainVectors,
                                                 isPeriodicFlags);
  triangulationBase->finalizeTriangulationConstruction();
  std::cout << triangulationBase->nLocalCells() << std::endl;

  // run test
  bool testPass = false;
  {
    const unsigned int nLocalCellsExpected  = 1;
    const unsigned int nVerticesExpected    = 8;
    const double       domainLengthExpected = 10.0;
    const double       diameterExpected     = 10.0 * std::sqrt(3.0);
    const double       tolerance            = 1e-12;

    bool verticesMatch = true;
    bool diametersMatch = true;

    dftefe::basis::TriangulationBase::TriangulationCellIterator it =
      triangulationBase->beginLocal();
    unsigned int iCell = 0;
    for (; it != triangulationBase->endLocal(); ++it)
      {
        std::cout << "Printing for iCell: " << iCell << std::endl;
        std::vector<dftefe::utils::Point> points(0,
                                                 dftefe::utils::Point(3, 0.0));
        (*it)->getVertices(points);
        printVertices(points);

        if (points.size() != nVerticesExpected)
          verticesMatch = false;

        for (unsigned int i = 0; i < points.size(); ++i)
          {
            for (unsigned int j = 0; j < 3; ++j)
              {
                if (std::abs(points[i][j]) >= tolerance &&
                    std::abs(points[i][j] - domainLengthExpected) >= tolerance)
                  verticesMatch = false;
              }
          }

        if (std::abs((*it)->diameter() - diameterExpected) >= tolerance)
          diametersMatch = false;

        iCell++;
      }

    std::cout << std::setprecision(16)
              << "cells " << triangulationBase->nLocalCells() << " expected "
              << nLocalCellsExpected << ", cells visited " << iCell
              << ", vertices match " << verticesMatch
              << ", diameters match " << diametersMatch << " (expected "
              << diameterExpected << ")\n";

    if (triangulationBase->nLocalCells() == nLocalCellsExpected &&
        iCell == nLocalCellsExpected &&
        verticesMatch &&
        diametersMatch)
      testPass = true;
    else
      testPass = false;
  }

  std::cout << " test status = " << testPass << "\n" << std::flush;

  return testPass ? 0 : 1;
}
