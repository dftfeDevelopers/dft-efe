// What is tested: the tk::spline cubic spline, built from the radial
// function in the RadialFunction data file and evaluated at 10000 random
// points in range. The file also times building and evaluation.

// Passes if: the spline reproduces its own data at the knots to 1e-10, and
// its analytic first derivative matches a central difference of itself to
// 1e-4. Both are properties of an interpolating cubic spline rather than
// facts about this particular data, so they hold whatever the file holds.
// The timings are written to a file and are not part of the verdict.

#include <cmath>
#include <iostream>
#include <fstream>
#include <vector>
#include <memory>
#include <iomanip>
#include <exception>
#include <algorithm>
#include <chrono>
#include "splineTK.h"

namespace {
  void readFile(std::string filename,
      std::vector<std::vector<double>> & data,
      const unsigned int numColumns)
  {

    std::vector<double> rowData(numColumns, 0.0);
    std::ifstream readFile;
    readFile.open(filename.c_str());
    std::string readLine;
    std::string word;
    int columnCount;
    if(readFile.is_open())
    {
      while (std::getline(readFile, readLine))
      {
	std::istringstream iss(readLine);

	columnCount = 0; 

	while(iss >> word && columnCount < numColumns)
	  rowData[columnCount++] = atof(word.c_str());

	data.push_back(rowData);
      }
    }
    else
    {
      throw std::invalid_argument("File: " + filename + " not found");
    }

    readFile.close();
    return;
  }
}

int main()
{

  std::string filename = "RadialFunction";
  std::vector<std::vector<double>> data(0);
  const unsigned int numColumns = 2;
  readFile(filename, data, numColumns);
  int numRows = data.size();
  const int numTestPoints = 10000;

  std::vector<double> xData(numRows,0.0);
  std::vector<double> yData(numRows,0.0);

  for (int iRow = 0; iRow < numRows; ++iRow)
  {
    xData[iRow] = data[iRow][0];
    yData[iRow] = data[iRow][1];
  }

  const double xmin = *std::min_element(xData.begin(), xData.end());
  const double xmax = *std::max_element(xData.begin(), xData.end());
  std::vector<double> testXData(numTestPoints,0.0);
  std::vector<double> testYData(numTestPoints,0.0);
  std::vector<double> testYDerData(numTestPoints,0.0);
  std::vector<double> testYSecondDerData(numTestPoints,0.0);
  for(unsigned int i = 0; i < numTestPoints; ++i)
    testXData[i] = xmin + ((1.0*std::rand())/RAND_MAX)*(xmax-xmin);

  auto start = std::chrono::high_resolution_clock::now();
  tk::spline splineTK(xData,yData);
  auto stop = std::chrono::high_resolution_clock::now();
  auto duration1 = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);

  //std::ofstream out;
  //out.open("outTKCSplineTestPoints");
  //out << std::setprecision(16);
  start = std::chrono::high_resolution_clock::now();
  for(unsigned int i = 0; i < numTestPoints; ++i)
  {
    testYData[i] = splineTK(testXData[i]);
    //out << testXData[i] << " " << testYData[i] << std::endl;
  }

  stop = std::chrono::high_resolution_clock::now();
  auto duration2 = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
  
  //std::ofstream out1;
  //out1.open("outTKCSplineDerivativeTestPoints");
  //out1 << std::setprecision(16);
  start = std::chrono::high_resolution_clock::now();
  for(unsigned int i = 0; i < numTestPoints; ++i)
  {
    testYDerData[i] = splineTK.deriv(1, testXData[i]);
    testYSecondDerData[i] = splineTK.deriv(2, testXData[i]);
    //out1 << testXData[i] << " " << testYData[i] << " " << testYDerData[i] << " " << 
    //  testYSecondDerData[i] << std::endl;
  }

  stop = std::chrono::high_resolution_clock::now();
  auto duration3 = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);
  std::ofstream outTiming;
  outTiming.open("outTimingTKCSpline");
  outTiming << "Spline building time: " << duration1.count() << " microseconds" << std::endl;
  outTiming << "Spline evaulation time for " << numTestPoints << " : " << duration2.count() << " microseconds" << std::endl;
  outTiming << "Spline derivative evaulation time for " << numTestPoints << " : " << duration3.count() << " microseconds" << std::endl;

  outTiming.close(); 
 
  //out1.close()
  //out.close();

  // run test
  bool testPass = false;
  {
    // an interpolating spline reproduces its data exactly at the knots,
    // which is its defining property and holds whatever the data is
    const double knotTolerance = 1e-10;
    // the step for the finite difference the analytic derivative is
    // checked against; the error of a central difference on a cubic is
    // h*h/6 times its third derivative, far below the bound below
    const double derivativeStep      = 1e-5;
    const double derivativeTolerance = 1e-4;

    double maxKnotError = 0.0;
    for (int iRow = 0; iRow < numRows; ++iRow)
    {
      double knotError = std::abs(splineTK(xData[iRow]) - yData[iRow]);
      if (knotError > maxKnotError)
        maxKnotError = knotError;
    }

    double maxDerivativeError = 0.0;
    for (unsigned int i = 0; i < numTestPoints; ++i)
    {
      if (testXData[i] - derivativeStep < xmin ||
          testXData[i] + derivativeStep > xmax)
        continue;

      double centralDifference =
        (splineTK(testXData[i] + derivativeStep) -
         splineTK(testXData[i] - derivativeStep)) / (2.0*derivativeStep);
      double derivativeError =
        std::abs(centralDifference - testYDerData[i]);
      if (derivativeError > maxDerivativeError)
        maxDerivativeError = derivativeError;
    }

    std::cout << std::setprecision(16)
              << "largest knot error " << maxKnotError << " tolerance "
              << knotTolerance << ", largest derivative error "
              << maxDerivativeError << " tolerance "
              << derivativeTolerance << "\n";

    if (maxKnotError < knotTolerance &&
        maxDerivativeError < derivativeTolerance)
      testPass = true;
    else
      testPass = false;
  }

  std::cout << " test status = " << testPass << "\n" << std::flush;

  return testPass ? 0 : 1;
}
