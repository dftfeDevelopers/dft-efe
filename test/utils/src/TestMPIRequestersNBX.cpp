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
 * @author Bikash Kanungo
 */
// What is tested: MPIRequestersNBX, which discovers at runtime which ranks
// are sending to this one. Rank 0 writes a random 0/1 interaction matrix,
// every rank reads it, and row i of that matrix is rank i's target list.

// Passes if: the requesting ranks NBX reports match the ones column i of
// the matrix implies, both in count and, after sorting, element by element.
// The matrix is the independent answer here: it is written before NBX runs
// and never consulted by it. All integer, so no tolerance. The verdict is
// reduced across ranks, since NBX is only correct if every rank agrees.


#include <utils/TypeConfig.h>
#include <utils/Exceptions.h>
#include <utils/MPITypes.h>
#include <utils/MPIWrapper.h>
#include <utils/MPIRequestersNBX.h>

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <algorithm>


// Returns true if s is a number else false
bool isNumber(const std::string& s)
{
  int N = s.size();
  std::string scopy(s);
  if (s[0]=='-' || s[0]=='+')
    scopy = s.substr(1,N);

  return !scopy.empty() && std::find_if(scopy.begin(), 
      scopy.end(), [](unsigned char c) { return !std::isdigit(c); }) == scopy.end();
}

void readMatrix(std::vector<std::vector<int> > & mat, 
    const std::string fileName)
{    
  std::ifstream readFile;
  std::string readLine;
  readFile.open(fileName.c_str());
  assert(readFile.is_open());
  while(getline(readFile, readLine))
  {
    if(!readLine.empty())
    {
      std::vector<int> rowVals(0);
      std::istringstream lineString(readLine);
      std::string word;
      while(lineString >> word)
      {
	if(isNumber(word))
	{
	  rowVals.push_back(std::stoi(word));
	}
	else
	  dftefe::utils::throwException(false, "Undefined behavior. Value: " + 
	      word + " read in file " + fileName +  " is not an integer");
      }
      mat.push_back(rowVals);
    }
    else
      dftefe::utils::throwException(false, "Empty line found in file" + fileName); 
  }
  readFile.close();
}

int main()
{
#ifdef DFTEFE_WITH_MPI

  bool allChecksPass = true;
  
  // initialize the MPI environment
  dftefe::utils::mpi::MPIInit(NULL, NULL);

  // Get the number of processes
  int numProcs;
  dftefe::utils::mpi::MPICommSize(dftefe::utils::mpi::MPICommWorld, &numProcs);

  // Get the rank of the process
  int rank;
  dftefe::utils::mpi::MPICommRank(dftefe::utils::mpi::MPICommWorld, &rank);

  // for rank 0 write an NxN (N=numProcs) matrix
  // where the entries are either 0 or 1
  // Later on this matrix will be read by all the ranks
  std::string fileName = "MPIInteractionMatrix";
  if(rank == 0)
  {
    std::ofstream file;
    file.open(fileName.c_str());

    // randomly entries of A to 0 or 1 
    for(unsigned int i = 0; i < numProcs; ++i)
    {
      for(unsigned int j = 0; j < numProcs; ++j)
      {
	int val = rand()%2; 
	file << val << " ";	
      }
      file << std::endl;
    }
    file.close();
  }

  //
  // Let all processors wait so that the MPIInteractionMatrix 
  // file is available for all to read
  //
  dftefe::utils::mpi::MPIBarrier(dftefe::utils::mpi::MPICommWorld);

  // read the matrix from file MPIInteractionMatrix 
  std::vector<std::vector<int>> A(0);
  readMatrix(A, fileName);

  //
  // sanity checks for the size of A
  //
  int numRows = A.size();
  std::string errMsg =  "The number of rows (i.e.," + std::to_string(numRows) + 
    ") of matrix A does not match the number of processors (i.e., " + 
    std::to_string(numProcs) +")";
  dftefe::utils::throwException(numRows==numProcs, errMsg);

  for(unsigned int i = 0; i < numProcs; ++i)
  {
    int numCols= A[i].size();
    errMsg = "The number of cols (i.e.," + std::to_string(numCols) + ") in the "
      + std::to_string(i) + " row of matrix A does not match the number " 
      " of processors (i.e., " + std::to_string(numProcs) +")";
    dftefe::utils::throwException(numCols==numProcs, errMsg);
  }

  // 
  // Store the target IDs  and the requesting IDs 
  // for the current rank.
  // The target IDs are those entries in the i-th 
  // row, where i is the rank of the current processor,
  // for which A_ij are 1
  //
  // The requesting IDs are those entries in the i-th 
  // column, where i is the rank of the current processor,
  // for which A_ji are 1
  //
  std::vector<dftefe::size_type> targetIDs(0); 
  std::vector<dftefe::size_type> requestingIDs(0); 
  for(unsigned int i = 0; i < numProcs; ++i)
  {
    if(A[rank][i] == 1)
      targetIDs.push_back(i);

    if(A[i][rank] == 1)
      requestingIDs.push_back(i);
  }
  int numRequestingIDs = requestingIDs.size();

  dftefe::utils::mpi::MPIRequestersNBX mpiRequestersNBX(targetIDs, dftefe::utils::mpi::MPICommWorld);
  std::vector<dftefe::size_type> requestingIDsFromNBX = 
    mpiRequestersNBX.getRequestingRankIds();
  int numRequestingIDsNBX = requestingIDsFromNBX.size();
  errMsg = "Mismatch in the number of requesting IDs expected(i.e.," + 
    std::to_string(numRequestingIDs) + ") and the number of requesting IDs" 
    " returned by MPIRequestersNBX (i.e.," + 
    std::to_string(numRequestingIDsNBX) + ") for rank " + std::to_string(rank); 
  if (!(numRequestingIDs==numRequestingIDsNBX))
  {
    std::cout << errMsg << "\n";
    allChecksPass = false;
  }

  //
  // to compare requestingIDs and requestingIDsFromNBX sort them 
  // and then compare element wise
  std::sort(requestingIDs.begin(), requestingIDs.end());
  std::sort(requestingIDsFromNBX.begin(), requestingIDsFromNBX.end());
  std::string s1="";
  std::string s2="";
  for(unsigned int i = 0; i < numRequestingIDs; ++i)
  {
    s1 += std::to_string(requestingIDs[i]) + " ";
    s2 += std::to_string(requestingIDsFromNBX[i]) + " ";
  }
  std::cout << "Requesting IDs expected for rank " +  std::to_string(rank) + ": " 
    + s1 << std::endl;
  std::cout << "Requesting IDs from NBX for rank " +  std::to_string(rank) + ": " 
    + s2 << std::endl;
  bool match = (requestingIDs==requestingIDsFromNBX);
  errMsg = "Mismatch of requesting IDs in rank " + std::to_string(rank) + 
    ". \n Expected Requesting IDs: " + s1 + "\n NBX Requesting IDs: " +  s2;
  if (!(match))
  {
    std::cout << errMsg << "\n";
    allChecksPass = false;
  }

  // Finalize the MPI environment 

  // run test
  bool testPass = false;
  {
    // a rank that fails locally must fail the whole test, so the flag is
    // reduced over every rank before it is used
    int localPass  = allChecksPass ? 1 : 0;
    int globalPass = 0;
    dftefe::utils::mpi::MPIAllreduce<dftefe::utils::MemorySpace::HOST>(
      &localPass,
      &globalPass,
      1,
      dftefe::utils::mpi::MPIInt,
      dftefe::utils::mpi::MPIMin,
      dftefe::utils::mpi::MPICommWorld);

    std::cout << "local checks pass " << allChecksPass
              << ", all ranks pass " << globalPass << "\n";

    if (globalPass == 1)
      testPass = true;
    else
      testPass = false;
  }

  std::cout << " test status = " << testPass << "\n" << std::flush;

  dftefe::utils::mpi::MPIFinalize();
  return testPass ? 0 : 1;
#else
  return 0;
#endif
}
