// What is tested: a Poisson solve with inhomogeneous dirichlet data on a
// classical basis, two components, for rho = 1 in each with the analytic
// potential -(x^2+y^2+z^2)/6, which satisfies -laplacian V = rho.

// Passes if: the largest relative L2 error over the components is within
// 1e-8. The potential is quadratic and feDegree is 3, so it lies in the FE
// space exactly; what is left is the CG tolerance. Both components carry
// the same field, so both must meet the bound.

#include <basis/TriangulationBase.h>
#include <basis/TriangulationDealiiParallel.h>
#include <basis/CellMappingBase.h>
#include <basis/LinearCellMappingDealii.h>
#include <basis/CFEBasisDofHandlerDealii.h>
#include <basis/CFEBasisDataStorageDealii.h>
#include <basis/FEBasisOperations.h>
#include <basis/CFEConstraintsLocalDealii.h>
#include <basis/FEBasisManager.h>
#include <quadrature/QuadratureAttributes.h>
#include <quadrature/QuadratureRuleGauss.h>
#include <quadrature/QuadratureRuleContainer.h>
#include <quadrature/QuadratureValuesContainer.h>
#include <basis/FECellWiseDataOperations.h>
#include <utils/Point.h>
#include <utils/TypeConfig.h>
#include <utils/MemorySpaceType.h>
#include <utils/MemoryStorage.h>
#include <vector>
#include <cmath>
#include <memory>
#include <linearAlgebra/MultiVector.h>
#include <linearAlgebra/LinearSolverFunction.h>
#include <electrostatics/PoissonLinearSolverFunctionFE.h>
#include <linearAlgebra/LinearAlgebraProfiler.h>
#include <linearAlgebra/CGLinearSolver.h>

#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/dofs/dof_tools.h>

#include <iostream>
#include <iomanip>
#include <sstream>
#include <utils/Exceptions.h>

// operator - nabla^2 in weak form
// operand - V_H
// memoryspace - HOST

double rho(double x, double y, double z, dftefe::size_type comp)
{
  // The function should have inhomogeneous dirichlet BC
    return (2*((y)*(y-5)*(z)*(z-5))/6.0 + 2*((x)*(x-5)*(z)*(z-5))/6.0 + 2*((x)*(x-5)*(y)*(y-5))/6.0)*(comp+1);
}

double potential(double x, double y, double z, dftefe::size_type comp)
{
  // The function should have inhomogeneous dirichlet BC
    return -((x)*(x-5)*(y)*(y-5)*(z)*(z-5))*(comp+1)/6.0;
}

int main()
{

  std::cout<<" Entering test poisson problem classical \n";

  // Required to solve : \nabla^2 V_H = g(r,r_c) Solve using CG in linearAlgebra
  // In the weak form the eqn is:
  // (N_i,N_j)*V_H = (N_i, g(r,r_c))
  // Input to CG are : linearSolverFnction. Reqd to create a derived class of the base.
  // For the nabla : LaplaceOperatorContextFE to get \nabla^2(A)*x = y

  //initialize MPI

  int mpiInitFlag = 0;
  dftefe::utils::mpi::MPIInitialized(&mpiInitFlag);
  if(!mpiInitFlag)
  {
    dftefe::utils::mpi::MPIInit(NULL, NULL);
  }

  dftefe::utils::mpi::MPIComm comm = dftefe::utils::mpi::MPICommWorld;

  std::shared_ptr<dftefe::linearAlgebra::LinAlgOpContext
    <dftefe::utils::MemorySpace::HOST>> linAlgOpContext =
    std::make_shared<dftefe::linearAlgebra::LinAlgOpContext
    <dftefe::utils::MemorySpace::HOST>>(0);

  // Set up Triangulation
  const unsigned int dim = 3;
    std::shared_ptr<dftefe::basis::TriangulationBase> triangulationBase =
        std::make_shared<dftefe::basis::TriangulationDealiiParallel<dim>>(comm);
  std::vector<dftefe::size_type>         subdivisions = {5, 5, 5};
  std::vector<bool>                 isPeriodicFlags(dim, false);
  std::vector<dftefe::utils::Point> domainVectors(dim,
                                                  dftefe::utils::Point(dim, 0.0));

  double xmax = 5.0;
  double ymax = 5.0;
  double zmax = 5.0;
  unsigned int numComponents = 2;
  dftefe::size_type maxIter = 2e5;
  double absoluteTol = 1e-10;
  double relativeTol = 1e-12;
  double divergenceTol = 1e10;

  domainVectors[0][0] = xmax;
  domainVectors[1][1] = ymax;
  domainVectors[2][2] = zmax;

  // initialize the triangulation
  triangulationBase->initializeTriangulationConstruction();
  triangulationBase->createUniformParallelepiped(subdivisions,
                                                 domainVectors,
                                                 isPeriodicFlags);
  triangulationBase->finalizeTriangulationConstruction();

  auto triaCellIter = triangulationBase->beginLocal();
  
  for( ; triaCellIter != triangulationBase->endLocal(); triaCellIter++)
  {
    dftefe::utils::Point centerPoint(dim, 0.0); 
    (*triaCellIter)->center(centerPoint);
    double dist = (centerPoint[0] - 2.5)* (centerPoint[0] - 2.5);  
    dist += (centerPoint[1] - 2.5)* (centerPoint[1] - 2.5);
    dist += (centerPoint[2] - 2.5)* (centerPoint[2] - 2.5);
    dist = std::sqrt(dist); 
    if ( (dist < 1.0) )
    {
     (*triaCellIter)->setRefineFlag();
    }
  }
 
  triangulationBase->executeCoarseningAndRefinement();
  triangulationBase->finalizeTriangulationConstruction();

  // initialize the basis Manager

  unsigned int feDegree = 3;

  std::shared_ptr<const dftefe::basis::FEBasisDofHandler<double, dftefe::utils::MemorySpace::HOST,dim>> basisDofHandler =  
   std::make_shared<dftefe::basis::CFEBasisDofHandlerDealii<double, dftefe::utils::MemorySpace::HOST,dim>>(triangulationBase, feDegree, comm);

  std::map<dftefe::global_size_type, dftefe::utils::Point> dofCoords;
  basisDofHandler->getBasisCenters(dofCoords);

  std::cout << "Locally owned cells : " <<basisDofHandler->nLocallyOwnedCells() << "\n";
  std::cout << "Total Number of dofs : " << basisDofHandler->nGlobalNodes() << "\n";

  // Set up the quadrature rule
  unsigned int num1DGaussSize = 4;

  dftefe::quadrature::QuadratureRuleAttributes quadAttr(dftefe::quadrature::QuadratureFamily::GAUSS,true,num1DGaussSize);

  dftefe::basis::BasisStorageAttributesBoolMap basisAttrMap;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreGradient] = true;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreGradNiGradNj] = true;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreJxW] = true;
  
  // Set up the FE Basis Data Storage
  std::shared_ptr<dftefe::basis::FEBasisDataStorage<double, dftefe::utils::MemorySpace::HOST>> feBasisData =
    std::make_shared<dftefe::basis::CFEBasisDataStorageDealii<double, double, dftefe::utils::MemorySpace::HOST,dim>>
    (basisDofHandler, quadAttr, basisAttrMap, *linAlgOpContext);

  // evaluate basis data
  feBasisData->evaluateBasisData(quadAttr, basisAttrMap);

  // // Set up BasisManager
  std::shared_ptr<const dftefe::basis::FEBasisManager<double, double, dftefe::utils::MemorySpace::HOST,dim>> basisManager =
    std::make_shared<dftefe::basis::FEBasisManager<double, double, dftefe::utils::MemorySpace::HOST,dim>>
    (basisDofHandler);

  // Set up basis Operations
  dftefe::basis::FEBasisOperations<double, double, dftefe::utils::MemorySpace::HOST,dim> feBasisOp(feBasisData,50);

  // set up MPIPatternP2P for the constraints
  auto mpiPatternP2PPotential = basisManager->getMPIPatternP2P();

  // set up different multivectors - rho, vh with inhomogeneous BC, vh
  std::shared_ptr<dftefe::linearAlgebra::MultiVector<double, dftefe::utils::MemorySpace::HOST>>
   vh = std::make_shared<
    dftefe::linearAlgebra::MultiVector<double, dftefe::utils::MemorySpace::HOST>>(
      mpiPatternP2PPotential, linAlgOpContext, numComponents, double());

  std::shared_ptr<dftefe::linearAlgebra::MultiVector<double, dftefe::utils::MemorySpace::HOST>>
   solution = std::make_shared<
    dftefe::linearAlgebra::MultiVector<double, dftefe::utils::MemorySpace::HOST>>(
      mpiPatternP2PPotential, linAlgOpContext, numComponents, double());

  solution->setValue(0);

  //populate the value of the Potential at the nodes for the analytic expressions
  auto numLocallyOwnedCells  = basisDofHandler->nLocallyOwnedCells();
  auto itField  = vh->begin();
  dftefe::utils::Point nodeLoc(dim,0.0);
  for (dftefe::size_type iCell = 0; iCell < numLocallyOwnedCells ; iCell++)
    {
      // get cell dof global ids
      std::vector<dftefe::global_size_type> cellGlobalNodeIds;
      basisDofHandler->getCellDofsGlobalIds(iCell, cellGlobalNodeIds);

      // loop over nodes of a cell
      for ( dftefe::size_type iNode = 0 ; iNode < cellGlobalNodeIds.size() ; iNode++)
        {
          // If node not constrained then get the local id and coordinates of the node
          dftefe::global_size_type globalId = cellGlobalNodeIds[iNode];
         if( !basisManager->getConstraints().isConstrained(globalId))
         {
            dftefe::size_type localId = basisManager->globalToLocalIndex(globalId) ;
            basisManager->getBasisCenters(localId,nodeLoc);
            for( dftefe::size_type iComp = 0 ; iComp < numComponents ; iComp++)
              *(itField + localId * numComponents + iComp )  = potential(nodeLoc[0], nodeLoc[1], nodeLoc[2], iComp);
         }
        }
    }

  // update the ghost values before calling apply Constraints
  // For a serial run, updating ghost values has no effect

  vh->updateGhostValues();
  basisManager->getConstraints().distributeParentToChild(*vh, numComponents);

  // create the quadrature Value Container

  std::shared_ptr<dftefe::quadrature::QuadratureRule> quadRule =
    std::make_shared<dftefe::quadrature::QuadratureRuleGauss>(dim, num1DGaussSize);

  dftefe::basis::LinearCellMappingDealii<dim> linearCellMappingDealii;
  std::shared_ptr<const dftefe::quadrature::QuadratureRuleContainer> quadRuleContainer =  
                feBasisData->getQuadratureRuleContainer();

  dftefe::quadrature::QuadratureValuesContainer<double, dftefe::utils::MemorySpace::HOST> quadValuesContainer(quadRuleContainer, numComponents);

  for(dftefe::size_type i = 0 ; i < quadValuesContainer.nCells() ; i++)
  {
    // within a cell the storage is quadrature point major, component minor
    std::vector<double> a(quadRuleContainer->nCellQuadraturePoints(i) *
                          numComponents);
    for(dftefe::size_type iComp = 0 ; iComp < numComponents ; iComp ++)
    {
      dftefe::size_type quadId = 0;
      for (auto j : quadRuleContainer->getCellRealPoints(i))
      {
        a[quadId*numComponents + iComp] = rho( j[0], j[1], j[2], iComp);
        quadId = quadId + 1;
      }
    }
    double *b = a.data();
    quadValuesContainer.setCellValues<dftefe::utils::MemorySpace::HOST>(i, b);
  }

  std::shared_ptr<dftefe::linearAlgebra::LinearSolverFunction<double,
                                                   double,
                                                   dftefe::utils::MemorySpace::HOST>> linearSolverFunction =
    std::make_shared<dftefe::electrostatics::PoissonLinearSolverFunctionFE<double,
                                                   double,
                                                   dftefe::utils::MemorySpace::HOST,
                                                   dim>>
                                                   (basisManager,
                                                    feBasisData,
                                                    feBasisData,
                                                    quadValuesContainer,
                                                    dftefe::linearAlgebra::PreconditionerType::JACOBI ,
                                                    linAlgOpContext,
                                                    50,
                                                    numComponents);

  dftefe::linearAlgebra::LinearAlgebraProfiler profiler;

  std::shared_ptr<dftefe::linearAlgebra::LinearSolverImpl<double,
                                                   double,
                                                   dftefe::utils::MemorySpace::HOST>> CGSolve =
    std::make_shared<dftefe::linearAlgebra::CGLinearSolver<double,
                                                   double,
                                                   dftefe::utils::MemorySpace::HOST>>
                                                   ( maxIter,
                                                  absoluteTol,
                                                  relativeTol,
                                                  divergenceTol,
                                                  profiler);

  CGSolve->solve(*linearSolverFunction);

  linearSolverFunction->getSolution(*solution);

  for(dftefe::size_type iComp = 0 ; iComp < numComponents ; iComp ++)
  {
    std::cout<<"solution norm: "<<solution->l2Norms()[iComp]<<", potential analytical norm: "<<vh->l2Norms()[iComp]<<"\n";
  }

  std::shared_ptr<dftefe::linearAlgebra::MultiVector<double, dftefe::utils::MemorySpace::HOST>>
   error = std::make_shared<
    dftefe::linearAlgebra::MultiVector<double, dftefe::utils::MemorySpace::HOST>>(
      mpiPatternP2PPotential, linAlgOpContext, numComponents, double());

  std::vector<double> ones(0);
  ones.resize(numComponents, (double)1.0);
  std::vector<double> nOnes(0);
  nOnes.resize(numComponents, (double)-1.0);

  dftefe::linearAlgebra::add(ones, *solution, nOnes, *vh, *error);

  double maxRelativeError = 0.0;
  dftefe::size_type maxRelativeErrorComp = 0;
  for(dftefe::size_type iComp = 0 ; iComp < numComponents ; iComp ++)
  {
    double relativeError = error->l2Norms()[iComp] / vh->l2Norms()[iComp];
    if(relativeError > maxRelativeError)
    {
      maxRelativeError = relativeError;
      maxRelativeErrorComp = iComp;
    }
  }

  std::ostringstream relativeErrorMsg;
  relativeErrorMsg << std::setprecision(16)
    << "The solve does not match the analytic potential. Largest relative "
    << "error is " << maxRelativeError << " at component "
    << maxRelativeErrorComp;
  std::cout << relativeErrorMsg.str() << "\n" << std::flush;
  // run test
  bool testPass = false;
  {
    // potential is -(x^2+y^2+z^2)/6, a quadratic, and feDegree is 3, so it
    // lies in the FE space exactly. What is left is the CG tolerance rather
    // than discretisation error, which is why this bound is tight.
    const double relativeL2ErrorExpected  = 0.0;
    const double relativeL2ErrorTolerance = 1e-8;

    if (std::abs(maxRelativeError - relativeL2ErrorExpected) <
        relativeL2ErrorTolerance)
      testPass = true;
    else
      testPass = false;
  }

  std::cout << " test status = " << testPass << "\n"
            << std::flush;


//  for (unsigned int i = 0 ; i < solution->locallyOwnedSize() ; i++)
//   {
//     if(std::abs(*(solution->data()+i) - *(vh->data()+i)) > 0.5)
//     {
//       basisManager->getBasisCenters(i,nodeLoc);
//       std::cout << "solution[" <<i<<"] : "<< *(solution->data()+i) << ","<<"exact["<<i<<"] : "<<*(vh->data()+i)<<" ("<<nodeLoc[0]<< " ,"<<nodeLoc[1]<< " ,"<<nodeLoc[1]<< " ," <<")\n";
//     }
//   }


  // for (dftefe::size_type iCell = 0; iCell < numLocallyOwnedCells ; iCell++)
  //   {
  //     // get cell dof global ids
  //     std::vector<dftefe::global_size_type> cellGlobalNodeIds;
  //     basisDofHandler->getCellDofsGlobalIds(iCell, cellGlobalNodeIds);

  //     // loop over nodes of a cell
  //     for ( dftefe::size_type iNode = 0 ; iNode < cellGlobalNodeIds.size() ; iNode++)
  //       {
  //         // If node not constrained then get the local id and coordinates of the node
  //         dftefe::global_size_type globalId = cellGlobalNodeIds[iNode];
  //        if( !basisManager->getConstraints().isConstrained(globalId))
  //        {
  //           dftefe::size_type localId = basisManager->globalToLocalIndex(globalId) ;
  //           basisManager->getBasisCenters(localId,nodeLoc);
  //           if(std::abs(*(solution->data()+localId) - *(vh->data()+localId)) > 0.5)
  //           {
  //             std::cout << "solution[" <<localId<<"] : "<< *(solution->data()+localId) << ","<<"exact["<<localId<<"] : "<<*(vh->data()+localId)<<" ("<<nodeLoc[0]<< " ,"<<nodeLoc[1]<< " ,"<<nodeLoc[1]<< " ," <<")\n";
  //           }
  //        }
  //       }
  //   }

  //gracefully end MPI

  int mpiFinalFlag = 0;
  dftefe::utils::mpi::MPIFinalized(&mpiFinalFlag);
  if(!mpiFinalFlag)
  {
    dftefe::utils::mpi::MPIFinalize();
  }

  return testPass ? 0 : 1;
}
