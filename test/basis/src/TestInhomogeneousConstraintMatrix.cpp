// What is tested: interpolation of a known polynomial onto quadrature
// points through an inhomogeneous constraint matrix, where constrained
// nodes carry a prescribed nonzero value.

// Passes if: every quadrature value matches the analytic polynomial to
// 1e-8. The polynomial is of degree feDegree, so it lies exactly in the FE
// space and interpolation is exact; the bound covers arithmetic only. The
// inhomogeneity is the point: dropping it leaves the boundary wrong.

#include <linearAlgebra/MultiVector.h>
#include <basis/TriangulationBase.h>
#include <basis/TriangulationDealiiSerial.h>
#include <basis/CellMappingBase.h>
#include <basis/LinearCellMappingDealii.h>
#include <basis/CFEBasisDofHandlerDealii.h>
#include <basis/CFEConstraintsLocalDealii.h>
#include <basis/CFEBasisDataStorageDealii.h>
#include <basis/FEBasisOperations.h>
#include <basis/FEBasisManager.h>
#include <quadrature/QuadratureAttributes.h>
#include <quadrature/QuadratureRuleGauss.h>
#include <utils/Point.h>
#include <utils/TypeConfig.h>
#include <utils/MemorySpaceType.h>
#include <utils/MemoryStorage.h>
#include <vector>
#include <memory>

#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/dofs/dof_tools.h>
#include <utils/MPIWrapper.h>

#include <iostream>

double interpolatePolynomial (double x_coord, double y_coord, double z_coord)
{
  double result = 1;
  result = (x_coord)*(x_coord );
  result *= ((y_coord)*(y_coord));
  result *= ((z_coord)*(z_coord ));

  return result;

}

 class InterpolatePolynomialFunction : public dftefe::utils::ScalarSpatialFunctionReal
  {
    public:
    InterpolatePolynomialFunction(){}

    double
    operator()(const dftefe::utils::Point &point) const
    {
      return interpolatePolynomial(point[0], point[1], point[2]);
    }

    std::vector<double>
    operator()(const std::vector<dftefe::utils::Point> &points) const
    {
      std::vector<double> ret(0);
      ret.resize(points.size());
      for (unsigned int i = 0 ; i < points.size() ; i++)
      {
        ret[i] = interpolatePolynomial(points[i][0], points[i][1], points[i][2]);
      }
      return ret;
    }
  };

int main()
{

  std::cout<<" Entering test constraint matrix\n";

  // the library needs a communicator even here, so MPI is brought up before
  // anything that reaches it
  int mpiInitFlag = 0;
  dftefe::utils::mpi::MPIInitialized(&mpiInitFlag);
  if(!mpiInitFlag)
  {
    dftefe::utils::mpi::MPIInit(NULL, NULL);
  }
  // Set up linAlgcontext

  std::shared_ptr<dftefe::linearAlgebra::LinAlgOpContext
    <dftefe::utils::MemorySpace::HOST>> linAlgOpContext =
    std::make_shared<dftefe::linearAlgebra::LinAlgOpContext
    <dftefe::utils::MemorySpace::HOST>>(0);
    
  // Set up Triangulation
  const unsigned int dim = 3;
  std::shared_ptr<dftefe::basis::TriangulationBase> triangulationBase =
    std::make_shared<dftefe::basis::TriangulationDealiiSerial<dim>>();
  std::vector<dftefe::size_type>         subdivisions = {5, 5, 5};
  std::vector<bool>                 isPeriodicFlags(dim, false);
  std::vector<dftefe::utils::Point> domainVectors(dim,
                                                  dftefe::utils::Point(dim, 0.0));


  double xmin = 1.0;
  double ymin = 1.0;
  double zmin = 1.0;

  domainVectors[0][0] = xmin;
  domainVectors[1][1] = ymin;
  domainVectors[2][2] = zmin;

  // initialize the triangulation
  triangulationBase->initializeTriangulationConstruction();
  triangulationBase->createUniformParallelepiped(subdivisions,
                                                 domainVectors,
                                                 isPeriodicFlags);
  //triangulationBase->finalizeTriangulationConstruction();

  auto triaCellIter = triangulationBase->beginLocal();
  
  for( ; triaCellIter != triangulationBase->endLocal(); triaCellIter++)
  {
    dftefe::utils::Point centerPoint(dim, 0.0); 
    (*triaCellIter)->center(centerPoint);
    double dist = (centerPoint[0] - 2.5)* (centerPoint[0] - 2.5);  
    dist += (centerPoint[1] - 2.5)* (centerPoint[1] - 2.5);
    dist += (centerPoint[2] - 2.5)* (centerPoint[2] - 2.5);
    dist = std::sqrt(dist); 
    if ( (centerPoint[0] < 1.0) || (dist < 1.0) )
    {
     (*triaCellIter)->setRefineFlag();
    }
  }
 
  triangulationBase->executeCoarseningAndRefinement();
  triangulationBase->finalizeTriangulationConstruction();

  // initialize the basis Manager

  unsigned int feDegree = 2;

  std::shared_ptr<const dftefe::basis::FEBasisDofHandler<double, dftefe::utils::MemorySpace::HOST,dim>> basisDofHandler =  
   std::make_shared<dftefe::basis::CFEBasisDofHandlerDealii<double, dftefe::utils::MemorySpace::HOST,dim>>(triangulationBase, feDegree);

  // Set up the quadrature rule
  unsigned int num1DGaussSize =4;

  dftefe::quadrature::QuadratureRuleAttributes quadAttr(dftefe::quadrature::QuadratureFamily::GAUSS,true,num1DGaussSize);

  dftefe::basis::BasisStorageAttributesBoolMap basisAttrMap;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreValues] = true;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreGradient] = false;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreHessian] = false;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreOverlap] = false;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreGradNiGradNj] = false;
  basisAttrMap[dftefe::basis::BasisStorageAttributes::StoreJxW] = false;

  // Set up the FE Basis Data Storage
  std::shared_ptr<dftefe::basis::BasisDataStorage<double, dftefe::utils::MemorySpace::HOST>> feBasisData =
    std::make_shared<dftefe::basis::CFEBasisDataStorageDealii<double, double, dftefe::utils::MemorySpace::HOST,dim>>
    (basisDofHandler, quadAttr, basisAttrMap, *linAlgOpContext);

  // // evaluate basis data
  feBasisData->evaluateBasisData(quadAttr, basisAttrMap);

  std::shared_ptr<const dftefe::utils::ScalarSpatialFunctionReal>
  interppolyFunction = std::make_shared<InterpolatePolynomialFunction>();

  // // Set up BasisManager
  std::shared_ptr<const dftefe::basis::BasisManager<double, dftefe::utils::MemorySpace::HOST>> basisManager =
    std::make_shared<dftefe::basis::FEBasisManager<double, double, dftefe::utils::MemorySpace::HOST,dim>>
    (basisDofHandler, interppolyFunction);

  // Set up basis Operations
  dftefe::basis::FEBasisOperations<double, double, dftefe::utils::MemorySpace::HOST,dim> feBasisOp(feBasisData,50);

  // set up Field

  dftefe::linearAlgebra::MultiVector<double,
    dftefe::utils::MemorySpace::HOST> fieldData(
    basisManager->getMPIPatternP2P(), linAlgOpContext, 1, double());


  //populate the value of the Field

  dftefe::size_type numLocallyOwnedCells  = basisDofHandler->nLocallyOwnedCells();
  auto itField  = fieldData.begin();
  dftefe::utils::Point nodeLoc(dim,0.0);
  dftefe::size_type nodeCount = 0; 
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

            *(itField + localId )  = interpolatePolynomial ( nodeLoc[0], nodeLoc[1], nodeLoc[2]);
           //std::cout<<"UnConstrianed id = "<<globalId;
         }
         else
         {
           dftefe::size_type localId = basisManager->globalToLocalIndex(globalId) ;
            basisManager->getBasisCenters(localId,nodeLoc);
           //std::cout<<"Constrained id = "<<globalId;
         }
          nodeCount++;
        }
    }



  // update the ghost values before calling apply Constraints
  // For a serial run, updating ghost values has no effect

  fieldData.updateGhostValues();
  // evaluate at the hanging nodes
  basisManager->getConstraints().distributeParentToChild(
    fieldData, fieldData.getNumberComponents());

  for (unsigned int i = 0 ; i < fieldData.locallyOwnedSize() ; i++)
  {
    //std::cout << "data[" <<i<<"] : "<< *(fieldData.data()+i) << ",";
  }

/*
  for (dftefe::size_type iCell = 0; iCell < numLocallyOwnedCells ; iCell++)
    {
      std::vector<dftefe::global_size_type> cellGlobalNodeIds;
      basisDofHandler->getCellDofsGlobalIds(iCell, cellGlobalNodeIds);

      for ( dftefe::size_type iNode = 0 ; iNode < cellGlobalNodeIds.size() ; iNode++)
        {
          dftefe::global_size_type globalId = cellGlobalNodeIds[iNode];
          if( !basisManager->getConstraints().isConstrained(globalId))
          {
            dftefe::size_type localId = basisManager->globalToLocalIndex(globalId) ;

           std::cout<<"id = "<<nodeCount<<" local = "<<localId<<" inConsVal = "<<*(itField + localId )<<"\n";
          }
          nodeCount++;
        }
    }

*/
  // create the quadrature Value Container

  std::shared_ptr<dftefe::quadrature::QuadratureRule> quadRule =
    std::make_shared<dftefe::quadrature::QuadratureRuleGauss>(dim, num1DGaussSize);

  dftefe::basis::LinearCellMappingDealii<dim> linearCellMappingDealii;

  std::shared_ptr<dftefe::quadrature::QuadratureRuleContainer> quadRuleContainer = 
    std::make_shared<dftefe::quadrature::QuadratureRuleContainer>
      ( quadAttr, quadRule, triangulationBase, linearCellMappingDealii);

  dftefe::quadrature::QuadratureValuesContainer<double, dftefe::utils::MemorySpace::HOST> quadValuesContainer(quadRuleContainer, 1);


  // Interpolate the nodal data to the quad points
  feBasisOp.interpolate( fieldData, *basisManager, quadValuesContainer);


  const std::vector<dftefe::utils::Point> & locQuadPoints = quadRuleContainer->getRealPoints();

  // run test
  const double interpolationTolerance = 1e-8;

  bool testPass = true;
  dftefe::size_type count = 0;
  for( auto it  = quadValuesContainer.begin() ; it != quadValuesContainer.end() ; it++ )
    {
      double xLoc = locQuadPoints[count][0];
      double yLoc = locQuadPoints[count][1];
      double zLoc = locQuadPoints[count][2];

      double analyticValue = interpolatePolynomial (xLoc, yLoc, zLoc);

      if ( std::abs((*it) - analyticValue) > interpolationTolerance )
        {
         std::cout<<" id = "<<count <<" x = "<<xLoc<<" y  = "<<yLoc<<" z = "<<zLoc<<" analVal = "<<analyticValue<<" interValue = "<<(*it)<<"\n";
         testPass = false;
	      } 
      count++;
    }

  std::cout<<" test status = "<<testPass<<"\n";

  int mpiFinalFlag = 0;
  dftefe::utils::mpi::MPIFinalized(&mpiFinalFlag);
  if(!mpiFinalFlag)
  {
    dftefe::utils::mpi::MPIFinalize();
  }

  return testPass ? 0 : 1;
}
