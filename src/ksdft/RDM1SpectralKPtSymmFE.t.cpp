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

#include <basis/FEBasisDofHandler.h>
#include <linearAlgebra/MultiVectorProductSpace.h>
#include <linearAlgebra/MultiVectorOps.h>
#include <utils/Exceptions.h>
#include <type_traits>


namespace dftefe
{
  namespace ksdft
  {
    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    RDM1SpectralKPtSymmFE<ValueTypeBasisData,
                          ValueTypeBasisCoeff,
                          memorySpace,
                          dim>::
      RDM1SpectralKPtSymmFE(
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<
            const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpace>>>
          &febdsAtKIBZ,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<const basis::FEBasisManager<ValueTypeBasisCoeff,
                                                      ValueTypeBasisData,
                                                      memorySpace,
                                                      dim>>> &febmAtKIBZ,
        const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData>
          &kPointsIBZ,
        std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
                                                              linAlgOpContext,
        const utils::mpi::MPIComm &                           mpiCommDomain,
        const size_type                                       cellBlockSize,
        const size_type                                       waveFuncBatchSize,
        std::shared_ptr<const basis::SpaceGroup>              spaceGroup,
        const std::map<basis::kpoint::KPointId,
                       std::vector<basis::kpoint::SymImage>> &symImagesOfKPoint,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<
            const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpace>>>
          &febdsAtSymImage,
        const std::map<
          basis::kpoint::KPointId,
          std::shared_ptr<const basis::FEBasisManager<ValueTypeBasisCoeff,
                                                      ValueTypeBasisData,
                                                      memorySpace,
                                                      dim>>> &febmAtSymImage,
        std::shared_ptr<const basis::CellMappingBase>         cellMapping,
        const double                                          paramCoordsTol,
        const SpinMode                                        spinMode,
        const bool                                            isSOC)
      : RDM1FE<ValueTypeBasisData, ValueTypeBasisCoeff, memorySpace, dim>(
          febdsAtKIBZ,
          febmAtKIBZ,
          // An irreducible k shares the weight the fold gave it with all of
          // its images, so what the inherited evaluation carries is its own
          // share and nothing downstream has to rescale.
          [&kPointsIBZ, &symImagesOfKPoint]() {
            std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> scaled;
            for (const auto &keyAndData : kPointsIBZ)
              {
                auto            iter = symImagesOfKPoint.find(keyAndData.first);
                const size_type numSymImages =
                  (iter == symImagesOfKPoint.end()) ? 1 : iter->second.size();
                scaled.emplace(
                  keyAndData.first,
                  basis::kpoint::KPointData{keyAndData.second.coord,
                                            keyAndData.second.weight /
                                              (double)numSymImages});
              }
            return scaled;
          }(),
          linAlgOpContext,
          mpiCommDomain,
          cellBlockSize,
          waveFuncBatchSize,
          spinMode,
          isSOC)
      , d_spaceGroup(spaceGroup)
      , d_symImagesOfKPoint(symImagesOfKPoint)
      , d_feDofHandlerAtKIBZ([&febdsAtKIBZ]() {
        std::map<basis::kpoint::KPointId,
                 std::shared_ptr<
                   const basis::
                     FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>>
          handlers;
        for (const auto &keyAndStorage : febdsAtKIBZ)
          handlers[keyAndStorage.first] = std::dynamic_pointer_cast<
            const basis::
              FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>(
            keyAndStorage.second->getBasisDofHandler());
        return handlers;
      }())
      , d_densCalcAtImages(nullptr)
      , d_imageSlotKPointId(basis::kpoint::KPointId())
      , d_rhoAtImage()
      , d_gradRhoAtImage()
      , d_psiAtImage(nullptr)
      , d_batchSource(nullptr)
      , d_batchSourceSmall(nullptr)
      , d_batchImage(nullptr)
      , d_batchImageSmall(nullptr)
      , d_orbitalScratchComponents(0)
      , d_febmAtSymImage(febmAtSymImage)
      , d_fieldRotator(nullptr)
      , d_cellMapping(cellMapping)
      , d_paramCoordsTol(paramCoordsTol)
      , d_febdsAtKIBZ(febdsAtKIBZ)
      , d_febmAtKIBZ(febmAtKIBZ)
      , d_febdsAtSymImage(febdsAtSymImage)
      , d_quadRuleContainer(nullptr)
      , d_kPoints(kPointsIBZ)
      , d_linAlgOpContext(linAlgOpContext)
      , d_linAlgOpContextHost(
          linearAlgebra::LinAlgOpContextDefaults::LINALG_OP_CONTXT_HOST)
      , d_mpiCommDomain(mpiCommDomain)
      , d_cellBlockSize(cellBlockSize)
      , d_waveFuncBatchSize(waveFuncBatchSize)
      , d_spinMode(spinMode)
      , d_isSOC(isSOC)
      , d_densityAttrVals()
      , d_wfcAttrVals()
    {
      // the orbitals are MultiVector<ValueType> while the basis managers
      // are typed on the coefficient, so the two must agree
      static_assert(
        std::is_same<ValueType, ValueTypeBasisCoeff>::value,
        "RDM1SpectralKPtSymmFE needs the orbital type and the basis "
        "coefficient type to coincide, which they do whenever the basis "
        "data type is real.");

      utils::throwException<utils::InvalidArgument>(
        febdsAtKIBZ.size() == febmAtKIBZ.size() &&
          febdsAtKIBZ.size() == kPointsIBZ.size(),
        "RDM1SpectralKPtSymmFE was given irreducible side maps of unequal "
        "size.");

      utils::throwException<utils::InvalidArgument>(
        febdsAtSymImage.size() == febmAtSymImage.size(),
        "RDM1SpectralKPtSymmFE was given symmetry image side maps of "
        "unequal size.");

      // Equal sizes do not make the keys agree, and a basis whose handler is
      // not a finite element one leaves a null here, so both are checked
      // once rather than at every access.
      for (const auto &keyAndData : kPointsIBZ)
        {
          auto iter = d_feDofHandlerAtKIBZ.find(keyAndData.first);
          utils::throwException<utils::InvalidArgument>(
            iter != d_feDofHandlerAtKIBZ.end() && iter->second != nullptr,
            "RDM1SpectralKPtSymmFE has no finite element dof handler for "
            "irreducible k-point " +
              std::to_string((size_type)keyAndData.first) + ".");
        }

      // the rotator requires its image bases to be finite element ones and
      // checks their representation itself
      for (const auto &keyAndStorage : febdsAtSymImage)
        {
          auto feDofHandler = std::dynamic_pointer_cast<
            const basis::
              FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>(
            keyAndStorage.second->getBasisDofHandler());
          utils::throwException<utils::InvalidArgument>(
            feDofHandler != nullptr,
            "RDM1SpectralKPtSymmFE was given a symmetry image basis whose "
            "DoF handler is not an FEBasisDofHandler.");
        }

      // every image named must have a basis to be evaluated in, and
      // every operation it names must have a field transfer
      for (const auto &keyAndImages : symImagesOfKPoint)
        for (size_type iImage = 1; iImage < keyAndImages.second.size();
             iImage++)
          {
            const basis::kpoint::SymImage &image = keyAndImages.second[iImage];
            utils::throwException<utils::InvalidArgument>(
              febdsAtSymImage.find(image.kPointId) != febdsAtSymImage.end(),
              "RDM1SpectralKPtSymmFE has no basis at symmetry "
              "image k-point " +
                std::to_string((size_type)image.kPointId) + ".");
          }

      // A spatial operation rotates each spin channel the same way, which
      // is right while the channels stay separate. A spinor mixes under
      // rotation by an SU(2) factor that is not implemented here.
      utils::throwException(
        spinMode != SpinMode::NonCollinear && !isSOC,
        "RDM1SpectralKPtSymmFE does not implement k-point symmetrisation "
        "for non-collinear spin or spin-orbit coupling, where rotating the "
        "orbitals also mixes the spin components.");

      utils::throwException<utils::InvalidArgument>(
        !febdsAtKIBZ.empty(),
        "RDM1SpectralKPtSymmFE was given no irreducible k-points.");
      d_quadRuleContainer =
        febdsAtKIBZ.begin()->second->getQuadratureRuleContainer();
      for (const auto &keyAndStorage : febdsAtSymImage)
        utils::throwException<utils::InvalidArgument>(
          keyAndStorage.second->getQuadratureRuleContainer() ==
            d_quadRuleContainer,
          "RDM1SpectralKPtSymmFE was given a symmetry image basis on a "
          "different quadrature than the irreducible one, so the two "
          "contributions to the density could not be added.");

      // The rotation is the basis's own business, so this class only hands
      // it the bases involved and which operation takes which k where.
      std::map<basis::kpoint::KPointId,
               std::shared_ptr<
                 const basis::
                   FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>>
        feDofHandlerAtSymImage;
      for (const auto &keyAndStorage : febdsAtSymImage)
        {
          auto feDofHandler = std::dynamic_pointer_cast<
            const basis::
              FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>(
            keyAndStorage.second->getBasisDofHandler());
          utils::throwException(
            feDofHandler != nullptr,
            "RDM1SpectralKPtSymmFE was given a symmetry image basis whose "
            "dof handler is not a finite element one.");
          feDofHandlerAtSymImage[keyAndStorage.first] = feDofHandler;
        }
      d_fieldRotator =
        std::make_shared<basis::KPtSymmFieldRotatorFE<ValueTypeBasisCoeff,
                                                      ValueTypeBasisData,
                                                      memorySpace,
                                                      dim>>(
          d_feDofHandlerAtKIBZ,
          feDofHandlerAtSymImage,
          this->d_symImagesOfKPoint,
          *this->d_spaceGroup,
          *cellMapping,
          linAlgOpContext,
          cellBlockSize,
          paramCoordsTol);

      // One calculator for the whole image side, its basis swapped per image
      // by reinit. That call requires the map keys to equal the k list bound
      // here, so one key stands for every image and the weight is left at 1,
      // the real one being applied where the density is added.
      if (!febdsAtSymImage.empty())
        {
          d_imageSlotKPointId = febdsAtSymImage.begin()->first;
          std::map<basis::kpoint::KPointId, basis::kpoint::KPointData>
            kPointSlot;
          kPointSlot.emplace(
            d_imageSlotKPointId,
            basis::kpoint::KPointData{kPointsIBZ.begin()->second.coord, 1.0});
          std::map<
            basis::kpoint::KPointId,
            std::shared_ptr<
              const basis::FEBasisDataStorage<ValueTypeBasisData, memorySpace>>>
            febdsSlot;
          febdsSlot.emplace(d_imageSlotKPointId,
                            febdsAtSymImage.at(d_imageSlotKPointId));
          std::map<
            basis::kpoint::KPointId,
            std::shared_ptr<const basis::FEBasisManager<ValueTypeBasisCoeff,
                                                        ValueTypeBasisData,
                                                        memorySpace,
                                                        dim>>>
            febmSlot;
          febmSlot.emplace(d_imageSlotKPointId,
                           febmAtSymImage.at(d_imageSlotKPointId));
          d_densCalcAtImages =
            std::make_shared<DensityCalculator<ValueTypeBasisData,
                                               ValueTypeBasisCoeff,
                                               memorySpace,
                                               dim>>(febdsSlot,
                                                     febmSlot,
                                                     linAlgOpContext,
                                                     cellBlockSize,
                                                     waveFuncBatchSize,
                                                     kPointSlot);
        }
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    RDM1SpectralKPtSymmFE<ValueTypeBasisData,
                          ValueTypeBasisCoeff,
                          memorySpace,
                          dim>::setEvalDescrFlag(const bool evalFlag)
    {
      this->d_evalFlag = evalFlag;
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    SpinMode
    RDM1SpectralKPtSymmFE<ValueTypeBasisData,
                          ValueTypeBasisCoeff,
                          memorySpace,
                          dim>::spinMode() const
    {
      return d_spinMode;
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    bool
    RDM1SpectralKPtSymmFE<ValueTypeBasisData,
                          ValueTypeBasisCoeff,
                          memorySpace,
                          dim>::isSOC() const
    {
      return d_isSOC;
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    size_type
    RDM1SpectralKPtSymmFE<ValueTypeBasisData,
                          ValueTypeBasisCoeff,
                          memorySpace,
                          dim>::getnKSOrbs() const
    {
      utils::throwException(
        this->isSpectralSet(),
        "RDM1SpectralKPtSymmFE::getnKSOrbs was called before the orbitals "
        "were set.");
      return this->getSpectral().nKSOrbs;
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    const std::map<basis::kpoint::KPointId, basis::kpoint::KPointData> &
    RDM1SpectralKPtSymmFE<ValueTypeBasisData,
                          ValueTypeBasisCoeff,
                          memorySpace,
                          dim>::getKPoints() const
    {
      return d_kPoints;
    }


    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    RDM1SpectralKPtSymmFE<ValueTypeBasisData,
                          ValueTypeBasisCoeff,
                          memorySpace,
                          dim>::
      getDescriptors(
        const std::set<DensityDescrAttr> &                 densityAttrs,
        const std::set<WfcDescrAttr> &                     wfcAttrs,
        std::unordered_map<DensityDescrAttr, AttrStorage> &densityAttrVals,
        std::unordered_map<WfcDescrAttr, AttrStorage> &    wfcAttrVals)
    {
      if (this->d_evalFlag)
        {
          utils::throwException(
            this->isSpectralSet(),
            "RDM1SpectralKPtSymmFE::getDescriptors needs the KS orbitals, "
            "which are set through RDM1Spectral::setSpectral().");

          DFTEFE_AssertWithMsg(wfcAttrs.find(WfcDescrAttr::Tau) ==
                                 wfcAttrs.end(),
                               "Tau is not implemented in "
                               "RDM1SpectralKPtSymmFE::getDescriptors.");

          size_type ncomp = 1;
          if (d_spinMode == SpinMode::Collinear)
            ncomp = 2;
          else if (d_spinMode == SpinMode::NonCollinear)
            ncomp = 4;
          const bool needGrad = densityAttrs.count(DensityDescrAttr::Grad);

          // Loop 1, the irreducible k-points, is what the base class does.
          // Its weights were divided by the image count at construction, so
          // what comes back is each k's own share.
          RDM1FE<ValueTypeBasisData, ValueTypeBasisCoeff, memorySpace, dim>::
            getDescriptors(densityAttrs,
                           wfcAttrs,
                           densityAttrVals,
                           wfcAttrVals);

          AttrStorage &densVal = densityAttrVals.at(DensityDescrAttr::Val);

          AttrStorage &gradDensVal =
            needGrad ? densityAttrVals.at(DensityDescrAttr::Grad) : densVal;

          // Loop 2, the rest of the grid, reached by rotating the orbitals
          // of the irreducible k each image came from. A k that is its own
          // only image contributes nothing further.
          const SpectralRep<ValueType, memorySpace> &spectral =
            this->getSpectral();


          if (d_rhoAtImage.size() != ncomp ||
              d_rhoAtImage[0].getQuadratureRuleContainer() !=
                d_quadRuleContainer)
            d_rhoAtImage = AttrStorage(
              ncomp,
              quadrature::QuadratureValuesContainer<double,
                                                    utils::MemorySpace::HOST>(
                d_quadRuleContainer, 1, 0.0));
          if (needGrad && (d_gradRhoAtImage.size() != ncomp ||
                           d_gradRhoAtImage[0].getQuadratureRuleContainer() !=
                             d_quadRuleContainer))
            d_gradRhoAtImage = AttrStorage(
              ncomp,
              quadrature::QuadratureValuesContainer<double,
                                                    utils::MemorySpace::HOST>(
                d_quadRuleContainer, dim, 0.0));
          else if (d_gradRhoAtImage.empty())
            d_gradRhoAtImage.resize(1);

          std::vector<
            quadrature::QuadratureValuesContainer<double,
                                                  utils::MemorySpace::HOST> *>
            rhoAtImageVec(ncomp);
          for (size_type ic = 0; ic < ncomp; ic++)
            rhoAtImageVec[ic] = &d_rhoAtImage[ic];
          std::vector<
            quadrature::QuadratureValuesContainer<double,
                                                  utils::MemorySpace::HOST> *>
            gradRhoAtImageVec(needGrad ? ncomp : 1);
          for (size_type ic = 0; ic < gradRhoAtImageVec.size(); ic++)
            gradRhoAtImageVec[ic] = &d_gradRhoAtImage[ic];

          for (const auto &keyAndData : d_kPoints)
            {
              const basis::kpoint::KPointId kIBZ = keyAndData.first;
              const std::vector<basis::kpoint::SymImage> &symImages =
                this->getSymImages(kIBZ);
              if (symImages.size() <= 1)
                continue;

              const double kWeight =
                keyAndData.second.weight / (double)symImages.size();
              auto feDofHandler = d_feDofHandlerAtKIBZ.at(kIBZ);
              const linearAlgebra::MultiVector<ValueType, memorySpace>
                &psiAtKIBZ = *spectral.ksOrbs.at(kIBZ);

              // The orbitals must be the ones this k's basis indexes, or
              // every coefficient below belongs to a different dof. Which
              // representation they are in cannot be checked, a MultiVector
              // not carrying one; converting it is the rotator's business.
              utils::throwException<utils::InvalidArgument>(
                psiAtKIBZ.getMPIPatternP2P()->isCompatible(
                  *d_febmAtKIBZ.at(kIBZ)->getMPIPatternP2P()),
                "RDM1SpectralKPtSymmFE was given orbitals at k-point " +
                  std::to_string((size_type)kIBZ) +
                  " whose dof layout is not that of the basis it holds for "
                  "that k-point.");

              for (size_type iImage = 1; iImage < symImages.size(); iImage++)
                {
                  const basis::kpoint::SymImage &symImage = symImages[iImage];
                  auto febmAtImage = d_febmAtSymImage.at(symImage.kPointId);

                  // DensityCalculator::computeRho downcasts its orbitals
                  // to MultiVectorProductSpace unconditionally, so this has
                  // to be the same shape the eigensolver produces: the
                  // blocked variant for collinear spin, two spaces unless
                  // the run is unpolarised.
                  if (d_psiAtImage == nullptr)
                    {
                      const size_type numSpaces =
                        (d_spinMode == SpinMode::Unpolarized) ? 1 : 2;
                      const size_type numVectorsPerSpace =
                        psiAtKIBZ.getNumberComponents() / numSpaces;
                      if (d_spinMode == SpinMode::Collinear)
                        d_psiAtImage = std::make_unique<
                          linearAlgebra::MultiVectorProductSpaceBlocked<
                            ValueTypeBasisCoeff,
                            memorySpace>>(febmAtImage->getMPIPatternP2P(),
                                          d_linAlgOpContext,
                                          numSpaces,
                                          numVectorsPerSpace,
                                          ValueType());
                      else
                        d_psiAtImage = std::make_unique<
                          linearAlgebra::MultiVectorProductSpace<
                            ValueTypeBasisCoeff,
                            memorySpace>>(febmAtImage->getMPIPatternP2P(),
                                          d_linAlgOpContext,
                                          numSpaces,
                                          numVectorsPerSpace,
                                          ValueType());
                    }

                  // the spectral bundle owns its orbitals, so the scratch is
                  // lent to it for the call and taken back after
                  SpectralRep<ValueType, memorySpace> spectralAtImage;
                  spectralAtImage.ksOrbs[d_imageSlotKPointId] =
                    std::move(d_psiAtImage);
                  spectralAtImage.occupancies[d_imageSlotKPointId] =
                    spectral.occupancies.at(kIBZ);
                  spectralAtImage.nKSOrbs = spectral.nKSOrbs;

                  // The blocks fill the whole image orbital set before the
                  // density is asked for, so computeRho still keeps its basis
                  // data for a cell range across every band.
                  const size_type numSpaces =
                    (d_spinMode == SpinMode::Unpolarized) ? 1 : 2;
                  const size_type numVecPerSpace =
                    psiAtKIBZ.getNumberComponents() / numSpaces;
                  const size_type batchPerSpace =
                    std::min(d_waveFuncBatchSize, numVecPerSpace);
                  auto &psiAtImagePs = static_cast<
                    linearAlgebra::MultiVectorProductSpace<ValueTypeBasisCoeff,
                                                           memorySpace> &>(
                    *spectralAtImage.ksOrbs.at(d_imageSlotKPointId));
                  const auto &psiAtKIBZPs =
                    static_cast<const linearAlgebra::MultiVectorProductSpace<
                      ValueType,
                      memorySpace> &>(psiAtKIBZ);

                  for (size_type bStart = 0; bStart < numVecPerSpace;
                       bStart += batchPerSpace)
                    {
                      const size_type numPsiInBatch =
                        std::min(batchPerSpace, numVecPerSpace - bStart);
                      const bool isSmall = (numPsiInBatch < batchPerSpace);
                      auto &     batchSource =
                        isSmall ? d_batchSourceSmall : d_batchSource;
                      auto &batchImage =
                        isSmall ? d_batchImageSmall : d_batchImage;
                      if (batchSource == nullptr)
                        {
                          batchSource = std::make_unique<
                            linearAlgebra::MultiVector<ValueTypeBasisCoeff,
                                                       memorySpace>>(
                            psiAtKIBZ.getMPIPatternP2P(),
                            d_linAlgOpContext,
                            numPsiInBatch * numSpaces,
                            ValueTypeBasisCoeff());
                          batchImage = std::make_unique<
                            linearAlgebra::MultiVector<ValueTypeBasisCoeff,
                                                       memorySpace>>(
                            febmAtImage->getMPIPatternP2P(),
                            d_linAlgOpContext,
                            numPsiInBatch * numSpaces,
                            ValueTypeBasisCoeff());
                        }

                      // one rotation buffer serves every image, so the
                      // image bases have to agree on the dof layout its
                      // coefficients are written at
                      utils::throwException<utils::InvalidArgument>(
                        batchImage->getMPIPatternP2P()->isCompatible(
                          *febmAtImage->getMPIPatternP2P()),
                        "RDM1SpectralKPtSymmFE found an image basis whose "
                        "dof layout differs from the one its rotation "
                        "buffer was built for.");

                      linearAlgebra::MultiVectorOps::copyToBatch(
                        psiAtKIBZPs,
                        bStart,
                        numPsiInBatch,
                        *batchSource,
                        *d_linAlgOpContext);

                      // the representation the rotation needs is the
                      // rotator's own business; this hands over the
                      // orbitals as solved
                      d_fieldRotator->setSourceField(kIBZ, *batchSource);
                      d_fieldRotator->rotateToImage(symImage.symOpIndex,
                                                    symImage.kPointId,
                                                    *batchImage);

                      linearAlgebra::MultiVectorOps::copyFromBatch(
                        *batchImage,
                        bStart,
                        numPsiInBatch,
                        psiAtImagePs,
                        *d_linAlgOpContext);
                    }

                  d_densCalcAtImages->reinit(
                    {{d_imageSlotKPointId,
                      d_febdsAtSymImage.at(symImage.kPointId)}},
                    {{d_imageSlotKPointId, febmAtImage}});
                  d_densCalcAtImages->computeRho(spectralAtImage,
                                                 rhoAtImageVec,
                                                 gradRhoAtImageVec,
                                                 needGrad,
                                                 d_spinMode);

                  // taken back before the bundle goes out of scope, or the
                  // next image would have to allocate again
                  d_psiAtImage =
                    std::move(spectralAtImage.ksOrbs[d_imageSlotKPointId]);

                  // the weight belongs here, the calculator having been
                  // bound to a weight of 1
                  for (size_type ic = 0; ic < ncomp; ic++)
                    {
                      quadrature::add(kWeight,
                                      d_rhoAtImage[ic],
                                      (double)1.0,
                                      densVal[ic],
                                      *d_linAlgOpContextHost);
                      if (needGrad)
                        quadrature::add(kWeight,
                                        d_gradRhoAtImage[ic],
                                        (double)1.0,
                                        gradDensVal[ic],
                                        *d_linAlgOpContextHost);
                    }
                }
            }

          this->d_evalFlag = false;

          // kept so a later call with the flag down answers from here
          d_densityAttrVals = densityAttrVals;
          d_wfcAttrVals     = wfcAttrVals;
        }
      else
        {
          for (const auto &attr : densityAttrs)
            densityAttrVals[attr] = d_densityAttrVals.at(attr);
          for (const auto &attr : wfcAttrs)
            wfcAttrVals[attr] = d_wfcAttrVals.at(attr);
        }
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    RDM1SpectralKPtSymmFE<ValueTypeBasisData,
                          ValueTypeBasisCoeff,
                          memorySpace,
                          dim>::
      setDescriptors(
        const std::unordered_map<DensityDescrAttr, AttrStorage>
          &                                                  densityAttrVals,
        const std::unordered_map<WfcDescrAttr, AttrStorage> &wfcAttrVals)
    {
      d_densityAttrVals = densityAttrVals;
      d_wfcAttrVals     = wfcAttrVals;
      this->d_evalFlag  = false;
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    RDM1SpectralKPtSymmFE<
      ValueTypeBasisData,
      ValueTypeBasisCoeff,
      memorySpace,
      dim>::getDensityObs(const std::set<DensityObsAttr> &densityObsAttrs,
                          std::unordered_map<DensityObsAttr,
                                             std::vector<std::vector<double>>>
                            &densityObsAttrVals)
    {
      // the observables are integrals of the same density, so they are
      // taken from whatever getDescriptors last produced
      std::unordered_map<DensityDescrAttr, AttrStorage> densityAttrVals;
      std::unordered_map<WfcDescrAttr, AttrStorage>     wfcAttrVals;
      this->getDescriptors(std::set<DensityDescrAttr>{DensityDescrAttr::Val},
                           std::set<WfcDescrAttr>{},
                           densityAttrVals,
                           wfcAttrVals);

      utils::throwException(
        densityObsAttrs.empty(),
        "RDM1SpectralKPtSymmFE::getDensityObs does not implement any "
        "observable yet.");
      densityObsAttrVals.clear();
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    std::unique_ptr<RDM1<linearAlgebra::blasLapack::
                           scalar_type<ValueTypeBasisData, ValueTypeBasisCoeff>,
                         memorySpace>>
    RDM1SpectralKPtSymmFE<ValueTypeBasisData,
                          ValueTypeBasisCoeff,
                          memorySpace,
                          dim>::clone() const
    {
      return std::make_unique<RDM1SpectralKPtSymmFE<ValueTypeBasisData,
                                                    ValueTypeBasisCoeff,
                                                    memorySpace,
                                                    dim>>(
        d_febdsAtKIBZ,
        d_febmAtKIBZ,
        d_kPoints,
        d_linAlgOpContext,
        d_mpiCommDomain,
        d_cellBlockSize,
        d_waveFuncBatchSize,
        this->d_spaceGroup,
        this->d_symImagesOfKPoint,
        d_febdsAtSymImage,
        d_febmAtSymImage,
        d_cellMapping,
        d_paramCoordsTol,
        d_spinMode,
        d_isSOC);
    }



    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    const basis::SpaceGroup &
    RDM1SpectralKPtSymmFE<ValueTypeBasisData,
                          ValueTypeBasisCoeff,
                          memorySpace,
                          dim>::getSpaceGroup() const
    {
      return *d_spaceGroup;
    }

    template <typename ValueTypeBasisData,
              typename ValueTypeBasisCoeff,
              utils::MemorySpace memorySpace,
              size_type          dim>
    const std::vector<basis::kpoint::SymImage> &
    RDM1SpectralKPtSymmFE<ValueTypeBasisData,
                          ValueTypeBasisCoeff,
                          memorySpace,
                          dim>::getSymImages(const basis::kpoint::KPointId kIBZ)
      const
    {
      auto iter = d_symImagesOfKPoint.find(kIBZ);
      utils::throwException(
        iter != d_symImagesOfKPoint.end(),
        "RDM1SpectralKPtSymmFE::getSymImages was asked for k-point " +
          std::to_string((size_type)kIBZ) +
          ", which is not one of the irreducible ones it holds.");
      return iter->second;
    }

  } // end of namespace ksdft
} // end of namespace dftefe
