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

#include <utils/Exceptions.h>
#include <utils/MemoryTransfer.h>
#include <basis/EFEBasisDofHandler.h>
#include <linearAlgebra/BlasLapack.h>
#include <algorithm>
#include <map>

namespace dftefe
{
  namespace basis
  {
    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              utils::MemorySpace memorySpace,
              size_type          dim>
    KPtSymmFieldRotatorFE<ValueTypeBasisCoeff,
                          ValueTypeBasisData,
                          memorySpace,
                          dim>::
      KPtSymmFieldRotatorFE(
        const std::map<
          kpoint::KPointId,
          std::shared_ptr<
            const FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>>
          &feBasisDofHandlerAtSource,
        const std::map<
          kpoint::KPointId,
          std::shared_ptr<
            const FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>>
          &feBasisDofHandlerAtImage,
        const std::map<kpoint::KPointId, std::vector<kpoint::SymImage>>
          &                    symImagesOfKPoint,
        const SpaceGroup &     spaceGroup,
        const CellMappingBase &cellMapping,
        std::shared_ptr<linearAlgebra::LinAlgOpContext<memorySpace>>
                        linAlgOpContext,
        const size_type maxCellBlockSize,
        const double    paramCoordsTol)
      : d_feBasisDofHandlerAtSource(feBasisDofHandlerAtSource)
      , d_feBasisDofHandlerAtImage(feBasisDofHandlerAtImage)
      , d_cfeFieldTransfer()
      , d_spaceGroup(spaceGroup)
      , d_linAlgOpContext(linAlgOpContext)
      , d_symImagesOfKPoint(symImagesOfKPoint)
      , d_mapCFELocalToSourceLocal()
      , d_mapOwnedCFELocalToImageLocal()
      , d_hasEnrichment(false)
      , d_enrichmentDofIdOffset(0)
      , d_ownedEnrichmentIds(0, 0)
      , d_mapOwnedEnrichmentToImageLocal()
      , d_enrichmentShellRotation()
      , d_enrichmentPattern()
      , d_twigUInv()
      , d_enrichmentCommunicator()
      , d_enrichmentCommunicatorSmall()
      , d_enrichmentCommunicatorBlock(0)
      , d_enrichmentCommunicatorBlockSmall(0)
      , d_cfeFieldAtSourceScratch()
      , d_cfeFieldAtSourceScratchSmall()
      , d_valuesAtTargetPointsScratch()
      , d_enrichmentBufferScratch()
      , d_shellInScratch()
      , d_shellOutScratch()
      , d_scratchComponents(0)
      , d_primitiveSourceField()
      , d_primitiveSourceFieldSmall()
      , d_scratchComponentsSmall(0)
      , d_sourceKPointId(kpoint::KPointId())
      , d_sourceFieldIsSet(false)
      , d_maxEnrichmentLocal(0)
      , d_maxTargetPoints(0)
      , d_maxShellSize(0)
    {
      utils::throwException<utils::InvalidArgument>(
        !feBasisDofHandlerAtSource.empty() && !feBasisDofHandlerAtImage.empty(),
        "KPtSymmFieldRotatorFE was given no bases to rotate between.");

      // What this writes are primitive coefficients, so the basis they are
      // indexed by has to be in that representation. The source side needs
      // no such check: whatever it is, it is converted from.
      for (const auto &keyAndHandler : feBasisDofHandlerAtImage)
        utils::throwException<utils::InvalidArgument>(
          keyAndHandler.second->getBasisRep() == BasisRep::PRIMITIVE,
          "KPtSymmFieldRotatorFE was given an image basis that is not in "
          "the primitive representation, which is the one the rotated "
          "coefficients are in.");

      // The classical part of an enriched basis is the one its enrichment
      // interface was built against; an already classical basis is its own.
      auto efeHandlerForClassicalPart =
        dynamic_cast<const EFEBasisDofHandler<ValueTypeBasisCoeff,
                                              ValueTypeBasisData,
                                              memorySpace,
                                              dim> *>(
          feBasisDofHandlerAtSource.begin()->second.get());
      std::shared_ptr<
        const FEBasisDofHandler<ValueTypeBasisCoeff, memorySpace, dim>>
        cfeFEBasisDofHandler = feBasisDofHandlerAtSource.begin()->second;
      if (efeHandlerForClassicalPart != nullptr)
        cfeFEBasisDofHandler =
          efeHandlerForClassicalPart->getEnrichmentClassicalInterface()
            ->getCFEBasisDofHandler();
      utils::throwException(
        cfeFEBasisDofHandler != nullptr,
        "KPtSymmFieldRotatorFE could not reach a finite element classical "
        "basis, which is what evaluating at the pre-images needs.");

      // The values come back in the order the classical basis owns its
      // dofs, which is what lets them be read as those dofs' coefficients.
      std::map<global_size_type, utils::Point> dofCoords;
      cfeFEBasisDofHandler->getBasisCenters(dofCoords);
      auto patternOfClassical = cfeFEBasisDofHandler->getMPIPatternP2P();
      std::vector<utils::Point> sourcePoints(
        patternOfClassical->localOwnedSize(), utils::Point(dim, 0.0));
      for (size_type iLocal = 0; iLocal < patternOfClassical->localOwnedSize();
           iLocal++)
        sourcePoints[iLocal] =
          dofCoords.at(patternOfClassical->localToGlobal(iLocal));

      // one transfer per operation some k-point actually needs; the first
      // entry of each image list is the k-point itself and is not rotated
      for (const auto &keyAndImages : symImagesOfKPoint)
        for (size_type iImage = 1; iImage < keyAndImages.second.size();
             iImage++)
          {
            const size_type symOpIndex = keyAndImages.second[iImage].symOpIndex;
            if (d_cfeFieldTransfer.count(symOpIndex) == 1)
              continue;
            d_cfeFieldTransfer[symOpIndex] =
              std::make_shared<FieldTransferCFE<ValueTypeBasisCoeff,
                                                ValueTypeBasisData,
                                                memorySpace,
                                                dim>>(
                cfeFEBasisDofHandler,
                cellMapping,
                spaceGroup.computePreImages(sourcePoints, symOpIndex),
                linAlgOpContext,
                patternOfClassical->mpiCommunicator(),
                maxCellBlockSize,
                paramCoordsTol);
          }

      utils::throwException<utils::InvalidArgument>(
        !d_cfeFieldTransfer.empty(),
        "KPtSymmFieldRotatorFE was given no symmetry images, so there is "
        "nothing for it to rotate.");

      for (const auto &keyAndTransfer : d_cfeFieldTransfer)
        d_maxTargetPoints =
          std::max(d_maxTargetPoints,
                   keyAndTransfer.second->nLocallyOwnedTargetPoints() +
                     keyAndTransfer.second->nGhostTargetPoints());

      // The classical sub-block of an enriched basis is not laid out the way
      // the classical basis alone is, so the correspondence is established
      // once here through the global ids the two share.
      auto patternCFE =
        d_cfeFieldTransfer.begin()->second->getNodalFieldMPIPatternP2P();
      const size_type numCFELocal =
        patternCFE->localOwnedSize() + patternCFE->localGhostSize();

      for (const auto &keyAndManager : feBasisDofHandlerAtSource)
        {
          auto pattern = keyAndManager.second->getMPIPatternP2P();
          std::vector<size_type> mapToSource(numCFELocal, 0);
          for (size_type iLocal = 0; iLocal < numCFELocal; iLocal++)
            mapToSource[iLocal] =
              pattern->globalToLocal(patternCFE->localToGlobal(iLocal));
          auto &mapToSourceDevice =
            d_mapCFELocalToSourceLocal[keyAndManager.first];
          mapToSourceDevice.resize(numCFELocal);
          mapToSourceDevice.template copyFrom<utils::MemorySpace::HOST>(
            mapToSource.data());
        }
      for (const auto &keyAndManager : feBasisDofHandlerAtImage)
        {
          auto pattern = keyAndManager.second->getMPIPatternP2P();
          std::vector<size_type> mapToImage(patternCFE->localOwnedSize(), 0);
          for (size_type iLocal = 0; iLocal < patternCFE->localOwnedSize();
               iLocal++)
            mapToImage[iLocal] =
              pattern->globalToLocal(patternCFE->localToGlobal(iLocal));
          auto &mapToImageDevice =
            d_mapOwnedCFELocalToImageLocal[keyAndManager.first];
          mapToImageDevice.resize(mapToImage.size());
          mapToImageDevice.template copyFrom<utils::MemorySpace::HOST>(
            mapToImage.data());
        }
      // Everything below is the enriched half. A basis with a single range
      // carries no enrichment, and then there is nothing to set up.
      if (efeHandlerForClassicalPart == nullptr)
        return;
      d_hasEnrichment = true;

      auto enrichmentInterface =
        efeHandlerForClassicalPart->getEnrichmentClassicalInterface();
      auto enrichmentIdsPartition =
        enrichmentInterface->getEnrichmentIdsPartition();
      auto atomSphericalDataContainer =
        enrichmentInterface->getAtomSphericalDataContainer();
      const std::vector<std::string> &atomSymbolVec =
        enrichmentInterface->getAtomSymbolVec();
      const std::string &fieldName = enrichmentInterface->getFieldName();
      const std::vector<size_type> newAtomIds =
        enrichmentIdsPartition->getAtomIdsPartition()->newAtomIds();
      const std::vector<global_size_type> &enrichmentIdOffset =
        enrichmentIdsPartition->newAtomIdToEnrichmentIdOffset();

      d_enrichmentDofIdOffset =
        efeHandlerForClassicalPart->getGlobalRanges()[0].second;
      d_ownedEnrichmentIds =
        enrichmentIdsPartition->locallyOwnedEnrichmentIds();

      // Which coefficient of an atom belongs to which (n,l) and which m is
      // fixed by the data file, so it is read off rather than assumed: the
      // same shell's m need not be adjacent or ordered there.
      std::map<std::string,
               std::map<std::pair<int, int>, std::vector<size_type>>>
        shellOfSymbol;
      for (const auto &symbol : atomSymbolVec)
        {
          if (shellOfSymbol.count(symbol) == 1)
            continue;
          auto sphericalDataVec =
            atomSphericalDataContainer->getSphericalData(symbol, fieldName);
          std::map<std::pair<int, int>, std::vector<size_type>> &shells =
            shellOfSymbol[symbol];
          for (size_type iData = 0; iData < sphericalDataVec.size(); iData++)
            {
              const std::vector<int> qNumbers =
                sphericalDataVec[iData]->getQNumbers();
              const int               l = qNumbers[1];
              std::vector<size_type> &shell =
                shells[std::make_pair(qNumbers[0], l)];
              if (shell.empty())
                shell.resize(2 * l + 1, sphericalDataVec.size());
              shell[qNumbers[2] + l] = iData;
            }
          // A rotation mixes a whole shell, so a shell missing any m could
          // not be carried over at all.
          for (const auto &quantumAndShell : shells)
            for (const auto &localId : quantumAndShell.second)
              utils::throwException<utils::InvalidArgument>(
                localId < sphericalDataVec.size(),
                "KPtSymmFieldRotatorFE was given an atom whose enrichment "
                "shells are incomplete, so no rotation of them is "
                "defined. Atom "
                "species " +
                  symbol + ", field " + fieldName + ".");
        }

      // The offsets are cumulative and inclusive, so an atom's block ends
      // at its own entry and starts at the previous one.
      std::vector<global_size_type> firstEnrichmentIdOfAtom(
        atomSymbolVec.size(), 0);
      for (size_type iAtom = 0; iAtom < atomSymbolVec.size(); iAtom++)
        firstEnrichmentIdOfAtom[iAtom] =
          (newAtomIds[iAtom] == 0) ? 0 :
                                     enrichmentIdOffset[newAtomIds[iAtom] - 1];

      // the shells fix how far the Wigner tables have to reach, so the
      // largest l among them is read off rather than taken from elsewhere
      size_type maxLOfShells = 0;
      for (const auto &symbolAndShells : shellOfSymbol)
        for (const auto &quantumAndShell : symbolAndShells.second)
          maxLOfShells =
            std::max(maxLOfShells, (size_type)quantumAndShell.first.second);
      atoms::WignerT wignerT(maxLOfShells);

      // the atoms whose coefficients this rank is the one to rotate
      std::vector<size_type> ownedAtomIds(0);
      for (size_type iAtom = 0; iAtom < atomSymbolVec.size(); iAtom++)
        if (firstEnrichmentIdOfAtom[iAtom] >= d_ownedEnrichmentIds.first &&
            firstEnrichmentIdOfAtom[iAtom] < d_ownedEnrichmentIds.second)
          ownedAtomIds.push_back(iAtom);

      for (const auto &keyAndTransfer : d_cfeFieldTransfer)
        {
          const size_type               symOpIndex = keyAndTransfer.first;
          const std::vector<size_type> &atomPermutation =
            spaceGroup.atomPermutation(symOpIndex);
          std::vector<EnrichmentShellRotation<memorySpace>> &shellRotation =
            d_enrichmentShellRotation[symOpIndex];
          std::vector<global_size_type> ghostEnrichmentIds(0);
          // held only while the pattern is being formed, since a local
          // index cannot be had until it exists
          std::vector<std::vector<global_size_type>> shellSrcIds(0),
            shellDstIds(0);

          for (const auto &iAtom : ownedAtomIds)
            {
              const size_type iAtomImage = atomPermutation[iAtom];
              utils::throwException<utils::InvalidArgument>(
                atomSymbolVec[iAtom] == atomSymbolVec[iAtomImage],
                "KPtSymmFieldRotatorFE was given an operation mapping an atom "
                "onto one of another species, which no symmetry of the "
                "cell does.");
              const global_size_type sourceOffset =
                firstEnrichmentIdOfAtom[iAtom];
              const global_size_type imageOffset =
                firstEnrichmentIdOfAtom[iAtomImage];

              for (const auto &quantumAndShell :
                   shellOfSymbol.at(atomSymbolVec[iAtom]))
                {
                  const size_type l = quantumAndShell.first.second;
                  EnrichmentShellRotation<memorySpace> thisShell;
                  thisShell.l = l;
                  std::vector<global_size_type> srcIds(2 * l + 1, 0);
                  std::vector<global_size_type> dstIds(2 * l + 1, 0);
                  for (size_type iM = 0; iM < 2 * l + 1; iM++)
                    {
                      srcIds[iM] = sourceOffset + quantumAndShell.second[iM];
                      dstIds[iM] = imageOffset + quantumAndShell.second[iM];
                      if (dstIds[iM] < d_ownedEnrichmentIds.first ||
                          dstIds[iM] >= d_ownedEnrichmentIds.second)
                        ghostEnrichmentIds.push_back(dstIds[iM]);
                    }
                  shellRotation.push_back(thisShell);
                  shellSrcIds.push_back(srcIds);
                  shellDstIds.push_back(dstIds);
                }
            }

          // the partitioner carrying each result to the rank that owns the
          // destination; the ctor requires its ghosts ordered and distinct
          std::sort(ghostEnrichmentIds.begin(), ghostEnrichmentIds.end());
          ghostEnrichmentIds.erase(std::unique(ghostEnrichmentIds.begin(),
                                               ghostEnrichmentIds.end()),
                                   ghostEnrichmentIds.end());
          d_enrichmentPattern[symOpIndex] =
            std::make_shared<const utils::mpi::MPIPatternP2P<memorySpace>>(
              d_ownedEnrichmentIds,
              ghostEnrichmentIds,
              patternOfClassical->mpiCommunicator());

          auto patternOfSourceEnrichment =
            feBasisDofHandlerAtSource.begin()->second->getMPIPatternP2P();
          for (size_type iShell = 0; iShell < shellRotation.size(); iShell++)
            {
              const size_type        numM = shellSrcIds[iShell].size();
              std::vector<size_type> srcLocal(numM, 0), dstLocal(numM, 0);
              for (size_type iM = 0; iM < numM; iM++)
                {
                  srcLocal[iM] = patternOfSourceEnrichment->globalToLocal(
                    d_enrichmentDofIdOffset + shellSrcIds[iShell][iM]);
                  dstLocal[iM] = d_enrichmentPattern.at(symOpIndex)
                                   ->globalToLocal(shellDstIds[iShell][iM]);
                }
              shellRotation[iShell].srcLocalInField.resize(numM);
              shellRotation[iShell]
                .srcLocalInField.template copyFrom<utils::MemorySpace::HOST>(
                  srcLocal.data());
              shellRotation[iShell].dstLocalInBuffer.resize(numM);
              shellRotation[iShell]
                .dstLocalInBuffer.template copyFrom<utils::MemorySpace::HOST>(
                  dstLocal.data());
            }

          // T^l(U^{-1}) = det^l * T^l(Rp^{-1}), with WignerT::get returning
          // T^l(Rp^{-1}) from the Euler angles of Rp itself
          std::vector<double> properPart(9, 0.0);
          for (size_type i = 0; i < 9; i++)
            properPart[i] = (double)spaceGroup.getSymOps()[symOpIndex].det *
                            spaceGroup.getSymOps()[symOpIndex].Scart[i];
          double alpha = 0.0, beta = 0.0, gamma = 0.0;
          atoms::WignerT::getEulerAnglesZYZ(properPart, alpha, beta, gamma);

          // widened once here rather than inside the rotation, the
          // coefficients being complex whenever the k-point is
          std::vector<utils::MemoryStorage<ValueTypeBasisCoeff, memorySpace>>
            &twig = d_twigUInv[symOpIndex];
          twig.resize(maxLOfShells + 1);
          for (size_type l = 0; l <= maxLOfShells; l++)
            {
              std::vector<double> twigReal(0);
              wignerT.get(l, alpha, beta, gamma, twigReal);
              if (spaceGroup.getSymOps()[symOpIndex].det < 0 && (l % 2) == 1)
                for (size_type i = 0; i < twigReal.size(); i++)
                  twigReal[i] = -twigReal[i];
              std::vector<ValueTypeBasisCoeff> twigWidened(twigReal.size(),
                                                           0.0);
              for (size_type iEntry = 0; iEntry < twigReal.size(); iEntry++)
                twigWidened[iEntry] = (ValueTypeBasisCoeff)twigReal[iEntry];
              twig[l].resize(twigWidened.size());
              twig[l].template copyFrom<utils::MemorySpace::HOST>(
                twigWidened.data());
            }
        }

      for (const auto &keyAndPattern : d_enrichmentPattern)
        d_maxEnrichmentLocal =
          std::max(d_maxEnrichmentLocal,
                   keyAndPattern.second->localOwnedSize() +
                     keyAndPattern.second->localGhostSize());
      for (const auto &keyAndShells : d_enrichmentShellRotation)
        for (const auto &thisShell : keyAndShells.second)
          d_maxShellSize = std::max(d_maxShellSize, 2 * thisShell.l + 1);

      // where the rotated enrichment coefficients land
      for (const auto &keyAndManager : feBasisDofHandlerAtImage)
        {
          auto pattern = keyAndManager.second->getMPIPatternP2P();
          std::vector<size_type> mapToImage(d_ownedEnrichmentIds.second -
                                              d_ownedEnrichmentIds.first,
                                            0);
          for (size_type iOwned = 0; iOwned < mapToImage.size(); iOwned++)
            mapToImage[iOwned] = pattern->globalToLocal(
              d_enrichmentDofIdOffset + d_ownedEnrichmentIds.first + iOwned);
          auto &mapEnrichDevice =
            d_mapOwnedEnrichmentToImageLocal[keyAndManager.first];
          mapEnrichDevice.resize(mapToImage.size());
          mapEnrichDevice.template copyFrom<utils::MemorySpace::HOST>(
            mapToImage.data());
        }
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    KPtSymmFieldRotatorFE<ValueTypeBasisCoeff,
                          ValueTypeBasisData,
                          memorySpace,
                          dim>::setSourceField(const kpoint::KPointId kSource,
                                               const linearAlgebra::MultiVector<
                                                 ValueTypeBasisCoeff,
                                                 memorySpace> &inField) const
    {
      auto            sourceHandler = d_feBasisDofHandlerAtSource.at(kSource);
      const size_type numComponents = inField.getNumberComponents();

      utils::throwException<utils::InvalidArgument>(
        inField.getMPIPatternP2P()->isCompatible(
          *sourceHandler->getMPIPatternP2P()),
        "KPtSymmFieldRotatorFE::setSourceField was given a field whose dof "
        "layout is not that of the basis at the k-point named.");

      // The widest batch owns the first buffer and a shorter final batch
      // the second, so neither is reallocated once established.
      if (d_primitiveSourceField.getNumberComponents() < numComponents)
        d_primitiveSourceField =
          linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>(
            sourceHandler->getMPIPatternP2P(),
            d_linAlgOpContext,
            numComponents,
            ValueTypeBasisCoeff());
      else if (numComponents != d_primitiveSourceField.getNumberComponents() &&
               numComponents != d_scratchComponentsSmall)
        {
          d_scratchComponentsSmall = numComponents;
          d_primitiveSourceFieldSmall =
            linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>(
              sourceHandler->getMPIPatternP2P(),
              d_linAlgOpContext,
              numComponents,
              ValueTypeBasisCoeff());
        }

      // The rotation reads the primitive representation. Doing it here
      // rather than in the caller keeps representations out of the caller
      // and costs one conversion per source k-point, as hoisting it by hand
      // did, since every image of this k reuses the result.
      sourceHandler->changeBasisRep(
        inField,
        (numComponents == d_primitiveSourceField.getNumberComponents()) ?
          d_primitiveSourceField :
          d_primitiveSourceFieldSmall,
        BasisRep::PRIMITIVE);
      d_sourceKPointId   = kSource;
      d_sourceFieldIsSet = true;
    }

    template <typename ValueTypeBasisCoeff,
              typename ValueTypeBasisData,
              utils::MemorySpace memorySpace,
              size_type          dim>
    void
    KPtSymmFieldRotatorFE<ValueTypeBasisCoeff,
                          ValueTypeBasisData,
                          memorySpace,
                          dim>::rotateToImage(const size_type        symOpIndex,
                                              const kpoint::KPointId kImage,
                                              linearAlgebra::MultiVector<
                                                ValueTypeBasisCoeff,
                                                memorySpace> &outField) const
    {
      utils::throwException(
        d_sourceFieldIsSet,
        "KPtSymmFieldRotatorFE::rotateToImage was called before any field "
        "was handed over by setSourceField.");

      const kpoint::KPointId kSource       = d_sourceKPointId;
      const size_type        numComponents = outField.getNumberComponents();
      utils::throwException<utils::InvalidArgument>(
        numComponents == d_primitiveSourceField.getNumberComponents() ||
          numComponents == d_scratchComponentsSmall,
        "KPtSymmFieldRotatorFE::rotateToImage was given an output field of a "
        "width no source field was handed over in.");
      const linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>
        &inField =
          (numComponents == d_primitiveSourceField.getNumberComponents()) ?
            d_primitiveSourceField :
            d_primitiveSourceFieldSmall;

      // the image has to be one of the k-point whose field is held, or the
      // result would be the rotation of the wrong orbitals
      bool imageBelongsToSource = false;
      for (const auto &image : d_symImagesOfKPoint.at(kSource))
        if (image.kPointId == kImage && image.symOpIndex == symOpIndex)
          imageBelongsToSource = true;
      utils::throwException<utils::InvalidArgument>(
        imageBelongsToSource,
        "KPtSymmFieldRotatorFE::rotateToImage was asked for an image that "
        "the k-point last handed over does not have under that operation.");

      auto fieldTransfer = d_cfeFieldTransfer.at(symOpIndex);
      auto patternCFE    = fieldTransfer->getNodalFieldMPIPatternP2P();

      // Sized to the worst case over every operation, so this runs on the
      // first call and then only if a wider field arrives. A rotation is
      // per (k, image) per SCF step, and device allocation is not cheap.
      if (d_scratchComponents < numComponents)
        {
          if (d_cfeFieldAtSourceScratch.getNumberComponents() < numComponents)
            d_cfeFieldAtSourceScratch =
              linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>(
                patternCFE,
                d_linAlgOpContext,
                numComponents,
                ValueTypeBasisCoeff());
          d_valuesAtTargetPointsScratch.resize(d_maxTargetPoints *
                                                 numComponents,
                                               ValueTypeBasisCoeff());
          if (d_hasEnrichment)
            {
              d_enrichmentBufferScratch.resize(d_maxEnrichmentLocal *
                                                 numComponents,
                                               ValueTypeBasisCoeff());
              d_shellInScratch.resize(d_maxShellSize * numComponents,
                                      ValueTypeBasisCoeff());
              d_shellOutScratch.resize(d_maxShellSize * numComponents,
                                       ValueTypeBasisCoeff());
            }
          d_scratchComponents = numComponents;
        }
      const auto &mapToSource = d_mapCFELocalToSourceLocal.at(kSource);
      const auto &mapToImage  = d_mapOwnedCFELocalToImageLocal.at(kImage);

      // the classical dofs of the source field, in the layout the classical
      // basis expects them, ghosts included since the interpolation reads
      // whole cells
      if (numComponents != d_cfeFieldAtSourceScratch.getNumberComponents() &&
          numComponents != d_cfeFieldAtSourceScratchSmall.getNumberComponents())
        d_cfeFieldAtSourceScratchSmall =
          linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>(
            patternCFE,
            d_linAlgOpContext,
            numComponents,
            ValueTypeBasisCoeff());
      linearAlgebra::MultiVector<ValueTypeBasisCoeff, memorySpace>
        &cfeFieldAtSource =
          (numComponents == d_cfeFieldAtSourceScratch.getNumberComponents()) ?
            d_cfeFieldAtSourceScratch :
            d_cfeFieldAtSourceScratchSmall;
      utils::DiscontiguousDataOperations<ValueTypeBasisCoeff, memorySpace>::
        copyFromDiscontiguousMemory(inField.begin(),
                                    cfeFieldAtSource.begin(),
                                    mapToSource.data(),
                                    mapToSource.size(),
                                    numComponents,
                                    d_linAlgOpContext->getBlasStream());

      // Reading the field at the pre-images of the image basis's own
      // classical nodes gives those nodes' coefficients directly, this
      // operation's target points having been baked from them.
      utils::MemoryStorage<ValueTypeBasisCoeff, memorySpace>
        &valuesAtTargetPoints = d_valuesAtTargetPointsScratch;
      fieldTransfer->interpolateAtTargetPoints(cfeFieldAtSource,
                                               valuesAtTargetPoints);

      utils::throwException<utils::InvalidArgument>(
        fieldTransfer->nLocallyOwnedTargetPoints() == mapToImage.size(),
        "KPtSymmFieldRotatorFE::rotateToImage was given a field transfer "
        "whose target points are not this rank's classical dofs, so the "
        "values read there cannot be taken for their coefficients.");
      utils::DiscontiguousDataOperations<ValueTypeBasisCoeff, memorySpace>::
        copyToDiscontiguousMemory(valuesAtTargetPoints.data(),
                                  outField.begin(),
                                  mapToImage.data(),
                                  mapToImage.size(),
                                  numComponents,
                                  d_linAlgOpContext->getBlasStream());

      // The enriched coefficients permute with the atoms and mix within
      // each shell. The destination atom generally sits elsewhere in the
      // domain, so its owner is told rather than read from.
      if (d_hasEnrichment)
        {
          auto            pattern = d_enrichmentPattern.at(symOpIndex);
          const size_type numEnrichmentLocal =
            pattern->localOwnedSize() + pattern->localGhostSize();
          // accumulateInsertLocallyOwned adds into what it is given, so the
          // reused scratch is cleared first
          utils::MemoryStorage<ValueTypeBasisCoeff, memorySpace>
            &enrichmentBuffer = d_enrichmentBufferScratch;
          enrichmentBuffer.setValue(ValueTypeBasisCoeff());

          for (const auto &thisShell : d_enrichmentShellRotation.at(symOpIndex))
            {
              const size_type numM = 2 * thisShell.l + 1;
              // gathered because a shell's m are neither adjacent nor
              // ordered in the basis's own indexing
              utils::MemoryStorage<ValueTypeBasisCoeff, memorySpace> &shellIn =
                d_shellInScratch;
              utils::MemoryStorage<ValueTypeBasisCoeff, memorySpace> &shellOut =
                d_shellOutScratch;
              utils::DiscontiguousDataOperations<ValueTypeBasisCoeff,
                                                 memorySpace>::
                copyFromDiscontiguousMemory(inField.begin(),
                                            shellIn.data(),
                                            thisShell.srcLocalInField.data(),
                                            numM,
                                            numComponents,
                                            d_linAlgOpContext->getBlasStream());

              // N_A(S^-1 r) expands over the destination atom's shell as
              // sum_m' T_{m m'} N_{m'}, so the coefficient arriving at m'
              // is sum_m T_{m m'} d_m, that is T transposed times d.
              linearAlgebra::blasLapack::
                gemm<ValueTypeBasisCoeff, ValueTypeBasisCoeff, memorySpace>(
                  'N',
                  'T',
                  numComponents,
                  numM,
                  numM,
                  (ValueTypeBasisCoeff)1.0,
                  shellIn.data(),
                  numComponents,
                  d_twigUInv.at(symOpIndex)[thisShell.l].data(),
                  numM,
                  (ValueTypeBasisCoeff)0.0,
                  shellOut.data(),
                  numComponents,
                  *d_linAlgOpContext);

              utils::DiscontiguousDataOperations<ValueTypeBasisCoeff,
                                                 memorySpace>::
                copyToDiscontiguousMemory(shellOut.data(),
                                          enrichmentBuffer.data(),
                                          thisShell.dstLocalInBuffer.data(),
                                          numM,
                                          numComponents,
                                          d_linAlgOpContext->getBlasStream());
            }

          // the permutation is one to one, so each owned destination has a
          // single contributor and inserting is well defined
          if (d_enrichmentCommunicatorBlock == 0)
            d_enrichmentCommunicatorBlock = numComponents;
          else if (numComponents != d_enrichmentCommunicatorBlock &&
                   numComponents != d_enrichmentCommunicatorBlockSmall)
            {
              d_enrichmentCommunicatorSmall.clear();
              d_enrichmentCommunicatorBlockSmall = numComponents;
            }
          auto &communicatorOfSymOp =
            (numComponents == d_enrichmentCommunicatorBlock) ?
              d_enrichmentCommunicator :
              d_enrichmentCommunicatorSmall;
          if (communicatorOfSymOp.count(symOpIndex) == 0)
            {
              communicatorOfSymOp[symOpIndex] = std::make_shared<
                utils::mpi::MPICommunicatorP2P<ValueTypeBasisCoeff,
                                               memorySpace>>(
                pattern, numComponents, [this]() {
                  return d_linAlgOpContext->getBlasStream();
                });
            }
          communicatorOfSymOp.at(symOpIndex)
            ->accumulateInsertLocallyOwned(enrichmentBuffer);

          const auto &mapEnrichmentToImage =
            d_mapOwnedEnrichmentToImageLocal.at(kImage);
          utils::DiscontiguousDataOperations<ValueTypeBasisCoeff, memorySpace>::
            copyToDiscontiguousMemory(enrichmentBuffer.data(),
                                      outField.begin(),
                                      mapEnrichmentToImage.data(),
                                      mapEnrichmentToImage.size(),
                                      numComponents,
                                      d_linAlgOpContext->getBlasStream());
        }

      outField.updateGhostValues();
    }

  } // end of namespace basis
} // end of namespace dftefe
