# Root of the dft-efe test suite. Reached from the top-level CMakeLists.txt
# when BUILD_TESTS is ON, so every test links the libraries that build
# already produced rather than rebuilding them.

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(DftefeTestHelpers)

add_subdirectory(utils)
add_subdirectory(atoms)
add_subdirectory(quadrature)
add_subdirectory(electrostatics)
add_subdirectory(linearAlgebra)
add_subdirectory(basis)
add_subdirectory(ksdft)
add_subdirectory(system)
