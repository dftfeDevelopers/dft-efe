# Unit tests for src/linearAlgebra. Sources stay in src/ beside this file.
#
# Ten further targets are commented out in the ReFrame listfile and are left
# out here. None of these tests reads or writes a file, so none takes DATA.

foreach(target TestBlasLapackDoubleGemmHost
               TestBlasLapackComplexDoubleGemmHost
               TestNewtonRaphsonSolverDouble)
  add_dftefe_unit_test(NAME ${target}
                       SOURCE src/${target}.cpp
                       LIBS dft-efe-linalg
                       RANKS 1
                       LABELS unit fast cpu serial linearAlgebra)
endforeach()

# These link MPI but no ReFrame .py ever gave them a rank count, so they
# have only run on one rank. The rank count is kept at one here so the
# migration changes nothing; raising it is a separate decision.
foreach(target TestParallelMultiVectorCholeskyGSHostDouble
               TestParallelMultiVectorCholeskyGSHostComplexDouble
               TestParallelMultiVectorMultipassLowdinHostDouble
               TestParallelMultiVectorMultipassLowdinHostComplexDouble
               TestLanczosEigenSolverHostDouble
               TestRayleighRitzHostDouble
               TestCGLinearSolverSerialHostDouble
               TestCGLinearSolverSerialHostComplexDouble)
  add_dftefe_unit_test(NAME ${target}
                       SOURCE src/${target}.cpp
                       LIBS dft-efe-linalg
                       RANKS 1
                       MPI
                       LABELS unit fast cpu serial linearAlgebra)
endforeach()

# The pair is 100x100 with a degree 100 filter, so the arithmetic is small
# and a run that needs a minute is a bug in the solve, not a budget to raise.
foreach(target TestChebyshevFilteredEigenSolveHostDouble
               TestChebyshevFilteredEigenSolveHostComplexDouble)
  add_dftefe_unit_test(NAME ${target}
                       SOURCE src/${target}.cpp
                       LIBS dft-efe-linalg
                       RANKS 1
                       MPI
                       LABELS unit fast cpu serial linearAlgebra)
endforeach()

# TestSerialVectorDoubleAddDevice and TestSerialVectorComplexDoubleAddDevice
# are declared in the ReFrame listfile but their .cpp files are not in the
# tree, so a GPU configure of that project fails. They are left out.
foreach(target TestBlasLapackDoubleGemmDevice
               TestBlasLapackComplexDoubleGemmDevice)
  add_dftefe_unit_test(NAME ${target}
                       SOURCE src/${target}.cpp
                       LIBS dft-efe-linalg
                       RANKS 1
                       GPU
                       LABELS unit fast gpu serial linearAlgebra)
endforeach()
