/******************************************************************************
 * Copyright (c) 2022.                                                        *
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
* @author Ian C. Lin.
 */

#include <linearAlgebra/BlasLapack.h>
#include <vector>
#include <algorithm>
#include <random>
#include <chrono>
#include <cmath>
#include <cassert>
#include <iostream>

#ifdef DFTEFE_WITH_DEVICE
#  ifdef DFTEFE_WITH_DEVICE_LANG_CUDA
#    include <cuda_runtime.h>
#    include <cublas_v2.h>
#  endif
#  ifdef DFTEFE_WITH_DEVICE_LANG_HIP
#    define HIPBLAS_V2
#    include <hip/hip_runtime.h>
#    include <hip/hip_complex.h>
#    include <hipblas.h>
#  endif
#endif


#ifdef DFTEFE_WITH_DEVICE_LANG_CUDA
#define CHECK_CUDA(call) \
    do { \
        if ((call) != cudaSuccess) { \
            std::cerr << "CUDA error at line " << __LINE__ << std::endl; \
            std::exit(EXIT_FAILURE); \
        } \
    } while (0)

#define CHECK_CUBLAS(call) \
    do { \
        if ((call) != CUBLAS_STATUS_SUCCESS) { \
            std::cerr << "cuBLAS error at line " << __LINE__ << std::endl; \
            std::exit(EXIT_FAILURE); \
        } \
    } while (0)
#endif // DFTEFE_WITH_DEVICE_LANG_CUDA

#ifdef DFTEFE_WITH_DEVICE_LANG_HIP
#define CHECK_HIP(call) \
    do { \
        if ((call) != hipSuccess) { \
            std::cerr << "HIP error at line " << __LINE__ << std::endl; \
            std::exit(EXIT_FAILURE); \
        } \
    } while (0)

#define CHECK_HIPBLAS(call) \
    do { \
        if ((call) != HIPBLAS_STATUS_SUCCESS) { \
            std::cerr << "hipBLAS error at line " << __LINE__ << std::endl; \
            std::exit(EXIT_FAILURE); \
        } \
    } while (0)
#endif // DFTEFE_WITH_DEVICE_LANG_HIP


#ifdef DFTEFE_WITH_DEVICE
// The strided batched gemm benchmark. It is not the test: it needs eight
// arguments, so it runs only when they are given on the command line.
int
runGemmBenchmark(int argc, char **argv)
{
    using namespace dftefe::linearAlgebra::blasLapack;
    const dftefe::utils::MemorySpace  Device = dftefe::utils::MemorySpace::DEVICE;
    const dftefe::utils::MemorySpace  Host   = dftefe::utils::MemorySpace::HOST;
    if(argc < 9){
        std::cout<<"Usage:\n";
        std::cout<<"batch M N K factorx factory factorz streams\n";
        return 0;
    }

    int batch_size = std::atoi(argv[1]);
    int MSize      = std::atoi(argv[2]);
    int NSize      = std::atoi(argv[3]);
    int KSize      = std::atoi(argv[4]);
    int factorx    = std::atoi(argv[5]);
    int factory    = std::atoi(argv[6]);
    int factorz    = std::atoi(argv[7]);
    int streams    = std::atoi(argv[8]);

    // =============================
    // Variable sizes
    // =============================
    std::vector<int> M(batch_size),
                     N(batch_size),
                     K(batch_size);

    for(int i=0;i<batch_size;++i){
        M[i] = MSize + (MSize * (factorx - 1) * i) / (batch_size - 1);
        N[i] = NSize + (NSize * (factory - 1) * i) / (batch_size - 1);
        K[i] = KSize + (KSize * (factorz - 1) * i) / (batch_size - 1);
    }

    // Shuffle the batch randomly
    std::mt19937 gen(42); // fixed seed for reproducibility
    std::vector<int> indices(batch_size);
    for(int i = 0; i < batch_size; ++i) indices[i] = i;
    std::shuffle(indices.begin(), indices.end(), gen);

    // Apply the shuffle
    std::vector<int> M_shuffled(batch_size), N_shuffled(batch_size), K_shuffled(batch_size);
    for(int i = 0; i < batch_size; ++i) {
        M_shuffled[i] = M[indices[i]];
        N_shuffled[i] = N[indices[i]];
        K_shuffled[i] = K[indices[i]];
        std::cout << M_shuffled[i] << "\n";
    }

    // Replace original vectors
    M = std::move(M_shuffled);
    N = std::move(N_shuffled);
    K = std::move(K_shuffled);

    // =============================
    // Offsets
    // =============================

    long long totalA=0,totalB=0,totalC=0;

    for(int i=0;i<batch_size;++i){
        totalA+=(long long)M[i]*K[i];
        totalB+=(long long)K[i]*N[i];
        totalC+=(long long)M[i]*N[i];
    }

    // =============================
    // Host buffers (column-major)
    // =============================
    std::vector<std::complex<double>> colMajA(totalA),
                        colMajB(totalB),
                        C(totalC,{0.0,0.0}),
                        Cref(totalC,{0.0,0.0});

    std::uniform_real_distribution<double> dist(0.0,1.0);

    for(long long i=0;i<totalA;++i) colMajA[i]={dist(gen), dist(gen)};
    for(long long i=0;i<totalB;++i) colMajB[i]={dist(gen), dist(gen)};

    // =============================
    // Device storage using framework
    // =============================

    dftefe::utils::MemoryStorage<std::complex<double>, Device> dA(colMajA.size(), {0.0,0.0});
    dftefe::utils::MemoryStorage<std::complex<double>, Device> dB(colMajB.size(), {0.0,0.0});
    dftefe::utils::MemoryStorage<std::complex<double>, Device> dC(C.size(), {0.0,0.0});

    dftefe::utils::MemoryTransfer<Device, Host>
        ::copy(colMajA.size(), dA.data(), colMajA.data());

    dftefe::utils::MemoryTransfer<Device, Host>
        ::copy(colMajB.size(), dB.data(), colMajB.data());

    // =============================
    // Strides & dims
    // =============================
    std::vector<dftefe::size_type> strideA(batch_size),
                           strideB(batch_size),
                           strideC(batch_size),
                           m(batch_size),
                           n(batch_size),
                           k(batch_size),
                           ldda(batch_size),
                           lddb(batch_size),
                           lddc(batch_size);

    for(int i=0;i<batch_size;++i){
        strideA[i]=M[i]*K[i];
        strideB[i]=K[i]*N[i];
        strideC[i]=M[i]*N[i];
        m[i]=M[i];
        n[i]=N[i];
        k[i]=K[i];
        ldda[i]=M[i];
        lddb[i]=K[i];
        lddc[i]=M[i];
    }

    std::complex<double> alpha=1.0, beta=0.0;
    std::vector<char> transA(batch_size, 'N');
    std::vector<char> transB(batch_size, 'N');

    // =============================
    // CPU reference
    // =============================
    dftefe::linearAlgebra::LinAlgOpContext<Host> host_context;

    gemmStridedVarBatched<std::complex<double>,std::complex<double>,Host>(
        batch_size,transA.data(), transB.data(),
        strideA.data(), strideB.data(), strideC.data(),
        m.data(), n.data(), k.data(),
        alpha,
        colMajA.data(), ldda.data(),
        colMajB.data(), lddb.data(),
        beta,
        Cref.data(), lddc.data(),
        host_context
    );

    double cpu_ms = 0.0;

    int NUM_ITERS = 10;

    for(int iter=0; iter<NUM_ITERS; ++iter)
    {
        std::fill(Cref.begin(), Cref.end(), 0.0);

        auto start = std::chrono::high_resolution_clock::now();

        gemmStridedVarBatched<std::complex<double>,std::complex<double>,Host>(
            batch_size,transA.data(), transB.data(),
            strideA.data(), strideB.data(), strideC.data(),
            m.data(), n.data(), k.data(),
            alpha,
            colMajA.data(), ldda.data(),
            colMajB.data(), lddb.data(),
            beta,
            Cref.data(), lddc.data(),
            host_context
        );

        auto end = std::chrono::high_resolution_clock::now();

        cpu_ms += std::chrono::duration<double,std::milli>(end-start).count();
    }

    cpu_ms /= NUM_ITERS;

    std::cout<<"CPU avg time: "<<cpu_ms<<" ms\n";

    // =============================
    // GPU run
    // =============================
    dftefe::linearAlgebra::LinAlgOpContext<Device> device_context(streams);

    gemmStridedVarBatched<std::complex<double>,std::complex<double>,Device>(
        batch_size,transA.data(), transB.data(),
        strideA.data(), strideB.data(), strideC.data(),
        m.data(), n.data(), k.data(),
        alpha,
        dA.data(), ldda.data(),
        dB.data(), lddb.data(),
        beta,
        dC.data(), lddc.data(),
        device_context
    );

    double gpu_compute_ms = 0.0;

    for(int iter=0; iter<NUM_ITERS; ++iter)
    {
        dC.setValue(0);   // or your equivalent zeroing

        auto start = std::chrono::high_resolution_clock::now();

        gemmStridedVarBatched<std::complex<double>,std::complex<double>,Device>(
            batch_size,transA.data(), transB.data(),
            strideA.data(), strideB.data(), strideC.data(),
            m.data(), n.data(), k.data(),
            alpha,
            dA.data(), ldda.data(),
            dB.data(), lddb.data(),
            beta,
            dC.data(), lddc.data(),
            device_context
        );

        auto end = std::chrono::high_resolution_clock::now();

        gpu_compute_ms +=
            std::chrono::duration<double,std::milli>(end-start).count();
    }

    gpu_compute_ms /= NUM_ITERS;

    std::cout<<"GPU compute avg time: "
            << gpu_compute_ms<<" ms\n";

    // Copy back
    dftefe::utils::MemoryTransfer<Host, Device>
        ::copy(C.size(), C.data(), dC.data());

    // =============================
    // Error check
    // =============================
    double max_err=0.0;
    for(long long i=0;i<totalC;++i)
        max_err = std::max(max_err,
                           std::abs(C[i]-Cref[i]));

    std::cout<<"Max abs error: "<<max_err<<"\n";

#ifdef DFTEFE_WITH_DEVICE_LANG_CUDA
// ============================================
// Padded Strided Batched GEMM (single large buffer)
// ============================================
int Mmax = *std::max_element(M.begin(), M.end());
int Nmax = *std::max_element(N.begin(), N.end());
int Kmax = *std::max_element(K.begin(), K.end());

long long strideApad = (long long)Mmax*Kmax;
long long strideBpad = (long long)Kmax*Nmax;
long long strideCpad = (long long)Mmax*Nmax;

std::cout << "Max. Elements: " <<  Mmax << " " << Nmax << " " << Kmax << " " << "\n" ;

cuDoubleComplex *dA_big, *dB_big, *dC_big;
CHECK_CUDA(cudaMalloc((void**)&dA_big, strideApad*batch_size*sizeof(cuDoubleComplex)));
CHECK_CUDA(cudaMalloc((void**)&dB_big, strideBpad*batch_size*sizeof(cuDoubleComplex)));
CHECK_CUDA(cudaMalloc((void**)&dC_big, strideCpad*batch_size*sizeof(cuDoubleComplex)));

// zero out padding
CHECK_CUDA(cudaMemset(dA_big, 0, strideApad*batch_size*sizeof(cuDoubleComplex)));
CHECK_CUDA(cudaMemset(dB_big, 0, strideBpad*batch_size*sizeof(cuDoubleComplex)));
CHECK_CUDA(cudaMemset(dC_big, 0, strideCpad*batch_size*sizeof(cuDoubleComplex)));

cublasHandle_t handle;
CHECK_CUBLAS(cublasCreate(&handle));
cuDoubleComplex alphacu = make_cuDoubleComplex(1.0,0.0);
cuDoubleComplex betacu  = make_cuDoubleComplex(0.0,0.0);

// Warmup
CHECK_CUBLAS(
    cublasZgemmStridedBatched(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        Mmax, Nmax, Kmax,
        &alphacu,
        dA_big, Mmax, strideApad,
        dB_big, Kmax, strideBpad,
        &betacu,
        dC_big, Mmax, strideCpad,
        batch_size
    )
);
CHECK_CUDA(cudaDeviceSynchronize());



// Timing loop
double total_batched_ms = 0.0;
for(int iter=0; iter<NUM_ITERS; ++iter) {
    auto start = std::chrono::high_resolution_clock::now();

    CHECK_CUBLAS(
        cublasZgemmStridedBatched(
            handle,
            CUBLAS_OP_N, CUBLAS_OP_N,
            Mmax, Nmax, Kmax,
            &alphacu,
            dA_big, Mmax, strideApad,
            dB_big, Kmax, strideBpad,
            &betacu,
            dC_big, Mmax, strideCpad,
            batch_size
        )
    );
    CHECK_CUDA(cudaDeviceSynchronize());

    auto end = std::chrono::high_resolution_clock::now();
    total_batched_ms += std::chrono::duration<double,std::milli>(end-start).count();
}
double batched_ms = total_batched_ms / NUM_ITERS;
std::cout << "GPU padded strided batched avg time: " << batched_ms << " ms\n";
#endif // DFTEFE_WITH_DEVICE_LANG_CUDA

#ifdef DFTEFE_WITH_DEVICE_LANG_HIP
// ============================================
// Padded Strided Batched GEMM (single large buffer)
// ============================================
int Mmax = *std::max_element(M.begin(), M.end());
int Nmax = *std::max_element(N.begin(), N.end());
int Kmax = *std::max_element(K.begin(), K.end());

long long strideApad = (long long)Mmax*Kmax;
long long strideBpad = (long long)Kmax*Nmax;
long long strideCpad = (long long)Mmax*Nmax;

std::cout << "Max. Elements: " <<  Mmax << " " << Nmax << " " << Kmax << " " << "\n" ;

hipDoubleComplex *dA_big, *dB_big, *dC_big;
CHECK_HIP(hipMalloc((void**)&dA_big, strideApad*batch_size*sizeof(hipDoubleComplex)));
CHECK_HIP(hipMalloc((void**)&dB_big, strideBpad*batch_size*sizeof(hipDoubleComplex)));
CHECK_HIP(hipMalloc((void**)&dC_big, strideCpad*batch_size*sizeof(hipDoubleComplex)));

// zero out padding
CHECK_HIP(hipMemset(dA_big, 0, strideApad*batch_size*sizeof(hipDoubleComplex)));
CHECK_HIP(hipMemset(dB_big, 0, strideBpad*batch_size*sizeof(hipDoubleComplex)));
CHECK_HIP(hipMemset(dC_big, 0, strideCpad*batch_size*sizeof(hipDoubleComplex)));

hipblasHandle_t handle;
CHECK_HIPBLAS(hipblasCreate(&handle));
hipDoubleComplex alphacu = make_hipDoubleComplex(1.0,0.0);
hipDoubleComplex betacu  = make_hipDoubleComplex(0.0,0.0);

// Warmup
CHECK_HIPBLAS(
    hipblasZgemmStridedBatched(
        handle,
        HIPBLAS_OP_N, HIPBLAS_OP_N,
        Mmax, Nmax, Kmax,
        &alphacu,
        dA_big, Mmax, strideApad,
        dB_big, Kmax, strideBpad,
        &betacu,
        dC_big, Mmax, strideCpad,
        batch_size
    )
);
CHECK_HIP(hipDeviceSynchronize());



// Timing loop
double total_batched_ms = 0.0;
for(int iter=0; iter<NUM_ITERS; ++iter) {
    auto start = std::chrono::high_resolution_clock::now();

    CHECK_HIPBLAS(
        hipblasZgemmStridedBatched(
            handle,
            HIPBLAS_OP_N, HIPBLAS_OP_N,
            Mmax, Nmax, Kmax,
            &alphacu,
            dA_big, Mmax, strideApad,
            dB_big, Kmax, strideBpad,
            &betacu,
            dC_big, Mmax, strideCpad,
            batch_size
        )
    );
    CHECK_HIP(hipDeviceSynchronize());

    auto end = std::chrono::high_resolution_clock::now();
    total_batched_ms += std::chrono::duration<double,std::milli>(end-start).count();
}
double batched_ms = total_batched_ms / NUM_ITERS;
std::cout << "GPU padded strided batched avg time: " << batched_ms << " ms\n";
#endif // DFTEFE_WITH_DEVICE_LANG_HIP

#ifdef DFTEFE_WITH_DEVICE_LANG_SYCL
  // The vendor comparison above is written against the vendor BLAS directly
  // and has no oneMKL counterpart here, so under SYCL the benchmark reports
  // only the framework timings computed above.
#endif // DFTEFE_WITH_DEVICE_LANG_SYCL

  return 0;
}
#endif // DFTEFE_WITH_DEVICE

// What is tested: the DEVICE instantiation of linearAlgebra::blasLapack::gemm
// for complex double, on a column major 10x5 by 5x3 product of fixed
// matrices, against a reference product computed offline.
// Passes if: real and imaginary parts of every entry match to gemmTolerance.

int
main(int argc, char **argv)
{
#ifdef DFTEFE_WITH_DEVICE
  if (argc >= 9)
    return runGemmBenchmark(argc, argv);

  const dftefe::utils::MemorySpace Host   = dftefe::utils::MemorySpace::HOST;
  const dftefe::utils::MemorySpace Device = dftefe::utils::MemorySpace::DEVICE;
  using namespace dftefe::linearAlgebra::blasLapack;
  using namespace std::complex_literals;
   dftefe::size_type Am = 10, An = 5, Bm = An, Bn = 3, Cm = Am, Cn = Bn;

   std::vector<std::complex<double>> colMajA = {
     6.5163-7.3605i, 0.7668+8.8410i, 9.9227+9.1227i, -8.4365+1.5042i, -1.1464-8.8044i, -7.8669-5.3044i, 9.2380-2.9368i, -9.9073+6.4239i, 5.4982-9.6919i, 6.3461-9.1395i, 7.3739-6.6202i, -8.3113+2.9823i, -2.0043+4.6344i, -4.8026+2.9549i, 6.0014-0.9815i, -1.3717+0.9402i, 8.2130-4.0736i, -6.3631+4.8939i, -4.7239-6.2209i, -7.0892+3.7355i, -7.2786-6.3298i, 7.3858-2.6303i, 1.5941+2.5124i, 0.9972+5.6045i, -7.1009-8.3775i, 7.0606+8.5877i, 2.4411+5.5143i, -2.9810-0.2642i, 0.2650-1.2828i, -1.9638-1.0643i, -8.4807-3.8730i, -5.2017+0.1702i, -7.5336+0.2154i, -6.3218+6.3526i, -5.2009+5.8966i, -1.6547+2.8864i, -9.0069-2.4278i, 8.0543+6.2316i, 8.8957+0.6565i, -0.1827-2.9855i, -0.2149+8.7800i, -3.2456+7.5189i, 8.0011+1.0031i, -2.6151+2.4495i, -7.7759+1.7409i, 5.6050-5.8452i, -2.2052-3.9751i, -5.1662-0.5815i, -1.9218-5.3902i, -8.0709+6.8862i};

   std::vector<std::complex<double>> colMajB    = {-6.1047+1.8979i, -5.4816-4.7558i, -6.5858+2.0569i, -5.4467+4.2243i, -1.2860-5.5651i, -3.7780-7.6516i, 8.4676-4.0665i, -1.3959-3.6244i, -6.3037-1.5167i, 8.0976+0.1572i, 9.5950-8.2897i, -1.2226-4.7504i, -7.7776+6.0203i, -4.8387-9.4156i, -1.8256+8.5771i};

   std::vector<std::complex<double>> colMajCRef = {74.92997043000+60.41177740000i, 68.68128451000-11.33054285000i, -25.11192585000-144.81250496000i, 95.52346107000-103.31332342000i, 73.24681851000+55.92558929000i, -36.99845809000-69.59977720000i, -102.60633765000-20.00364712000i, 59.83337972000-29.39511641000i, -96.71910555000+186.79008085000i, 112.66095147000+135.59545175000i, -13.73630099000+35.46105722000i, -7.75695628000+63.87618727000i, 153.51847755000-52.83320611000i, 61.57782105000+80.95033363000i, -58.17323841000+30.34237712000i, 63.72613459000-5.94065997000i, 48.04782842000-147.59750358000i, -27.25546966000+73.00649468000i, -235.04215973000-99.67046561000i, -209.67549601000+128.62316201000i, -14.58470454000-65.44681352000i, 31.57340509000+185.82008578000i, 183.04524314000+135.87391121000i, -15.89947478000+67.86778036000i, 89.62708261000-129.31182216000i, -144.84031490000+55.75960501000i, 41.56047283000-82.08987665000i, 48.11566773000+2.87984341000i, -32.82382050000-190.53171849000i, -38.33508665000-180.36641389000i};

   std::vector<std::complex<double>> C(Cm * Cn, 0.0);

   dftefe::utils::MemoryStorage<std::complex<double>, Device> dA(colMajA.size(), 0);
   dftefe::utils::MemoryStorage<std::complex<double>, Device> dB(colMajB.size(), 0);
   dftefe::utils::MemoryStorage<std::complex<double>, Device> dC(C.size(), 0);

   dftefe::utils::MemoryTransfer<Device, Host>::copy(colMajA.size(), dA.data(), colMajA.data());
   dftefe::utils::MemoryTransfer<Device, Host>::copy(colMajB.size(), dB.data(), colMajB.data());

   int lda = Am, ldb = Bm, ldc = Cm;

   std::complex<double> alpha = 1.0+0.0i, beta = 0.0+0.0i;


   dftefe::linearAlgebra::LinAlgOpContext<Device> laoc;


   gemm<std::complex<double>, std::complex<double>, Device>(
        'N',
        'N',
        Am,
        Cn,
        An,
        alpha,
        dA.data(),
        lda,
        dB.data(),
        ldb,
        beta,
        dC.data(),
        ldc,
        laoc);

   dftefe::utils::MemoryTransfer<Host, Device>::copy(C.size(), C.data(), dC.data());

  // run test
  bool testPass = false;

  const double gemmTolerance = 1e-12;

  bool   allEntriesMatch = true;
  double maxAbsError     = 0.0;
  for (dftefe::size_type i = 0; i < C.size(); ++i)
    {
      maxAbsError = std::max(maxAbsError, std::abs(C[i] - colMajCRef[i]));
      if (std::fabs(C[i].real() - colMajCRef[i].real()) > gemmTolerance ||
          std::fabs(C[i].imag() - colMajCRef[i].imag()) > gemmTolerance)
        allEntriesMatch = false;
    }

  std::cout << "max abs error of column major device gemm: " << maxAbsError
            << "\n";

  if (allEntriesMatch)
    testPass = true;

  return testPass ? 0 : 1;

#else
  return 0;
#endif
}
