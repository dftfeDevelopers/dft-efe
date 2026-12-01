import sys
import os
import textwrap
import traceback

cmake_dict = {'ELPA_DIR':['', 'Path to ELPA installation',
                                                '--ELPA_DIR=/path/to/ELPA/installation'],
              'SCALAPACK_LIBRARIES':['', 'Path to SCALAPACK libraries',
                                                '--SCALAPACK_LIBRARIES=/path/to/SCALAPACK/libraries'],                                            
              'BOOST_DIR':['','Path to the boost installation',
                                   '--DEALII_PATH=/path/to/boost/installation'],
              'DEALII_PATH':['','Path to the deal.ii installation',
                                   '--DEALII_PATH=/path/to/deal.ii/installation'],
               'DEAL_II_CXX_FLAGS_RELEASE':['','CXX flages release the deal.ii installation',
                                   '--DEAL_II_CXX_FLAGS_RELEASE="-O2"'],
              'CMAKE_BUILD_TYPE':['', 'Build type Debug/Release',
                                  '--CMAKE_BUILD_TYPE=Debug'],                     
              'CMAKE_C_COMPILER':['', 'C compiler to use',
                                  '--CMAKE_C_COMPILER=gcc'],
              'CMAKE_C_FLAGS':['','C compiler flags',
                               '--CMAKE_C_FLAGS="-g -O2"'], 
              'CMAKE_CXX_COMPILER':['', 'C++ compiler to use',
                                  '--CMAKE_CXX_COMPILER=gcc'],
              'CMAKE_CXX_FLAGS':['','C++ compiler flags',
                                 '--CMAKE_CXX_FLAGS="-g -O2"'], 
              'CMAKE_CXX_FLAGS_RELEASE':['','C++ compiler flags',
                                 '--CMAKE_CXX_FLAGS_RELEASE="-g -O2"'],                                
              'ENABLE_MPI':['ON','''ON or OFF based on whether to use MPI '''\
                           '''or not. Default=ON''',
                             '--ENABLE_MPI=ON'],
              'ENABLE_MPI_DEVICE_AWARE':['ON','''ON or OFF based on whether '''\
                           '''the MPI library is device or cuda aware. Must have '''\
                           '''--ENABLE_MPI=ON for it to make sense. Default=OFF''',
                             '--ENABLE_MPI_DEVICE_AWARE=OFF'],                             
              'MPI_C_COMPILER':['', '''MPI C compiler to use. Must have
                                --ENABLE_MPI=ON for it to make sense.''',
                                  '--MPI_C_COMPILER=mpicc'],
              'MPI_CXX_COMPILER':['', '''MPI C++ compiler to use. Must have
                                  --ENABLE_MPI=ON for it to make sense.''',
                                  '--MPI_CXX_COMPILER=mpicc++'],
              'ENABLE_GPU':['OFF','ON or OFF based on whether to use GPU or not',
                             '--ENABLE_GPU=OFF/ON'],
              'GPU_LANG':['OFF','ON or OFF based on whether to use GPU or not',
                             '--GPU_LANG=cuda/hip/sycl'],
              'GPU_VENDOR':['OFF','ON or OFF based on whether to use GPU or not',
                             '--GPU_VENDOR=nvidia/amd/intel'],
              'CMAKE_CUDA_FLAGS':['','Additional flags for CUDA',
                                  '''--CMAKE_CUDA_FLAGS="-I'$MPICH_DIR'/include -arch=sm_80"'''],
              'CMAKE_CUDA_ARCHITECTURES':['','Additional flags for CUDA',
                                  '''--CMAKE_CUDA_ARCHITECTURES="80"'''],
              'CMAKE_HIP_FLAGS':['','Additional flags for CUDA',
                                  '''--CMAKE_CUDA_FLAGS="-I'$MPICH_DIR'/include -arch=sm_80"'''],
              'CMAKE_HIP_ARCHITECTURES':['','Additional flags for CUDA',
                                  '''--CMAKE_CUDA_ARCHITECTURES="80"'''],
              'CMAKE_SYCL_FLAGS':['','Additional flags for SYCL',
                                  '''"--intel -fsycl -O2 -fsycl-targets=spir64_gen -Xsycl-target-backend \"-device pvc\" -fp-model=precise"'''],
              'LIBXML_LIBRARIES': ['', 'Path to libxml2 libraries',
                                  '''--LIBXML_LIBRARIES=
                                   "-L/path/to/libxml2/libraries -lxml2"
                                  '''],
              'LIBXML_PATH': ['', 'Path to libxml2 include director',
                                  '''--LIBXML_PATH=
                                   "/path/to/libxml2/include"
                                  '''],
              'LIBXC_DIR':['', 'Path to LIBXC installation',
                                    '--LIBXC_DIR=/path/to/LIBXC/installation'],
              'LIBXC_LIBRARY': ['', 'Path to libxc libraries',
                                  '''--LIBXC_LIBRARY=
                                   "-L/path/to/libxc/library"
                                  '''],
              'SPGLIB_DIR':['', 'Path to spglib installation (optional; '
                                'enables k-point symmetrization)',
                                    '--SPGLIB_DIR=/path/to/spglib/installation'],
              'SIMDJSON_DIR':['', 'Path to simdjson installation (optional; '
                                'fetched at configure time if not given)',
                                    '--SIMDJSON_DIR=/path/to/simdjson/installation']}

def sanityCheck(string):
    if '=' not in string:
        raise Exception('''Invalid command line option ''' + string + 
                        ''' passed. Maybe you forgot to use "=" to assign'''\
                        '''the option?''')

def splitString(string):
    if string[:2] != "--":
        raise Exception('''Invalid command line option ''' + string + 
                        ''' passed. Maybe you forgot to prefix with "--"?''')
    pos = string.find('=')
    return string[2:pos], string[pos+1:]

def wrapInDoubleQuotes(string):
    return '"'+ string +'"'


if __name__ == "__main__":

    
    numArgs = len(sys.argv)
    if numArgs < 2:
        raise ValueError('''No options passed to configure. Use python ''' \
                             '''configure.py --help to see the options''')

    if sys.argv[1] == '--help' or sys.argv[1] == '-h':
        print('Options')
        print('--------')
        max_key_length = 0
        for key in cmake_dict:
            if(len(key) > max_key_length):
                max_key_length = len(key)

        for key in cmake_dict:
            value = cmake_dict[key]
            print("--{0:<{1}}\t{2}".format(key,max_key_length,value[1]))
            print("\t"+' '*(max_key_length-2)+'e.g.,'+value[2]+"\n")
    
    else:
        if not 'DFTEFE_PATH' in os.environ:
            raise KeyError('''DFTEFE_PATH is not set. Please use export'''\
                 '''DFTEFE_PATH=/path/to/dft-efe/parent/folder''')
        else:
            DFTEFE_PATH = os.environ['DFTEFE_PATH']

        f = open('CMakeConfigOptions.txt','w')
        print('DFTEFE_PATH='+ '"' + DFTEFE_PATH + '"', file=f)
        for i in range(1,numArgs):
            arg = sys.argv[i]
            sanityCheck(arg)
            key,value = splitString(arg)
            cmake_dict[key][0] = value


        for key in cmake_dict:
            value = cmake_dict[key][0]
            if key not in ['ENABLE_MPI', 'ENABLE_MPI_DEVICE_AWARE', 'ENABLE_CUDA', 'CMAKE_BUILD_TYPE', 'CMAKE_C_COMPILER',
                           'CMAKE_CXX_COMPILER', 'MPI_C_COMPILER',
                           'MPI_CXX_COMPILER']:
                value = wrapInDoubleQuotes(value)
            
            print(key + '=' +  value, file=f)

        f.close()

