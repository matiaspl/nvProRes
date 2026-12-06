cmake_minimum_required(VERSION 3.18)
project(nvProRes VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(NVPRORES_WITH_CUDA "Build the CUDA backend" ON)
option(NVPRORES_WITH_TESTS "Build tests and tools" ON)
option(NVPRORES_CUDA_EMULATION "Also build the CUDA backend against the CPU CUDA emulator (tests)" ON)

set(NVPRORES_SOURCES
  src/pr_layout.cpp
  src/pr_cpu.cpp
  src/pr_api.cpp
)

set(NVPRORES_WARNINGS -Wall -Wextra -Wno-unused-parameter)

add_library(nvprores SHARED ${NVPRORES_SOURCES})
target_include_directories(nvprores PUBLIC include PRIVATE src)
target_compile_options(nvprores PRIVATE ${NVPRORES_WARNINGS})
set_target_properties(nvprores PROPERTIES CXX_VISIBILITY_PRESET hidden VERSION ${PROJECT_VERSION} SOVERSION 0)
find_package(Threads REQUIRED)
target_link_libraries(nvprores PRIVATE Threads::Threads)

# ---- CUDA backend ----------------------------------------------------------
#
#   * nvcc through CMake's CUDA language (default)
#   * clang++ in CUDA mode (NVPRORES_CUDA_CLANG=ON), e.g. where nvcc cannot use
#     the system gcc, or with a toolkit that ships no nvcc
set(NVPRORES_CUDA_ARCH "75;86;89" CACHE STRING "CUDA architectures")
set(NVPRORES_CUDA_CLANG OFF CACHE BOOL "Compile .cu files with clang++ CUDA mode")
set(NVPRORES_CUDA_PATH "/usr/local/cuda" CACHE PATH "CUDA toolkit root for the clang path")

set(NVPRORES_CUDA_HOST_SOURCES src/cuda/pr_backend_cuda.cpp)
set(NVPRORES_CU_FILES src/cuda/pr_kernels.cu)
set(NVPRORES_CUDA_DEPS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/pr_core.h
  ${CMAKE_CURRENT_SOURCE_DIR}/src/pr_slice.h
  ${CMAKE_CURRENT_SOURCE_DIR}/src/pr_formats.h
  ${CMAKE_CURRENT_SOURCE_DIR}/src/pr_layout.h
  ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/pr_cuda.h)

set(NVPRORES_HAVE_CUDA OFF)
if(NVPRORES_WITH_CUDA AND NVPRORES_CUDA_CLANG)
  find_program(NVPRORES_CLANGXX NAMES clang++)
  if(NOT NVPRORES_CLANGXX)
    message(FATAL_ERROR "NVPRORES_CUDA_CLANG is ON but clang++ was not found")
  endif()
  set(NVPRORES_ARCH_FLAGS "")
  foreach(a ${NVPRORES_CUDA_ARCH})
    list(APPEND NVPRORES_ARCH_FLAGS --cuda-gpu-arch=sm_${a})
  endforeach()
  set(NVPRORES_CU_OBJS "")
  foreach(src ${NVPRORES_CU_FILES})
    get_filename_component(name ${src} NAME_WE)
    set(obj ${CMAKE_BINARY_DIR}/cuda/${name}.o)
    add_custom_command(
      OUTPUT ${obj}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/cuda
      COMMAND ${NVPRORES_CLANGXX} -x cuda --cuda-path=${NVPRORES_CUDA_PATH}
              ${NVPRORES_ARCH_FLAGS} -std=c++17 -O3 -fPIC -Wno-unknown-cuda-version
              -I${CMAKE_CURRENT_SOURCE_DIR}/include -I${CMAKE_CURRENT_SOURCE_DIR}/src
              -I${CMAKE_CURRENT_SOURCE_DIR}/src/cuda
              -c ${CMAKE_CURRENT_SOURCE_DIR}/${src} -o ${obj}
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${src} ${NVPRORES_CUDA_DEPS}
      COMMENT "CUDA (clang) ${name}.cu"
      VERBATIM)
    list(APPEND NVPRORES_CU_OBJS ${obj})
  endforeach()
  set_source_files_properties(${NVPRORES_CU_OBJS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
  target_sources(nvprores PRIVATE ${NVPRORES_CUDA_HOST_SOURCES} ${NVPRORES_CU_OBJS})
  target_include_directories(nvprores PRIVATE src/cuda ${NVPRORES_CUDA_PATH}/include)
  find_library(NVPRORES_CUDART NAMES cudart libcudart.so.12 libcudart.so.13
               PATHS ${NVPRORES_CUDA_PATH}/lib64 ${NVPRORES_CUDA_PATH}/lib NO_DEFAULT_PATH)
  if(NOT NVPRORES_CUDART)
    message(FATAL_ERROR "libcudart not found under ${NVPRORES_CUDA_PATH}")
  endif()
  target_link_libraries(nvprores PRIVATE ${NVPRORES_CUDART})
  set(NVPRORES_HAVE_CUDA ON)
  message(STATUS "nvprores: CUDA backend via clang (${NVPRORES_CUDA_ARCH}, ${NVPRORES_CUDA_PATH})")
elseif(NVPRORES_WITH_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    target_sources(nvprores PRIVATE ${NVPRORES_CUDA_HOST_SOURCES} ${NVPRORES_CU_FILES})
    target_include_directories(nvprores PRIVATE src/cuda)
    set_target_properties(nvprores PROPERTIES CUDA_ARCHITECTURES "${NVPRORES_CUDA_ARCH}")
    target_compile_options(nvprores PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    target_link_libraries(nvprores PRIVATE CUDA::cudart)
    set(NVPRORES_HAVE_CUDA ON)
    message(STATUS "nvprores: CUDA backend via nvcc (${NVPRORES_CUDA_ARCH})")
  endif()
endif()
if(NOT NVPRORES_HAVE_CUDA)
  target_sources(nvprores PRIVATE src/pr_cuda_stub.cpp)
  message(STATUS "nvprores: CPU backend only")
endif()

# ---- emulated CUDA build (tests) -------------------------------------------
# The CUDA backend and kernels compiled as plain C++ against a CPU emulation
# of the CUDA runtime (tests/cuda_emu). Every kernel runs, block by block,
# with real __syncthreads/warp semantics, so the GPU code paths are checked
# byte for byte against the CPU reference on machines without a GPU.
if(NVPRORES_WITH_TESTS AND NVPRORES_CUDA_EMULATION)
  add_library(nvprores_emu STATIC
    ${NVPRORES_SOURCES}
    src/cuda/pr_backend_cuda.cpp
    tests/cuda_emu/pr_kernels_emu.cpp
    tests/cuda_emu/cuda_emu.cpp)
  target_include_directories(nvprores_emu PUBLIC include
    PRIVATE src src/cuda tests/cuda_emu)
  target_compile_definitions(nvprores_emu PRIVATE NVPRORES_CUDA_EMU=1)
  target_compile_features(nvprores_emu PRIVATE cxx_std_20)
  target_compile_options(nvprores_emu PRIVATE ${NVPRORES_WARNINGS} -Wno-unused-function)
  target_link_libraries(nvprores_emu PUBLIC Threads::Threads)
endif()

# ---- tools and tests -------------------------------------------------------
if(NVPRORES_WITH_TESTS)
  add_executable(prorescli tools/prorescli.cpp)
  target_link_libraries(prorescli PRIVATE nvprores)

  enable_testing()
  add_executable(prores_tests tests/prores_tests.cpp)
  target_link_libraries(prores_tests PRIVATE nvprores)
  target_include_directories(prores_tests PRIVATE src)
  add_test(NAME prores_tests COMMAND prores_tests)

  # CPU versus CUDA verification and benchmark against the real device.
  add_executable(prores_gpu_tests tests/prores_gpu_tests.cpp)
  target_link_libraries(prores_gpu_tests PRIVATE nvprores)

  if(NVPRORES_CUDA_EMULATION)
    add_executable(prores_emu_tests tests/prores_gpu_tests.cpp)
    target_link_libraries(prores_emu_tests PRIVATE nvprores_emu)
    target_compile_definitions(prores_emu_tests PRIVATE NVPRORES_TEST_EMU=1)
    add_test(NAME prores_emu_tests COMMAND prores_emu_tests verify --quick)
    # the same without CUDA graphs, and with a tiny starting packet buffer so
    # every encoder takes the regrow-and-recode path on its first frame
    add_test(NAME prores_emu_tests_nographs COMMAND prores_emu_tests verify --quick)
    set_tests_properties(prores_emu_tests_nographs PROPERTIES ENVIRONMENT "NVPRORES_CUDA_GRAPHS=0")
    add_test(NAME prores_emu_tests_regrow COMMAND prores_emu_tests verify --quick)
    set_tests_properties(prores_emu_tests_regrow PROPERTIES ENVIRONMENT "NVPRORES_CUDA_PACKET_BYTES=4096")
    # the CLI on the emulated CUDA backend, for FFmpeg parity of the GPU path
    add_executable(prorescli_emu tools/prorescli.cpp)
    target_link_libraries(prorescli_emu PRIVATE nvprores_emu)
  endif()

  find_program(NVPRORES_FFMPEG ffmpeg)
  if(NVPRORES_FFMPEG)
    add_test(NAME ffmpeg_parity
             COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/ffmpeg_parity.sh $<TARGET_FILE:prorescli>)
    if(NVPRORES_CUDA_EMULATION)
      add_test(NAME ffmpeg_parity_cuda_emu
               COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/ffmpeg_parity.sh
                       $<TARGET_FILE:prorescli_emu> -backend cuda)
    endif()
  endif()
endif()

# ---- install ---------------------------------------------------------------
include(GNUInstallDirs)
install(TARGETS nvprores LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES include/nvprores.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
# nvprores.pc is written at install time so it follows `cmake --install --prefix`
install(CODE "
  set(CMAKE_INSTALL_LIBDIR \"${CMAKE_INSTALL_LIBDIR}\")
  set(CMAKE_INSTALL_INCLUDEDIR \"${CMAKE_INSTALL_INCLUDEDIR}\")
  set(PROJECT_VERSION \"${PROJECT_VERSION}\")
  configure_file(\"${CMAKE_CURRENT_SOURCE_DIR}/nvprores.pc.in\" \"${CMAKE_BINARY_DIR}/nvprores.pc\" @ONLY)
")
install(FILES ${CMAKE_BINARY_DIR}/nvprores.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
if(NVPRORES_WITH_TESTS)
  install(TARGETS prorescli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
