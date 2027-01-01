cmake_minimum_required(VERSION 3.14)

project(tmech_symdiff_tests)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# GoogleTest: prefer a system-installed copy (works offline); otherwise, or when
# TMECH_DOWNLOAD_GTEST is ON, fetch a pinned release via FetchContent.
set(TMECH_GTEST_MAIN "")
if(NOT TMECH_DOWNLOAD_GTEST)
    find_package(GTest QUIET)
    if(GTest_FOUND)
        set(TMECH_GTEST_MAIN GTest::gtest_main)
        message(STATUS "tmech tests: using system GoogleTest (${GTest_VERSION})")
    endif()
endif()

if(NOT TMECH_GTEST_MAIN)
    message(STATUS "tmech tests: fetching GoogleTest v1.15.2 via FetchContent")
    include(FetchContent)
    FetchContent_Declare(
      googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    # For Windows: Prevent overriding the parent project's compiler/linker settings
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
    set(TMECH_GTEST_MAIN gtest_main)
endif()

include(GoogleTest)
macro(add_tmech_test TARGET_NAME)
    add_executable(${TARGET_NAME} ${ARGN})
    target_link_libraries(${TARGET_NAME} tmech ${TMECH_GTEST_MAIN})
    add_test(NAME ${TARGET_NAME} COMMAND ${TARGET_NAME})
    #gtest_discover_tests(${TARGET_NAME})
endmacro()

add_tmech_test(tmech_test main.cpp)

# Make the library's randn() reproducible across runs so test failures can be
# reproduced from CI logs (does not affect the installed library).
target_compile_definitions(tmech_test PRIVATE TMECH_DETERMINISTIC_RANDN)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(tmech_test PRIVATE  -Wall -Wuninitialized -Werror=uninitialized -Wpedantic -Werror -Wextra -pedantic -Wconversion -Wno-error=comment)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    target_compile_options(tmech_test PRIVATE /WX /bigobj)
endif()

add_tmech_test(tmech_fast_math_test try_inv_fast_math.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(tmech_fast_math_test PRIVATE -ffast-math)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    target_compile_options(tmech_fast_math_test PRIVATE /fp:fast /bigobj)
endif()

# GCC 15 at -O3 with FMA (e.g. -march=x86-64-v3, the Ubuntu 26.04 default)
# miscompiles complex 2x2 loops in this TU under FP contraction plus SLP.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15)
    target_compile_options(tmech_test PRIVATE -ffp-contract=off)
endif()

add_tmech_test(tmech_spectral_numerical_test spectral_numerical.cpp)

add_tmech_test(tmech_eigen_no_nonfinite_check_test eigen_no_nonfinite_check.cpp)
target_compile_definitions(tmech_eigen_no_nonfinite_check_test PRIVATE TMECH_EIGEN_NO_NONFINITE_CHECK)

add_tmech_test(tmech_divided_difference_finite_test divided_difference_fast_math.cpp)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(tmech_divided_difference_finite_test PRIVATE -Wall -Wextra -Werror)
    add_tmech_test(tmech_eigen_fast_math_test eigen_fast_math.cpp)
    target_compile_options(tmech_eigen_fast_math_test PRIVATE -O3 -ffast-math)
    add_tmech_test(tmech_divided_difference_fast_math_test divided_difference_fast_math.cpp)
    target_compile_options(tmech_divided_difference_fast_math_test PRIVATE -O3 -ffast-math -Wall -Wextra -Werror)
endif()

add_tmech_test(tmech_tensor_raw_io_test tensor_raw_io.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(tmech_tensor_raw_io_test PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Werror)
endif()
