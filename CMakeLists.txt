# Set the minimum required version of CMake
cmake_minimum_required(VERSION 3.20)

# Set the project name
project(FastCCTests)

# Enable testing
enable_testing()
# Fetch GoogleTest using CMake's FetchContent module
include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG main  # You can adjust the version as needed
)

# Make sure GoogleTest is built before the tests
FetchContent_MakeAvailable(googletest)


set(TACO_INCLUDE_DIR "~/taco/include")
set(TACO_LIB_DIR "~/const/taco/build/lib")
message("Gtest include dirs: ${googletest_SOURCE_DIR}")
# Specify the C++ standard
set(CMAKE_CXX_STANDARD 20)
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O3 -mtune=native -march=native -fopenmp -DTACO")
#set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -L${TACO_LIB_DIR} -ltaco")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O3 -mtune=native -march=native -fopenmp")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -L${TACO_LIB_DIR}")
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O3 -mtune=native -march=native -fopenmp -fsanitize=address")
#set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS}")
set(ITTNOTIFY_INCLUDE_DIR "/opt/intel/oneapi/vtune/latest/include")
set(ITTNOTIFY_LIB_DIR "/opt/intel/oneapi/vtune/latest/lib64")

add_subdirectory(${CMAKE_SOURCE_DIR}/unordered_dense)
# Include GoogleTest directories
#include_directories(${googletest_SOURCE_DIR} ${PWD} ${CMAKE_SOURCE_DIR}/taskflow/taskflow ${ITTNOTIFY_INCLUDE_DIR} ${TACO_INCLUDE_DIR})
include_directories(${googletest_SOURCE_DIR} ${PWD} ${CMAKE_SOURCE_DIR}/taskflow/taskflow)

# Add the source files for your main application and tests
add_executable(tests
    tests.cc
)
add_executable(benchmark
    benchmark.cc
)
add_executable(benchmark_ed
    benchmark_ed.cc
)
add_executable(random_sparse_contractions
    random_sparse_contractions.cc
)

# Link GoogleTest libraries to the test executable
target_link_libraries(tests
    gtest
    gtest_main
    pthread unordered_dense::unordered_dense)

target_link_libraries(benchmark
    pthread unordered_dense::unordered_dense)
target_link_libraries(random_sparse_contractions
    pthread unordered_dense::unordered_dense)
#target_link_libraries(benchmark_ed
#    pthread unordered_dense::unordered_dense ${ITTNOTIFY_LIB_DIR}/libittnotify.a taco)
target_link_libraries(benchmark_ed
    pthread unordered_dense::unordered_dense)

# Add a test for CTest (to run with `ctest` or `make test`)
add_test(NAME TensorContractionTests COMMAND tests)


