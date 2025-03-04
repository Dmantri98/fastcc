#include "contract.hpp"
#include "read.hpp"
#include <chrono>
#include <iostream>
#include <sys/resource.h>
#include <sys/wait.h>
#include <vector>
static float scaling_factor = 50.5;

void run_guanine_experiments() {
  int tile_size = scaling_factor;
  FastccTensor<double> teov = FastccTensor<double>("./caffeine/TEov.tns", true);
  teov._infer_dimensionality();
  teov._infer_shape();
  FastccTensor<double> teoo = FastccTensor<double>("./caffeine/TEoo.tns", true);
  teoo._infer_dimensionality();
  teoo._infer_shape();
  if (fork() == 0) {
    std::cout << "Time for TEov * TEov " << std::endl;
    std::chrono::high_resolution_clock::time_point t1 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> result = teov.fastcc_multiply<double>(
        teov, CoOrdinate({2}), CoOrdinate({2}), tile_size);
    std::chrono::high_resolution_clock::time_point t2 =
        std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1);
    std::cout << "Time for fastcc multiply: " << time_span.count() << std::endl;
    std::cout << "result has " << result.run_through_nnz() << " nnzs"
              << std::endl;
    t1 = std::chrono::high_resolution_clock::now();
    result = teov.multiply_3d_parallel<double>(
        teov, CoOrdinate({}), CoOrdinate({2}), CoOrdinate({0, 1}),
        CoOrdinate({}), CoOrdinate({2}), CoOrdinate({0, 1}));
    t2 = std::chrono::high_resolution_clock::now();
    time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1);
    std::cout << "Time for 3d multiply: " << time_span.count() << std::endl;
    std::cout << "result has " << result.run_through_nnz() << " nnzs"
              << std::endl;
    exit(0);
  } else {
    int stat;
    wait(&stat);
  }
  if (fork() == 0) {
    FastccTensor<double> tevv = FastccTensor<double>("./caffeine/TEvv.tns", true);
    tevv._infer_dimensionality();
    tevv._infer_shape();
    std::cout << "Time for TEvv * TEoo " << std::endl;
    std::chrono::high_resolution_clock::time_point t1 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> result = tevv.fastcc_multiply<double>(
        teoo, CoOrdinate({2}), CoOrdinate({2}), tile_size);
    std::chrono::high_resolution_clock::time_point t2 =
        std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1);
    std::cout << "Time for fastcc multiply: " << time_span.count() << std::endl;
    std::cout << "result has " << result.run_through_nnz() << " nnzs"
              << std::endl;
    t1 = std::chrono::high_resolution_clock::now();
    result = tevv.multiply_3d_parallel<double>(
        teoo, CoOrdinate({}), CoOrdinate({2}), CoOrdinate({0, 1}),
        CoOrdinate({}), CoOrdinate({2}), CoOrdinate({0, 1}));
    t2 = std::chrono::high_resolution_clock::now();
    time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1);
    std::cout << "Time for 3d multiply: " << time_span.count() << std::endl;
    std::cout << "result has " << result.run_through_nnz() << " nnzs"
              << std::endl;
    exit(0);
  } else {
    int stat;
    wait(&stat);
  }
  if (fork() == 0) {
    FastccTensor<double> tevv = FastccTensor<double>("./caffeine/TEvv.tns", true);
    tevv._infer_dimensionality();
    tevv._infer_shape();
    std::cout << "Time for TEvv * TEov " << std::endl;
    std::chrono::high_resolution_clock::time_point t1 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> result = tevv.fastcc_multiply<double>(
        teov, CoOrdinate({2}), CoOrdinate({2}), tile_size);
    std::chrono::high_resolution_clock::time_point t2 =
        std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1);
    std::cout << "Time for fastcc multiply: " << time_span.count() << std::endl;
    std::cout << "result has " << result.run_through_nnz() << " nnzs"
              << std::endl;
    t1 = std::chrono::high_resolution_clock::now();
    result = tevv.multiply_3d_parallel<double>(
        teov, CoOrdinate({}), CoOrdinate({2}), CoOrdinate({0, 1}),
        CoOrdinate({}), CoOrdinate({2}), CoOrdinate({0, 1}));
    t2 = std::chrono::high_resolution_clock::now();
    time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1);
    std::cout << "Time for 3d multiply: " << time_span.count() << std::endl;
    std::cout << "result has " << result.run_through_nnz() << " nnzs"
              << std::endl;
    exit(0);
  } else {
    int stat;
    wait(&stat);
  }
}

int main() {

  std::vector<float> tile_scaling_factors = {256};
  for (auto s : tile_scaling_factors) {
    scaling_factor = s;
    std::cout << "Scaling factor: " << scaling_factor << std::endl;
    run_guanine_experiments();
  }
}
