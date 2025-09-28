#include "contract.hpp"
#include "read.hpp"
#include <chrono>
#include <iostream>
#include <sys/resource.h>
#include <sys/wait.h>
#include <vector>
static float scaling_factor = 50.5;


void run_eq0(FastccTensor<double> &g0, FastccTensor<double> &g1, FastccTensor<double> &c) {
    // g0(u1, u2, k1) * c(i1, u1, a1) = I0(i1, u2, k1, a1)
    // I0(i1, u2, k1, a1) * c(i2, u2, a2) = I1(i1, i2, k1, a1, a2)
    // g1(i2, i1, k1) * I1(i1, i2, k1, a1, a2) = R(i2, i1, a1, a2)

    int tile_size = 256;
  g0._infer_dimensionality();
  g0._infer_shape();
  g1._infer_dimensionality();
  g1._infer_shape();
  c._infer_dimensionality();
  c._infer_shape();
  if (fork() == 0) {
      init_heaps(std::thread::hardware_concurrency());
      ListTensor<double> lg1 = g1.make_list_tensor();
      ListTensor<double> lg0 = g0.make_list_tensor();
      ListTensor<double> lc = c.make_list_tensor();
    std::chrono::high_resolution_clock::time_point t1 =
        std::chrono::high_resolution_clock::now();
    //ListTensor<double> i0 = lg0.multiply_3d<double>(
    //    lc, CoOrdinate({0}), CoOrdinate({1}), tile_size);
    //std::chrono::high_resolution_clock::time_point t2 =
    //    std::chrono::high_resolution_clock::now();
    //std::chrono::duration<double> time_span =
    //    std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1);
    //std::cout << "Time for fastcc multiply: " << time_span.count() << std::endl;
    //std::cout << "result has " << result.run_through_nnz() << " nnzs"
    //          << std::endl;
    //t1 = std::chrono::high_resolution_clock::now();
    //result = teov.multiply_3d_parallel<double>(
    //    teov, CoOrdinate({}), CoOrdinate({2}), CoOrdinate({0, 1}),
    //    CoOrdinate({}), CoOrdinate({2}), CoOrdinate({0, 1}));
    //t2 = std::chrono::high_resolution_clock::now();
    //time_span =
    //    std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1);
    //std::cout << "Time for 3d multiply: " << time_span.count() << std::endl;
    //std::cout << "result has " << result.run_through_nnz() << " nnzs"
    //          << std::endl;
    exit(0);
  } else {
    int stat;
    wait(&stat);
  }
}

int main() {

  FastccTensor<double> tevv = FastccTensor<double>("./TEvv.tns", true);
  tevv._infer_dimensionality();
  tevv._infer_shape();
  FastccTensor<double> t844 = FastccTensor<double>("./op_left2.tns", true);
  t844._infer_dimensionality();
  t844._infer_shape();
  run_eq0(tevv, tevv, t844);
}
