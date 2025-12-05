#include "contract.hpp"
#include "utils.hpp"
#include "ittnotify.h"
#include "read.hpp"
#include <filesystem>
#include <chrono>
#include <iostream>
static float scaling_factor = 50.5;

// Want to try out different kinds of einsums which reorganize the indices
// The goal is none of these expressions should require any re-indexing
// 0. No batch index
// R0(l1, r1, r2) = inp0(l1, c) * inp1(c, r1, r2)
// R1(l1, r1, l2) = R0(l1, r1, r2) * inp2(r2, l2)
// 1. subset of external becomes contraction
// R0(b, l1, l2, r) = inp0(b, l1, l2, c) * inp1(b, c, r)
// R1(b, l1, r) = R0(b, l1, l2, r) * inp2(b, l2)
// 2. Batch becomes contraction
// R0(b, l2, r) = inp0(b, l2, c) * inp1(b, c, r)
// R1(l2, r, l1) = R0(b, l2, r) * inp2(b, l1)

void case0(FastccTensor<double> &inp0, FastccTensor<double> &inp1,
                   FastccTensor<double> &inp2) {
    std::cout<<"Running case 0"<<std::endl;
// 0. No batch index
// R0(l1, r1, r2) = inp0(l1, c) * inp1(c, r1, r2)
// R1(l1, r1, l2) = R0(l1, r1, r2) * inp2(r2, l2)
  int tile_size = 512;
  TileIndexedTensor<double> tinp0 =
      TileIndexedTensor<double>(inp0, CoOrdinate({1}), tile_size);
  TileIndexedTensor<double> tinp1 =
      TileIndexedTensor<double>(inp1, CoOrdinate({0}), tile_size);
  TileIndexedTensor<double> tinp2 =
      TileIndexedTensor<double>(inp2, CoOrdinate({0}), tile_size);
  std::cout<<"Gonna run first contraction to form intermediate tensor"<<std::endl;
  TileIndexedTensor<double> tintermediate_r0;
  std::chrono::high_resolution_clock::time_point t0 =
      std::chrono::high_resolution_clock::now();
  tintermediate_r0.fastcc_mac(tinp0, tinp1, BoundedPosition({2}), tile_size);
  std::chrono::high_resolution_clock::time_point t_firstmul =
    std::chrono::high_resolution_clock::now();
  auto time_span_firstmul =
      std::chrono::duration_cast<std::chrono::duration<double>>(t_firstmul - t0);
  std::cout << "Time for first unfused multiply: " << time_span_firstmul.count() << std::endl;
  std::cout<<"Number of non-zeros in intermediate tensor: "<<tintermediate_r0.compute_nnz_count()<<std::endl;
  std::chrono::high_resolution_clock::time_point t1 =
      std::chrono::high_resolution_clock::now();
  ListTensor<double> final_result = tintermediate_r0.fastcc_multiply<double>(tinp2);
  std::chrono::high_resolution_clock::time_point t_secondmul =
    std::chrono::high_resolution_clock::now();
  auto time_span_secondmul =
      std::chrono::duration_cast<std::chrono::duration<double>>(t_secondmul - t1);
  std::cout << "Time for second unfused multiply: " << time_span_secondmul.count() << std::endl;
  std::cout<<"Number of non-zeros in final tensor: "<<final_result.compute_nnz_count()<<std::endl;
}

void case1(FastccTensor<double> &inp0, FastccTensor<double> &inp1,
                   FastccTensor<double> &inp2) {
    int tile_size = 512;
    std::cout<<"Running case 1"<<std::endl;
// 1. subset of external becomes contraction
// R0(b, l1, l2, r1) = inp0(b, l1, l2, c) * inp1(b, c, r1)
// R1(b, l1, r1) = R0(b, l1, l2, r1) * inp2(b, l2)
    TileIndexedTensor<double> tinp0 =
        TileIndexedTensor<double>(inp0, CoOrdinate({0, 2}), tile_size);
    TileIndexedTensor<double> tinp1 =
        TileIndexedTensor<double>(inp1, CoOrdinate({0, 1}), tile_size);
    TileIndexedTensor<double> tinp2 =
        TileIndexedTensor<double>(inp2, CoOrdinate({0}), tile_size);
    std::cout<<"Gonna run first contraction to form intermediate tensor"<<std::endl;
    TileIndexedTensor<double> tintermediate_r0;
    std::chrono::high_resolution_clock::time_point t0 =
        std::chrono::high_resolution_clock::now();
    tintermediate_r0.einsum_mac(tinp0, tinp1, BoundedPosition({0}), BoundedPosition({2}), BoundedPosition({0, 2}), tile_size);
    std::chrono::high_resolution_clock::time_point t_firstmul =
      std::chrono::high_resolution_clock::now();
    auto time_span_firstmul =
        std::chrono::duration_cast<std::chrono::duration<double>>(t_firstmul - t0);
    std::cout << "Time for first unfused multiply: " << time_span_firstmul.count() << std::endl;
    std::cout<<"Number of non-zeros in intermediate tensor: "<<tintermediate_r0.compute_nnz_count()<<std::endl;
    std::chrono::high_resolution_clock::time_point t1 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> final_result = tintermediate_r0.einsum_generic<double>(tinp2, BoundedPosition({0}), BoundedPosition({2}));
    std::chrono::high_resolution_clock::time_point t_secondmul =
      std::chrono::high_resolution_clock::now();
    auto time_span_secondmul =
        std::chrono::duration_cast<std::chrono::duration<double>>(t_secondmul - t1);
    std::cout << "Time for second unfused multiply: " << time_span_secondmul.count() << std::endl;
    std::cout<<"Number of non-zeros in final tensor: "<<final_result.compute_nnz_count()<<std::endl;
}

void case2(FastccTensor<double> &inp0, FastccTensor<double> &inp1,
                   FastccTensor<double> &inp2) {
    int tile_size = 512;
    std::cout<<"Running case 2"<<std::endl;
// 2. Batch becomes contraction
// R0(b, l2, r1) = inp0(b, l2, c) * inp1(b, c, r1)
// R1(l2, r1, l1) = R0(b, l2, r1) * inp2(b, l1)
    TileIndexedTensor<double> tinp0 =
        TileIndexedTensor<double>(inp0, CoOrdinate({0, 2}), tile_size);
    TileIndexedTensor<double> tinp1 =
        TileIndexedTensor<double>(inp1, CoOrdinate({0, 1}), tile_size);
    TileIndexedTensor<double> tinp2 =
        TileIndexedTensor<double>(inp2, CoOrdinate({0}), tile_size);
    std::cout<<"Gonna run first contraction to form intermediate tensor"<<std::endl;
    TileIndexedTensor<double> tintermediate_r0;
    std::chrono::high_resolution_clock::time_point t0 =
        std::chrono::high_resolution_clock::now();
    tintermediate_r0.einsum_mac(tinp0, tinp1, BoundedPosition({0}), BoundedPosition({2}), BoundedPosition({0}), tile_size);
    std::chrono::high_resolution_clock::time_point t_firstmul =
      std::chrono::high_resolution_clock::now();
    auto time_span_firstmul =
        std::chrono::duration_cast<std::chrono::duration<double>>(t_firstmul - t0);
    std::cout << "Time for first unfused multiply: " << time_span_firstmul.count() << std::endl;
    std::cout<<"Number of non-zeros in intermediate tensor: "<<tintermediate_r0.compute_nnz_count()<<std::endl;
    std::chrono::high_resolution_clock::time_point t1 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> final_result = tintermediate_r0.fastcc_multiply<double>(tinp2);
    std::chrono::high_resolution_clock::time_point t_secondmul =
      std::chrono::high_resolution_clock::now();
    auto time_span_secondmul =
        std::chrono::duration_cast<std::chrono::duration<double>>(t_secondmul - t1);
    std::cout << "Time for second unfused multiply: " << time_span_secondmul.count() << std::endl;
    std::cout<<"Number of non-zeros in final tensor: "<<final_result.compute_nnz_count()<<std::endl;
}



int main() {

  float sparsity = 0.09;
  int B = 100, l1 = 110, l2 = 120, r1 = 130, r2 = 140, c = 150;
  FastccTensor<double> case0_inp0 = create_tensor({l1, c}, sparsity);
  case0_inp0._infer_dimensionality();
  case0_inp0._infer_shape();
  FastccTensor<double> case0_inp1 = create_tensor({c, r1, r2}, sparsity);
  case0_inp1._infer_dimensionality();
  case0_inp1._infer_shape();
  FastccTensor<double> case0_inp2 = create_tensor({r2, l2}, sparsity);
  case0_inp2._infer_dimensionality();
  case0_inp2._infer_shape();
  case0(case0_inp0, case0_inp1, case0_inp2);

  FastccTensor<double> case1_inp0 = create_tensor({B, l1, l2, c}, sparsity);
  case1_inp0._infer_dimensionality();
  case1_inp0._infer_shape();
  FastccTensor<double> case1_inp1 = create_tensor({B, c, r1}, sparsity);
  case1_inp1._infer_dimensionality();
  case1_inp1._infer_shape();
  FastccTensor<double> case1_inp2 = create_tensor({B, l2}, sparsity);
  case1_inp2._infer_dimensionality();
  case1_inp2._infer_shape();
  case1(case1_inp0, case1_inp1, case1_inp2);

  FastccTensor<double> case2_inp0 = create_tensor({B, l2, c}, sparsity);
  case2_inp0._infer_dimensionality();
  case2_inp0._infer_shape();
  FastccTensor<double> case2_inp1 = create_tensor({B, c, r1}, sparsity);
  case2_inp1._infer_dimensionality();
  case2_inp1._infer_shape();
  FastccTensor<double> case2_inp2 = create_tensor({B, l1}, sparsity);
  case2_inp2._infer_dimensionality();
  case2_inp2._infer_shape();
  case2(case2_inp0, case2_inp1, case2_inp2);

}
