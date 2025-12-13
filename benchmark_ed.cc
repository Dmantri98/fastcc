#include "contract.hpp"
#include "sparse_iterations.hpp"
#include "taco.h"
#include "ittnotify.h"
#include "read.hpp"
#include <chrono>
#include <iostream>
#include <sys/resource.h>
#include <sys/wait.h>
#include <vector>
static float scaling_factor = 50.5;


void try_fused(){
    SparseSymbol u1, u2, k1, a1, a2, i1, i2;
    TensorRef g0({u1, u2, k1}), g1({i2, i1, k1}), c({i1, u1, a1});
    TensorRef res({i2, i1, a1, a2});
    TensorRef int0({i1, u2, k1, a1});
    int0({i1, u2, k1, a1}) = g0({u1, u2, k1}) * c({i1, u1, a1});
}

void run_eq0_fused(FastccTensor<double> &g0, FastccTensor<double> &g1, FastccTensor<double> &c) {
    // g0(u1, u2, k1) * c(i1, u1, a1) = I0(u2, k1, i1, a1)
    // I0(u2, k1, i1, a1) * c(i2, u2, a2) = I1(k1, i1, a1, i2, a2)
    // g1(i2, i1, k1) * I1(k1, i1, a1, i2, a2) = R(i2, i1, a1, a2)
    //
    // or
    // g0(u1, u2, k1) * c(i1, u1, a1) = I0(u2, k1, i1, a1)
    // for i1 in i0-2
    //    for i2 in c0 and g1-0
    //        I0[i1](u2, k1, a1) * c[i2](u2, a2) = I1(k1, a1, a2) // Indexing cost increases because of i2 for tensor I0
    //        g1[i2][i1](k1) * I1(k1, a1, a2) = R[i1,i2](a1, a2)
    //
    //// g0(u1, u2, k1) * c(i1, u1, a1) = I0(u2, k1, i1, a1)
    // for i1 in i0-2
    //    for a2 in c
    //        I0[i1](u2, k1, a1) * c[a2](i2, u2) = I1(k1, a1) // Indexing cost increases because of i2 for tensor I0
    //        g1[i1](i2, k1) * I1(k1, a1) = R[i1,a2](a1, i2)

    if (fork() == 0) {
      std::cout << "***** Running fused eq0 *****" << std::endl;
      //try_fused();

      int tile_size = 512;
      int mo = c.get_shape()[0];
      int mu = g0.get_shape()[0];
      int df = g0.get_shape()[2];
      int pno = c.get_shape()[2];
      GroupedTensor<GroupedTensor<TileIndexedTensor<double>>> gg1 =
          GroupedTensor<GroupedTensor<TileIndexedTensor<double>>>(g1, BoundedPosition({1}), BoundedPosition({0}), BoundedPosition({0}));
      GroupedTensor<TileIndexedTensor<double>> gc0 = GroupedTensor<TileIndexedTensor<double>>(c, BoundedPosition({0}), BoundedPosition({0}));
      std::cout << "formed gc0 with " << gc0.compute_nnz_count() << " nnzs" << std::endl;
      TileIndexedTensor<double> tg0 = TileIndexedTensor<double>(g0, CoOrdinate({0}), tile_size);
      TileIndexedTensor<double> tc0 = TileIndexedTensor<double>(c, CoOrdinate({1}), tile_size);
      std::vector<int> i1_shape = {df, pno, pno}, mo_shape = {mo}, outer_shape = {mo, mo};
      int num_workers = std::thread::hardware_concurrency() / 2;
      std::vector<ListTensor<ListTensor<double>>> thread_results(num_workers);
      tf::Taskflow taskflow;
      tf::Executor executor(num_workers);
      std::chrono::high_resolution_clock::time_point t0 = std::chrono::high_resolution_clock::now();
      GroupedTensor<TileIndexedTensor<double>> gi0_inplace(4, BoundedPosition({2}));
      std::vector<int> gi0_shape = {mo, mu, df, pno};
      gi0_inplace.set_shape(gi0_shape);
      std::cout << "Gonna run first contraction to form intermediate tensor" << std::endl;
      gi0_inplace.fastcc_mac_parallel(tg0, tc0, tile_size, BoundedPosition({2}), BoundedPosition({0}));
      std::chrono::high_resolution_clock::time_point t_firstmul = std::chrono::high_resolution_clock::now();
      auto time_span_firstmul = std::chrono::duration_cast<std::chrono::duration<double>>(t_firstmul - t0);
      std::cout << "Time for first unfused multiply: " << time_span_firstmul.count() << std::endl;
      std::cout << "Number of non-zeros in intermediate tensor: " << gi0_inplace.compute_nnz_count() << std::endl;

      uint64_t i1_size = 0;
      SparseCoIterator ispace(gi0_inplace, gg1);
      for (int i : ispace) {
        SparseCoIterator jspace(gg1[i], gc0);
        for (int j : jspace) {
          taskflow.emplace([&, i, j]() {
            int my_id = executor.this_worker_id();
            TileIndexedTensor<double> i1;
            i1.fastcc_mac(gi0_inplace[i], gc0[j], BoundedPosition({0}), 1024);
            i1_size += i1.compute_nnz_count();

            ListTensor<double> r_ij = gg1[i][j].fastcc_multiply<double>(i1);
            i1.destroy();
            thread_results[my_id].push_nnz(r_ij, i, mo_shape, j, mo_shape);
          });
        }
      }
      executor.run(taskflow).wait();
      for (int i = 1; i < num_workers; i++) {
        thread_results[0].concatenate(thread_results[i]);
      }
      thread_results[0].set_shape(outer_shape.data());
      std::chrono::high_resolution_clock::time_point t1 = std::chrono::high_resolution_clock::now();
      auto time_span = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0);
      std::cout << "Time for fused multiply: " << time_span.count() << std::endl;
      std::cout<<" Intermediate i1 total nnzs: "<<i1_size<<std::endl;
      ListTensor<double> final_result = thread_results[0].template flatten<double>();
      std::cout << "Got final result with " << final_result.run_through_nnz() << " nnzs" << std::endl;
      std::cout << "***** Finished fused eq0 *****" << std::endl;
    } else {
      int stat;
      wait(&stat);
    }
    // std::ofstream outfile("result_eq0_fused.tns");
    // outfile << final_result.to_string();
}

void run_eq1_fused(FastccTensor<double> &g0, FastccTensor<double> &g1, FastccTensor<double> &c) {
    // R(i1, i3, i2, a2, a3) = (((g0(u1, u2, k1) * c(i2, i1, u1, a2)) * c(i1, i3, u2, a3))) * g1(i2, i3, k1)
    // I0(u2, k1, i2, i1, a2) = g0(u1, u2, k1) * c(i2, i1, u1, a2)
    // for a3 in c
    //    for i2 in I0 and g1
    //        I1(i1, k1, a2, i3) = I0[i2](u2, k1, i1, a2) * c[a3](i1, i3, u2)
    //        R[a3][i2](i3, i1, a2) = I1(i1, k1, a2, i3) * g1[i2](i3, k1)
    //
    if (fork() == 0) {
      std::cout << "***** Running fused eq1 *****" << std::endl;
      int tile_size = 256;
      GroupedTensor<TileIndexedTensor<double>> gg1 = GroupedTensor<TileIndexedTensor<double>>(g1, BoundedPosition({0}), BoundedPosition({0, 1}));
      GroupedTensor<TileIndexedTensor<double>> gc0 = GroupedTensor<TileIndexedTensor<double>>(c, BoundedPosition({3}), BoundedPosition({0, 2}));
      std::cout<<"Made grouped tensors gg1 and gc0"<<std::endl;
      TileIndexedTensor<double> tg0 = TileIndexedTensor<double>(g0, CoOrdinate({0}), tile_size);
      std::cout<<"Made tile indexed tensor tg0"<<std::endl;
      TileIndexedTensor<double> tc0 = TileIndexedTensor<double>(c, CoOrdinate({2}), tile_size);
      std::cout<<"Made tile indexed tensor tc0"<<std::endl;
      //g0.destroy();
      //g1.destroy();
      //c.destroy();
      int a = c.get_shape()[3];
      int i = g1.get_shape()[0];
      int k = g0.get_shape()[2];
      int u = g0.get_shape()[0];
      std::cout<<"in equation, shapes are a: "<<a<<" i: "<<i<<" k: "<<k<<" u: "<<u<<std::endl;
      std::vector<int> outer_shape = {a, i, i, i, a};
      GroupedTensor<TileIndexedTensor<double>> gi0_inplace(5, BoundedPosition({2}), BoundedPosition({2, 0}));
      std::vector<int> gi0_shape = {u, k, i, i, a};
      std::vector<int> slice_shape = {u, k, i, a};
      gi0_inplace.set_shape(gi0_shape);
      std::cout << "Gonna run first contraction to form intermediate tensor" << std::endl;
      auto t0 = std::chrono::high_resolution_clock::now();
      gi0_inplace.fastcc_mac_parallel(tg0, tc0, tile_size, BoundedPosition({2}), BoundedPosition({2, 0}));
      auto t_firstmul = std::chrono::high_resolution_clock::now();
      auto time_span_firstmul = std::chrono::duration_cast<std::chrono::duration<double>>(t_firstmul - t0);
      tg0.destroy();
      tc0.destroy();
      std::cout << "Time for first unfused multiply: " << time_span_firstmul.count() << std::endl;
      std::cout << "Number of non-zeros in intermediate tensor: " << gi0_inplace.compute_nnz_count() << std::endl;
      SparseCoIterator a3_space(gc0);
      SparseCoIterator i2_space(gi0_inplace, gg1);
      int num_workers = std::thread::hardware_concurrency() / 2;
      //int num_workers = 1;
      tf::Taskflow taskflow;
      tf::Executor executor(num_workers);
      auto t1 = std::chrono::high_resolution_clock::now();
      std::vector<ListTensor<ListTensor<double>>> thread_result_tensors(num_workers);
      //ListTensor<ListTensor<double>> result;
      for (auto a3 : a3_space) {
        for (auto i2 : i2_space) {
          // TileIndexedTensor<double> & gi0_temp = gi0_inplace[i2];
          // gi0_temp.sort_keys();
          gi0_inplace[i2].sort_keys();
          taskflow.emplace([&, a3, i2]() {
            TileIndexedTensor<double> i1;
            TileIndexedTensor<double> &gi0_slice = gi0_inplace[i2];
            TileIndexedTensor<double> &gc0_slice = gc0[a3];
            TileIndexedTensor<double> &gg1_slice = gg1[i2];
            i1.einsum_mac(gi0_slice, gc0_slice, BoundedPosition({2}), BoundedPosition({0}), BoundedPosition({3, 1}), tile_size);
            if(i1.compute_nnz_count() == 0){
                //std::cout<<"Warning: intermediate tensor has zero nnzs for a3: "<<a3<<" i2: "<<i2<<std::endl;
                return;
            }
            i1.sort_keys();
            ListTensor<double> a3_i2_result = i1.einsum_generic<double>(gg1_slice, BoundedPosition({3}), BoundedPosition({1}));
            // result.push_nnz(a3_i2_result, a3, std::vector<int>({a}), i2, std::vector<int>({i}));
            thread_result_tensors[executor.this_worker_id()].push_nnz(a3_i2_result, a3, std::vector<int>({a}), i2, std::vector<int>({i}));
            i1.destroy();
            // std::cout<<"Done a3: "<<a3<<" i2: "<<i2<<std::endl;
          });
        }
      }
      executor.run(taskflow).wait();
      for (int i = 1; i < num_workers; i++) {
        thread_result_tensors[0].concatenate(thread_result_tensors[i]);
      }
      auto t_fused = std::chrono::high_resolution_clock::now();
      auto time_span_fused = std::chrono::duration_cast<std::chrono::duration<double>>(t_fused - t1);
      thread_result_tensors[0].set_shape(outer_shape.data());
      //result.set_shape(outer_shape.data());
      std::cout << "Time for fused multiply: " << time_span_fused.count() << std::endl;
      std::cout<<"Total time for fused eq1: "<<std::chrono::duration_cast<std::chrono::duration<double>>(t_fused - t0).count()<<std::endl;
      //ListTensor<double> final_result = result.template flatten<double>();
      ListTensor<double> final_result = thread_result_tensors[0].template flatten<double>();
      std::cout << "Got final result with " << final_result.run_through_nnz() << " nnzs" << std::endl;
      std::cout << "***** Finished fused eq1 *****" << std::endl;
    } else {

      int stat;
      wait(&stat);
    }
}

void run_eq0_1dfused(FastccTensor<double> &g0, FastccTensor<double> &g1, FastccTensor<double> &c) {
    // I0(u2, k1, i1, a1) = g0(u1, u2, k1) * c(i1, u1, a1)        --> batch , contr u1
    // for a1 in I0
    //    I0[a1](u2, k1, i1) * c(i2, u2, a2) = I1(k1, i1, i2, a2)     --> batch , contr u2
    //    g1(i2, i1, k1) * I1(k1, i1, i2, a2) = R[a1](i1, i2, a2)  --> batch i1, i2, contr k1
    

    if (fork() == 0) {
      std::cout << "***** Running 1D fused eq0 *****" << std::endl;

      int tile_size = 512;
      int mo = c.get_shape()[0];
      int mu = g0.get_shape()[0];
      int df = g0.get_shape()[2];
      int pno = c.get_shape()[2];
      TileIndexedTensor<double> tg1 = TileIndexedTensor<double>(g1, CoOrdinate({1, 0, 2}), tile_size);
      tg1.sort_keys();
      TileIndexedTensor<double> tc0 = TileIndexedTensor<double>(c, CoOrdinate({1}), tile_size);
      TileIndexedTensor<double> tg0 = TileIndexedTensor<double>(g0, CoOrdinate({0}), tile_size);
      std::vector<int> i1_shape = {df, pno, pno}, pno_shape = {pno}, outer_shape = {pno};
      int num_workers = std::thread::hardware_concurrency() / 2;
      std::vector<ListTensor<ListTensor<double>>> thread_results(num_workers);
      tf::Taskflow taskflow;
      tf::Executor executor(num_workers);
      std::chrono::high_resolution_clock::time_point t0 = std::chrono::high_resolution_clock::now();
      GroupedTensor<TileIndexedTensor<double>> gi0_inplace(4, BoundedPosition({3}), BoundedPosition({0}));
      std::vector<int> gi0_shape = {mu, df, mo, pno};
      gi0_inplace.set_shape(gi0_shape);
      std::cout << "Gonna run first contraction to form intermediate tensor" << std::endl;
      gi0_inplace.fastcc_mac_parallel(tg0, tc0, tile_size, BoundedPosition({3}), BoundedPosition({0}));
      std::chrono::high_resolution_clock::time_point t_firstmul = std::chrono::high_resolution_clock::now();
      auto time_span_firstmul = std::chrono::duration_cast<std::chrono::duration<double>>(t_firstmul - t0);
      std::cout << "Time for first unfused multiply: " << time_span_firstmul.count() << std::endl;
      std::cout << "Number of non-zeros in intermediate tensor: " << gi0_inplace.compute_nnz_count() << std::endl;

      uint64_t i1_size = 0;
      SparseCoIterator a_space(gi0_inplace);
      for (int a : a_space) {
        taskflow.emplace([&, a]() {
          int my_id = executor.this_worker_id();
          TileIndexedTensor<double> i1;
          i1.fastcc_mac(gi0_inplace[a], tc0, BoundedPosition({1, 2, 0}), tile_size);
          i1_size += i1.compute_nnz_count();
          ListTensor<double> r_ij = tg1.einsum_generic<double>(i1, BoundedPosition({1, 0}), BoundedPosition({2}));
          i1.destroy();
          thread_results[my_id].push_nnz(r_ij, a, pno_shape);
        });
      }
      executor.run(taskflow).wait();
      for (int i = 1; i < num_workers; i++) {
        thread_results[0].concatenate(thread_results[i]);
      }
      thread_results[0].set_shape(outer_shape.data());
      std::chrono::high_resolution_clock::time_point t1 = std::chrono::high_resolution_clock::now();
      auto time_span = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0);
      std::cout << "Time for fused multiply: " << time_span.count() << std::endl;
      std::cout<<" Intermediate i1 total nnzs: "<<i1_size<<std::endl;
      ListTensor<double> final_result = thread_results[0].template flatten<double>();
      std::cout << "Got final result with " << final_result.run_through_nnz() << " nnzs" << std::endl;
      std::cout << "***** Finished fused eq0 *****" << std::endl;
    } else {
      int stat;
      wait(&stat);
    }
    // std::ofstream outfile("result_eq0_fused.tns");
    // outfile << final_result.to_string();
}

void run_eq1_1dfused(FastccTensor<double> &g0, FastccTensor<double> &g1, FastccTensor<double> &c) {
    // R(i1, i3, i2, a2, a3) = (((g0(u1, u2, k1) * c(i2, i1, u1, a2)) * c(i1, i3, u2, a3))) * g1(i2, i3, k1)
    // for a2 in C
    //    I0(u2, k1, i2, i1) = g0(u1, u2, k1) * c[a2](i2, i1, u1)              --> batch , contr u1
    //    I1(i1, k1, i3, a3) = I0(u2, k1, i2, i1) * c(i1, i3, u2, a3)           --> batch i1, contr u2
    //    R[a2](i3, i1, i2, a3) = I1(i1, k1, i3, a3) * g1(i2, i3, k1)               --> batch i3, contr k1
    //
    if (fork() == 0) {
      std::cout << "***** Running fused eq1 *****" << std::endl;
      int tile_size = 1024;
      TileIndexedTensor<double> tg0 = TileIndexedTensor<double>(g0, CoOrdinate({0}), tile_size);
      GroupedTensor<TileIndexedTensor<double>> gc0 = GroupedTensor<TileIndexedTensor<double>>(c, BoundedPosition({3}), BoundedPosition({2}));
      TileIndexedTensor<double> tg1 = TileIndexedTensor<double>(g1, CoOrdinate({1, 2}), tile_size);
      TileIndexedTensor<double> tc1 = TileIndexedTensor<double>(c, CoOrdinate({0, 2}), tile_size);
      g0.destroy();
      g1.destroy();
      c.destroy();
      int a = c.get_shape()[3];
      int i = g1.get_shape()[0];
      int k = g0.get_shape()[2];
      int u = g0.get_shape()[0];
      std::cout<<"in equation, shapes are a: "<<a<<" i: "<<i<<" k: "<<k<<" u: "<<u<<std::endl;
      std::vector<int> outer_shape = {a, i, i, i, a};
      auto t0 = std::chrono::high_resolution_clock::now();
      int num_workers = std::thread::hardware_concurrency() / 2;
      tf::Taskflow taskflow;
      tf::Executor executor(num_workers);
      auto t1 = std::chrono::high_resolution_clock::now();
      std::vector<ListTensor<ListTensor<double>>> thread_result_tensors(num_workers);
      SparseCoIterator a2_space(gc0);
      for (auto a2 : a2_space) {
        taskflow.emplace([&, a2]() {
          TileIndexedTensor<double> i0;
          i0.fastcc_mac(tg0, gc0[a2], BoundedPosition({3, 0}), tile_size);
          if(i0.compute_nnz_count() == 0){
              return;
          }
          i0.sort_keys();
          TileIndexedTensor<double> i1;
          i1.einsum_mac(i0, tc1, BoundedPosition({3}), BoundedPosition({0}), BoundedPosition({2, 1}), tile_size);
          if (i1.compute_nnz_count() == 0) {
            return;
          }
          i1.sort_keys();
          ListTensor<double> a3_i2_result = i1.einsum_generic<double>(tg1, BoundedPosition({2}), BoundedPosition({1}));
          thread_result_tensors[executor.this_worker_id()].push_nnz(a3_i2_result, a2, std::vector<int>({a}));
          i1.destroy();
        });
      }
      executor.run(taskflow).wait();
      for (int i = 1; i < num_workers; i++) {
        thread_result_tensors[0].concatenate(thread_result_tensors[i]);
      }
      auto t_fused = std::chrono::high_resolution_clock::now();
      auto time_span_fused = std::chrono::duration_cast<std::chrono::duration<double>>(t_fused - t0);
      thread_result_tensors[0].set_shape(outer_shape.data());
      std::cout << "Time for fused multiply: " << time_span_fused.count() << std::endl;
      std::cout<<"Total time for fused eq1: "<<std::chrono::duration_cast<std::chrono::duration<double>>(t_fused - t0).count()<<std::endl;
      ListTensor<double> final_result = thread_result_tensors[0].template flatten<double>();
      std::cout << "Got final result with " << final_result.run_through_nnz() << " nnzs" << std::endl;
      std::cout << "***** Finished fused eq1 *****" << std::endl;
    } else {

      int stat;
      wait(&stat);
    }
}

void run_eq1_unfused(FastccTensor<double> &g0, FastccTensor<double>& g1, FastccTensor<double> &c) {

    // R(i1, i3, i2, a2, a3) = (((g0(u1, u2, k1) * c(i2, i1, u1, a2)) * c(i1, i3, u2, a3))) * g1(i2, i3, k1)
    //
    // I0(u2, k1, i2, i1, a2) = g0(u1, u2, k1) * c(i2, i1, u1, a2)
    // I1(i1, k1, i2, a2, i3, a3) = I0(u2, k1, i2, i1, a2) * c(i1, i3, u2, a3)
    // R(i2, i3, i1, a2, a3) = I1(i1, k1, i2, a2, i3, a3) * g1(i2, i3, k1)
  if (fork() == 0) {
      int tile_size = 1024;
      std::cout<<"***** Running unfused eq1 *****"<<std::endl;
    ListTensor<double> lg0 = ListTensor<double>(g0);
    ListTensor<double> lg1 = ListTensor<double>(g1);
    ListTensor<double> lc = ListTensor<double>(c);
    g0.destroy();
    g1.destroy();
    c.destroy();
    std::cout << "Made list tensors" << std::endl;
    std::chrono::high_resolution_clock::time_point t0 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> int0 = lg0.fastcc_multiply<double>(lc, BoundedPosition({0}), BoundedPosition({2}), tile_size);
    std::chrono::high_resolution_clock::time_point t1 =
        std::chrono::high_resolution_clock::now();
    std::cout<<"Made first intermediate tensor with "
             << int0.run_through_nnz() << " nnzs" << std::endl;
    std::cout<<"Shape of first intermediate tensor: ";
    for(int i = 0; i<int0.get_dimensionality(); i++){
        std::cout<<int0.get_shape()[i]<<" ";
    }
    auto time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0);
    std::cout << "Time for first multiply: " << time_span.count() << std::endl;
    std::chrono::high_resolution_clock::time_point t2 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> int1 =
        int0.multiply_3d_tiled<double>(lc, BoundedPosition({3}), BoundedPosition({0}), BoundedPosition({1, 2, 4}),
                                       BoundedPosition({0}), BoundedPosition({2}), BoundedPosition({1, 3}), tile_size);
    std::chrono::high_resolution_clock::time_point t3 =
        std::chrono::high_resolution_clock::now();
    time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t3 - t2);
    std::cout<<"Made second intermediate tensor with "
             << int1.run_through_nnz() << " nnzs" << std::endl;
    std::cout << "Time for second multiply: " << time_span.count() << std::endl;
    std::cout<<"Shape of second intermediate tensor: ";
    for(int i = 0; i<int1.get_dimensionality(); i++){
        std::cout<<int1.get_shape()[i]<<" ";
    }
    std::chrono::high_resolution_clock::time_point t4 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> result =
        int1.multiply_3d_tiled<double>(lg1, BoundedPosition({2, 4}), BoundedPosition({1}), BoundedPosition({0, 3, 5}),
                                       BoundedPosition({0, 1}), BoundedPosition({2}), BoundedPosition({}), tile_size);
    std::chrono::high_resolution_clock::time_point t5 =
        std::chrono::high_resolution_clock::now();
    time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t5 - t4);
    std::cout << "Time for third multiply: " << time_span.count() << std::endl;
    std::cout << "result has " << result.run_through_nnz() << " nnzs"
              << std::endl;
    std::cout<<"Shape of final result tensor: ";
    for(int i = 0; i<result.get_dimensionality(); i++){
        std::cout<<result.get_shape()[i]<<" ";
    }
    std::cout<<std::endl;
    std::cout<<"***** Finished unfused eq1 *****"<<std::endl;

    exit(0);
  } else {
    int stat;
    wait(&stat);
  }
}

void run_eq0_unfused(FastccTensor<double> &g0, FastccTensor<double> &g1,
                     FastccTensor<double> &c) {

  if (fork() == 0) {
      std::cout<<"***** Running unfused eq0 *****"<<std::endl;
    ListTensor<double> lg1 = ListTensor<double>(g1);
    ListTensor<double> lg0 = ListTensor<double>(g0);
    ListTensor<double> lc = ListTensor<double>(c);
    g0.destroy();
    g1.destroy();
    c.destroy();
    std::cout << "Made list tensors" << std::endl;
  __itt_resume();
    std::chrono::high_resolution_clock::time_point t0 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> int0 =
        lg0.fastcc_multiply<double>(lc, BoundedPosition({0}), BoundedPosition({1}), 1024);
    std::chrono::high_resolution_clock::time_point t1 =
        std::chrono::high_resolution_clock::now();
    std::cout<<"Made first intermediate tensor with "
             << int0.run_through_nnz() << " nnzs" << std::endl;
    auto time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0);
    std::cout << "Time for first multiply: " << time_span.count() << std::endl;
    std::chrono::high_resolution_clock::time_point t2 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> int1 =
        int0.fastcc_multiply<double>(lc, {0}, {1}, 2048);
    std::chrono::high_resolution_clock::time_point t3 =
        std::chrono::high_resolution_clock::now();
    time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t3 - t2);
    std::cout << "Time for second multiply: " << time_span.count() << std::endl;
    std::chrono::high_resolution_clock::time_point t4 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> result =
        lg1.multiply_3d<double>(int1, {0, 1}, {2}, {}, {3, 1}, {0}, {2, 4});
    std::chrono::high_resolution_clock::time_point t5 =
        std::chrono::high_resolution_clock::now();
    time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t5 - t4);
    std::cout << "Time for third multiply: " << time_span.count() << std::endl;
  __itt_pause();
    std::cout << "result has " << result.run_through_nnz() << " nnzs"
              << std::endl;
    std::cout<<"***** Finished unfused eq0 *****"<<std::endl;

    exit(0);
  } else {
    int stat;
    wait(&stat);
  }
}

void eq0_nnzk(FastccTensor<double> &g0, FastccTensor<double> &g1,
                     FastccTensor<double> &c) {
    // I0(u2, k1, i1, a1) =  g0(u1, u2, k1) * c(i1, u1, a1)
    // I1(k1, i1, a1, i2, a2) = I0(u2, k1, i1, a1) * c(i2, u2, a2) 
    // R(i2, i1, a1, a2) = g1(i2, i1, k1) * I1(k1, i1, a1, i2, a2) 

  if (fork() == 0) {
      std::cout<<"***** Running unfused eq0 *****"<<std::endl;
    ListTensor<double> lg1 = ListTensor<double>(g1);
    ListTensor<double> lg0 = ListTensor<double>(g0);
    ListTensor<double> lc = ListTensor<double>(c);
    g0.destroy();
    g1.destroy();
    c.destroy();
    std::cout << "Made list tensors" << std::endl;
    std::chrono::high_resolution_clock::time_point t0 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> int0 =
        lg0.fastcc_multiply<double>(lc, BoundedPosition({0}), BoundedPosition({1}), 1024);
    std::chrono::high_resolution_clock::time_point t1 =
        std::chrono::high_resolution_clock::now();
    std::cout<<"Made first intermediate tensor with "
             << int0.run_through_nnz() << " nnzs" << std::endl;
    std::vector<uint64_t> max_fibre_lengths_int0(int0.get_dimensionality(), 0);
    std::cout<<"int0 tensor fibre lengths: "<<std::endl;
    for(int i = 0; i < int0.get_dimensionality(); i++){
        max_fibre_lengths_int0[i] = int0.get_max_fibre_size(i);
        std::cout<<"Max fibre length for dim "<<i<<" is "<<max_fibre_lengths_int0[i]<<std::endl;
    }
    auto time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0);
    std::cout << "Time for first multiply: " << time_span.count() << std::endl;
    std::chrono::high_resolution_clock::time_point t2 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> int1 =
        int0.fastcc_multiply<double>(lc, {0}, {1}, 2048);
    std::chrono::high_resolution_clock::time_point t3 =
        std::chrono::high_resolution_clock::now();
    time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t3 - t2);
    std::cout<<"Made second intermediate tensor with "
             << int1.run_through_nnz() << " nnzs" << std::endl;
    std::vector<uint64_t> max_fibre_lengths_int1(int1.get_dimensionality(), 0);
    std::cout<<"int1 intermediate fibre lengths: "<<std::endl;
    for(int i = 0; i < int1.get_dimensionality(); i++){
        max_fibre_lengths_int1[i] = int1.get_max_fibre_size(i);
        std::cout<<"Max fibre length for dim "<<i<<" is "<<max_fibre_lengths_int1[i]<<std::endl;
    }
    std::cout << "Time for second multiply: " << time_span.count() << std::endl;
    std::chrono::high_resolution_clock::time_point t4 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> result =
        lg1.multiply_3d<double>(int1, {0, 1}, {2}, {}, {3, 1}, {0}, {2, 4});
    std::vector<uint64_t> max_fibre_lengths_result(result.get_dimensionality(), 0);
    std::cout<<"Result fibre lengths: "<<std::endl;
    for(int i = 0; i < result.get_dimensionality(); i++){
        max_fibre_lengths_result[i] = result.get_max_fibre_size(i);
        std::cout<<"Max fibre length for dim "<<i<<" is "<<max_fibre_lengths_result[i]<<std::endl;
    }
    std::chrono::high_resolution_clock::time_point t5 =
        std::chrono::high_resolution_clock::now();
    time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t5 - t4);
    std::cout << "Time for third multiply: " << time_span.count() << std::endl;
    std::cout << "result has " << result.run_through_nnz() << " nnzs"
              << std::endl;
    std::cout<<"***** Finished unfused eq0 *****"<<std::endl;

    exit(0);
  } else {
    int stat;
    wait(&stat);
  }
}

void eq1_nnzk(FastccTensor<double> &g0, FastccTensor<double> &g1,
                     FastccTensor<double> &c) {
    // I0(u2, k1, i2, i1, a2) = g0(u1, u2, k1) * c(i2, i1, u1, a2)              --> batch , contr u1
    // I1(i1, k1, i2, a2, i3, a3) = I0(u2, k1, i2, i1, a2) * c(i1, i3, u2, a3)  --> batch i1, contr u2
    // R(i2, i3, i1, a2, a3) = I1(i1, k1, i2, a2, i3, a3) * g1(i2, i3, k1)      --> batch i2, i3, contr k1

  if (fork() == 0) {
      std::cout<<"***** Running unfused eq1 *****"<<std::endl;
      int tile_size = 1024;
    ListTensor<double> lg1 = ListTensor<double>(g1);
    ListTensor<double> lg0 = ListTensor<double>(g0);
    ListTensor<double> lc = ListTensor<double>(c);
    g0.destroy();
    g1.destroy();
    c.destroy();
    std::cout << "Made list tensors" << std::endl;
    std::chrono::high_resolution_clock::time_point t0 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> int0 =
        lg0.fastcc_multiply<double>(lc, BoundedPosition({0}), BoundedPosition({2}), tile_size);
    std::chrono::high_resolution_clock::time_point t1 =
        std::chrono::high_resolution_clock::now();
    std::cout<<"Made first intermediate tensor with "
             << int0.run_through_nnz() << " nnzs" << std::endl;
    std::vector<uint64_t> max_fibre_lengths_int0(int0.get_dimensionality(), 0);
    std::cout<<"int0 tensor fibre lengths: "<<std::endl;
    for(int i = 0; i < int0.get_dimensionality(); i++){
        max_fibre_lengths_int0[i] = int0.get_max_fibre_size(i);
        std::cout<<"Max fibre length for dim "<<i<<" is "<<max_fibre_lengths_int0[i]<<std::endl;
    }
    auto time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0);
    std::cout << "Time for first multiply: " << time_span.count() << std::endl;
    std::chrono::high_resolution_clock::time_point t2 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> int1 =
        int0.multiply_3d_tiled<double>(lc, BoundedPosition({3}), BoundedPosition({0}), BoundedPosition({1, 2, 4}),
                                       BoundedPosition({0}), BoundedPosition({2}), BoundedPosition({1, 3}), tile_size);
    std::chrono::high_resolution_clock::time_point t3 =
        std::chrono::high_resolution_clock::now();
    time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t3 - t2);
    std::cout<<"Made second intermediate tensor with "
             << int1.run_through_nnz() << " nnzs" << std::endl;
    std::vector<uint64_t> max_fibre_lengths_int1(int1.get_dimensionality(), 0);
    std::cout<<"int1 intermediate fibre lengths: "<<std::endl;
    for(int i = 0; i < int1.get_dimensionality(); i++){
        max_fibre_lengths_int1[i] = int1.get_max_fibre_size(i);
        std::cout<<"Max fibre length for dim "<<i<<" is "<<max_fibre_lengths_int1[i]<<std::endl;
    }
    std::cout << "Time for second multiply: " << time_span.count() << std::endl;
    std::chrono::high_resolution_clock::time_point t4 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> result = lg1.multiply_3d_tiled<double>(int1, BoundedPosition({2, 4}), BoundedPosition({1}), BoundedPosition({0, 3, 5}),
                                                              BoundedPosition({0, 1}), BoundedPosition({2}), BoundedPosition({}), tile_size);
    std::vector<uint64_t> max_fibre_lengths_result(result.get_dimensionality(), 0);
    std::cout<<"Result fibre lengths: "<<std::endl;
    for(int i = 0; i < result.get_dimensionality(); i++){
        max_fibre_lengths_result[i] = result.get_max_fibre_size(i);
        std::cout<<"Max fibre length for dim "<<i<<" is "<<max_fibre_lengths_result[i]<<std::endl;
    }
    std::chrono::high_resolution_clock::time_point t5 =
        std::chrono::high_resolution_clock::now();
    time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t5 - t4);
    std::cout << "Time for third multiply: " << time_span.count() << std::endl;
    std::cout << "result has " << result.run_through_nnz() << " nnzs"
              << std::endl;
    std::cout<<"***** Finished unfused eq0 *****"<<std::endl;

    exit(0);
  } else {
    int stat;
    wait(&stat);
  }
}

void run_all_molecules(std::string mol) {
    std::string prefix = "/mnt/extra_storage/fused_dlpno_data/all_equations_data/output/output/";
    //std::vector<std::string> molecules = {"C2H6", "C3H8", "C4H10", "C5H12"};
    //std::vector<std::string> molecules = {"C6H14", "C7H16", "C8H18", "C9H20"};
    //for (const auto &mol : molecules) {
    std::cout << "Running for molecule: " << mol << std::endl;
    std::string g0_path = prefix + mol + "/g_m_1_m_2_Κ_1.txt";
    std::string g1_path = prefix + mol + "/g_i_1_i_2_Κ_1.txt";
    std::string g2_path = prefix + mol + "/g_i_1_m_1_Κ_1.txt";
    std::string c_path = prefix + mol + "/C_m_1_a_1_i_1.txt";
    std::string c1_path = prefix + mol + "/C_m_1_a_1_i_1_i_2.txt";
    FastccTensor<double> g0 = FastccTensor<double>(g0_path, false);
    //FastccTensor<double> g2 = FastccTensor<double>(g2_path, false);
    FastccTensor<double> g1 = FastccTensor<double>(g1_path, false);
    //FastccTensor<double> c = FastccTensor<double>(c_path, false);
    FastccTensor<double> c1 = FastccTensor<double>(c1_path, false);
    g0._infer_dimensionality();
    g0._infer_shape();
    c1._infer_dimensionality();
    c1._infer_shape();
    g1._infer_dimensionality();
    g1._infer_shape();
    //g2._infer_dimensionality();
    //g2._infer_shape();
    //c1._infer_dimensionality();
    //c1._infer_shape();
    //int m = std::max({g0.get_shape()[0], c.get_shape()[1], c1.get_shape()[2]});
    //int i = std::max({g1.get_shape()[0], c.get_shape()[0], c1.get_shape()[0]});
    //int k = std::max({g0.get_shape()[2], g1.get_shape()[2]});
    //int a = std::max({c.get_shape()[2], c1.get_shape()[3]});
    //int m = std::max({g2.get_shape()[1], c.get_shape()[1], c1.get_shape()[2]});
    //int i = std::max({g2.get_shape()[0], c.get_shape()[0], c1.get_shape()[0]});
    //int k = g2.get_shape()[2];
    //int a = std::max({c.get_shape()[2], c1.get_shape()[3]});
    //std::cout<<"m: "<<m<<" i: "<<i<<" k: "<<k<<" a: "<<a<<std::endl;
    //g2.mark_shape({m, m, k});
    //g0.mark_shape({m, m, k});
    //g1.mark_shape({i, i, k});
    //c.mark_shape({i, m, a});
    //c1.mark_shape({i, i, m, a});
    //run_eq0_unfused(g0, g1, c);
    //run_eq1_unfused(g0, g1, c1);
    run_eq1_1dfused(g0, g1, c1);
    //run_eq1_fused(g0, g1, c1);
    //run_eq2_unfused(g2, c, c1);
    //g2.destroy();
    g0.destroy();
    g1.destroy();
    //c.destroy();
    c1.destroy();
    //}
}

void coarsen_and_run_all_molecules() {
    std::string prefix = "/mnt/extra_storage/fused_dlpno_data/all_equations_data/output/output/";
    std::vector<std::string> molecules = {"C4H10", "C5H12", "C6H14", "C7H16", "C8H18"};
    //std::vector<std::string> molecules = {"C2H6"};
    for (const auto &mol : molecules) {
    std::cout << "Running for molecule: " << mol << std::endl;
    std::string g0_path = prefix + mol + "/g_m_1_m_2_Κ_1.txt";
    std::string g1_path = prefix + mol + "/g_i_1_i_2_Κ_1.txt";
    std::string c_path = prefix + mol + "/C_m_1_a_1_i_1.txt";
    std::string c1_path = prefix + mol + "/C_m_1_a_1_i_1_i_2.txt";
    FastccTensor<double> g0 = FastccTensor<double>(g0_path, false);
    g0 = g0.coarsen(2);
    FastccTensor<double> g1 = FastccTensor<double>(g1_path, false);
    g1 = g1.coarsen(2);
    FastccTensor<double> c = FastccTensor<double>(c_path, false);
    c = c.coarsen(2);
    FastccTensor<double> c1 = FastccTensor<double>(c1_path, false);
    c1 = c1.coarsen(2);
    g0._infer_dimensionality();
    g0._infer_shape();
    c._infer_dimensionality();
    c._infer_shape();
    g1._infer_dimensionality();
    g1._infer_shape();
    c1._infer_dimensionality();
    c1._infer_shape();
    eq1_nnzk(g0, g1, c1);
    }
}

int main(int argc, char **argv) {
    //coarsen_and_run_all_molecules();
    if(argc < 2){
        std::cout<<"Please provide molecule name as command line argument"<<std::endl;
        return 1;
    }
    std::string molecule = argv[1];
    run_all_molecules(molecule);
}
