#include "contract.hpp"
#include "ittnotify.h"
#include "read.hpp"
#include <chrono>
#include <iostream>
#include <sys/resource.h>
#include <sys/wait.h>
#include <vector>
static float scaling_factor = 50.5;

void run_eq0_fused_nonindexed(FastccTensor<double> &g0, FastccTensor<double> &g1,
                   FastccTensor<double> &c) {
  // g0(u1, u2, k1) * c(i1, u1, a1) = I0(u2, k1, i1, a1)
  // I0(u2, k1, i1, a1) * c(i2, u2, a2) = I1(k1, i1, a1, i2, a2)
  // g1(i2, i1, k1) * I1(k1, i1, a1, i2, a2) = R(i2, i1, a1, a2)
  //
  //// fused structure for this can be
  // for i1 in c0 and g1-1
  //    for i2 in c0 and g1[i1]-0
  //        g0(u1, u2, k1) * c[i1](u1, a1) = I0(u2, k1, a1)
  //        I0(u2, k1, a1) * c[i2](u2, a2) = I1(k1, a1, a2)
  //        g1[i2][i1](k1) * I1(k1, a1, a2) = R[i1,i2](a1, a2)
  //or 
  // g0(u1, u2, k1) * c(i1, u1, a1) = I0(u2, k1, i1, a1)
  // for i1 in i0-2
  //    for i2 in c0 and g1-0
  //        I0[i1](u2, k1, a1) * c[i2](u2, a2) = I1(k1, a1, a2) // Indexing cost increases because of i2 for tensor I0
  //        g1[i2][i1](k1) * I1(k1, a1, a2) = R[i1,i2](a1, a2)

  int tile_size = 512;
  GroupedTensor<GroupedTensor<ListTensor<double>>> gg1 =
      GroupedTensor<GroupedTensor<ListTensor<double>>>(g1, BoundedPosition({1}),
                                                       BoundedPosition({0}));
  GroupedTensor<ListTensor<double>> gc0 =
      GroupedTensor<ListTensor<double>>(c, BoundedPosition({0}));
  TileIndexedTensor<double> tg0 =
      TileIndexedTensor<double>(g0, CoOrdinate({0}), tile_size);
  TileIndexedTensor<double> tc0 =
      TileIndexedTensor<double>(c, CoOrdinate({1}), tile_size);
  std::vector<uint64_t> ispace_0_left;
  gc0.get_keys(ispace_0_left);

  BoundedCoordinate i_sample = c.get_nonzeros()
                                   .front()
                                   .get_coords()
                                   .gather(BoundedPosition({0}))
                                   .get_bounded();
  BoundedCoordinate j_sample = g1.get_nonzeros()
                                   .front()
                                   .get_coords()
                                   .gather(BoundedPosition({0}))
                                   .get_bounded();
  int* outer_shape = new int[2];
  BoundedCoordinate(i_sample, j_sample).get_shape(outer_shape);
  //int num_workers = std::thread::hardware_concurrency();
  int num_workers = 1;
  std::vector<ListTensor<ListTensor<double>>> thread_results(num_workers);
  //tf::Taskflow taskflow;
  //tf::Executor executor(num_workers);
  __itt_resume();
  std::chrono::high_resolution_clock::time_point t0 =
      std::chrono::high_resolution_clock::now();
  GroupedTensor<ListTensor<double>> gi0_inplace(4, BoundedPosition({2}));
  BoundedCoordinate sample_left = g0.get_nonzeros()
                                      .front()
                                      .get_coords()
                                      .remove(BoundedPosition({0}))
                                      .get_bounded();
  BoundedCoordinate sample_right = c.get_nonzeros()
                                       .front()
                                       .get_coords()
                                       .remove(BoundedPosition({1}))
                                       .get_bounded();
  std::vector<int> gi0_shape;
  std::vector<int> sample_left_shape = sample_left.get_shape();
  std::vector<int> sample_right_shape = sample_right.get_shape();
  gi0_shape.insert(gi0_shape.end(), sample_left_shape.begin(), sample_left_shape.end());
  gi0_shape.insert(gi0_shape.end(), sample_right_shape.begin(),sample_right_shape.end());
  gi0_inplace.set_shape(gi0_shape);
  gi0_inplace.fastcc_mac(tg0, tc0, sample_left, sample_right, tile_size);
    std::chrono::high_resolution_clock::time_point t_firstmul =
      std::chrono::high_resolution_clock::now();
  std::vector<uint64_t> ispace_0;
  gi0_inplace.get_keys(ispace_0);
  for (int i : ispace_0) {
    std::vector<uint64_t> jspace_0_left = ispace_0_left, jspace_0_right;
    GroupedTensor<ListTensor<double>> &g1_slice = gg1[i];
    g1_slice.get_keys(jspace_0_right);
    std::unordered_set<uint64_t> jspace_0(jspace_0_left.begin(),
                                          jspace_0_left.end());
    jspace_0.insert(jspace_0_right.begin(), jspace_0_right.end());
    ListTensor<double> &gi0_slice = gi0_inplace[i];
    for (int j : jspace_0) {
      //taskflow.emplace([&, i, j]() {
        //int my_id = executor.this_worker_id();
        ListTensor<double> i1 = gi0_slice.template multiply_3d<double>(
            gc0[j], {}, {0}, {1, 2}, {}, {0}, {1}); // 21% of the time in total.
        ListTensor<double> &g11 = g1_slice[j];
        auto r_ij =
            g11.template multiply_3d<double>(i1, {}, {0}, {}, {}, {0}, {1, 2});
        i1.destroy();
        //thread_results[my_id].push_nnz(r_ij, i, i_sample, j, j_sample);
        thread_results[0].push_nnz(r_ij, i, i_sample, j, j_sample);
      //});
    }
  }
  //executor.run(taskflow).wait();
  for (int i = 1; i < num_workers; i++) {
    thread_results[0].concatenate(thread_results[i]);
  }
  thread_results[0].set_shape(outer_shape);
  __itt_pause();
  std::chrono::high_resolution_clock::time_point t1 =
      std::chrono::high_resolution_clock::now();
  auto time_span =
      std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0);
  std::cout << "Time for fused multiply: " << time_span.count() << std::endl;
  ListTensor<double> final_result = thread_results[0].template flatten<double>();
  std::cout << "Got final result with " << final_result.run_through_nnz()
            << " nnzs" << std::endl;
}

void run_eq0_fused(FastccTensor<double> &g0, FastccTensor<double> &g1,
                   FastccTensor<double> &c) {
  // g0(u1, u2, k1) * c(i1, u1, a1) = I0(u2, k1, i1, a1)
  // I0(u2, k1, i1, a1) * c(i2, u2, a2) = I1(k1, i1, a1, i2, a2)
  // g1(i2, i1, k1) * I1(k1, i1, a1, i2, a2) = R(i2, i1, a1, a2)
  //
  //// fused structure for this can be
  // for i1 in c0 and g1-1
  //    for i2 in c0 and g1[i1]-0
  //        g0(u1, u2, k1) * c[i1](u1, a1) = I0(u2, k1, a1)
  //        I0(u2, k1, a1) * c[i2](u2, a2) = I1(k1, a1, a2)
  //        g1[i2][i1](k1) * I1(k1, a1, a2) = R[i1,i2](a1, a2)
  //or 
  // g0(u1, u2, k1) * c(i1, u1, a1) = I0(u2, k1, i1, a1)
  // for i1 in i0-2
  //    for i2 in c0 and g1-0
  //        I0[i1](u2, k1, a1) * c[i2](u2, a2) = I1(k1, a1, a2) // Indexing cost increases because of i2 for tensor I0
  //        g1[i2][i1](k1) * I1(k1, a1, a2) = R[i1,i2](a1, a2)

  int tile_size = 512;
  int df = g0.get_shape()[2];
  int pno = c.get_shape()[2];
  GroupedTensor<GroupedTensor<ListTensor<double>>> gg1 =
      GroupedTensor<GroupedTensor<ListTensor<double>>>(g1, BoundedPosition({1}),
                                                       BoundedPosition({0}));
  GroupedTensor<TileIndexedTensor<double>> gc0 =
      GroupedTensor<TileIndexedTensor<double>>(c, BoundedPosition({0}), BoundedPosition({0}));
  std::cout<<"formed gc0 with "<<gc0.compute_nnz_count()<<" nnzs"<<std::endl;
  TileIndexedTensor<double> tg0 =
      TileIndexedTensor<double>(g0, CoOrdinate({0}), tile_size);
  TileIndexedTensor<double> tc0 =
      TileIndexedTensor<double>(c, CoOrdinate({1}), tile_size);
  std::vector<uint64_t> ispace_0_left;
  std::vector<int> i1_shape = {df, pno, pno};
  gc0.get_keys(ispace_0_left);

  BoundedCoordinate i_sample = c.get_nonzeros()
                                   .front()
                                   .get_coords()
                                   .gather(BoundedPosition({0}))
                                   .get_bounded();
  BoundedCoordinate j_sample = g1.get_nonzeros()
                                   .front()
                                   .get_coords()
                                   .gather(BoundedPosition({0}))
                                   .get_bounded();
  int* outer_shape = new int[2];
  BoundedCoordinate(i_sample, j_sample).get_shape(outer_shape);
  int num_workers = std::thread::hardware_concurrency()/2;
  //int num_workers = 1;
  std::vector<ListTensor<ListTensor<double>>> thread_results(num_workers);
  tf::Taskflow taskflow;
  tf::Executor executor(num_workers);
  //__itt_resume();
  std::chrono::high_resolution_clock::time_point t0 =
      std::chrono::high_resolution_clock::now();
  GroupedTensor<TileIndexedTensor<double>> gi0_inplace(4, BoundedPosition({2}));
  BoundedCoordinate sample_left = g0.get_nonzeros()
                                      .front()
                                      .get_coords()
                                      .remove(BoundedPosition({0}))
                                      .get_bounded();
  BoundedCoordinate sample_right = c.get_nonzeros()
                                       .front()
                                       .get_coords()
                                       .remove(BoundedPosition({1}))
                                       .get_bounded();
  std::vector<int> gi0_shape;
  std::vector<int> sample_left_shape = sample_left.get_shape();
  std::vector<int> sample_right_shape = sample_right.get_shape();
  gi0_shape.insert(gi0_shape.end(), sample_left_shape.begin(), sample_left_shape.end());
  gi0_shape.insert(gi0_shape.end(), sample_right_shape.begin(),sample_right_shape.end());
  gi0_inplace.set_shape(gi0_shape);
  std::cout<<"Gonna run first contraction to form intermediate tensor"<<std::endl;
  gi0_inplace.fastcc_mac(tg0, tc0, sample_left, sample_right, tile_size, BoundedPosition({2}), BoundedPosition({0}));
    std::chrono::high_resolution_clock::time_point t_firstmul =
      std::chrono::high_resolution_clock::now();
  auto time_span_firstmul =
      std::chrono::duration_cast<std::chrono::duration<double>>(t_firstmul - t0);
  std::cout << "Time for first unfused multiply: " << time_span_firstmul.count() << std::endl;
  std::cout<<"Number of non-zeros in intermediate tensor: "<<gi0_inplace.compute_nnz_count()<<std::endl;

  std::vector<uint64_t> ispace_0;
  gi0_inplace.get_keys(ispace_0);
  __itt_resume();
  for (int i : ispace_0) {
    std::vector<uint64_t> jspace_0_left = ispace_0_left, jspace_0_right;
    GroupedTensor<ListTensor<double>> &g1_slice = gg1[i];
    g1_slice.get_keys(jspace_0_right);
    std::sort(jspace_0_right.begin(), jspace_0_right.end());
    std::sort(jspace_0_left.begin(), jspace_0_left.end());
    TileIndexedTensor<double> &gi0_slice = gi0_inplace[i];
    std::vector<uint64_t> jspace_0;
    std::set_intersection(jspace_0_left.begin(), jspace_0_left.end(),
                              jspace_0_right.begin(), jspace_0_right.end(),
                              std::back_inserter(jspace_0));
    for (int j : jspace_0){
      taskflow.emplace([&, i, j]() {
        int my_id = executor.this_worker_id();
        ListTensor<double> i1 = gi0_slice.template fastcc_multiply<double>(
            gc0[j]); // 21% of the time in total.
        //i1.set_shape(i1_shape.data());
        ListTensor<double> &g11 = g1_slice[j];
        auto r_ij =
            g11.template multiply_3d<double>(i1, {}, {0}, {}, {}, {0}, {1, 2});
        i1.destroy();
        thread_results[my_id].push_nnz(r_ij, i, i_sample, j, j_sample);
        //thread_results[0].push_nnz(r_ij, i, i_sample, j, j_sample);
      });
    }
  }
  executor.run(taskflow).wait();
  for (int i = 1; i < num_workers; i++) {
    thread_results[0].concatenate(thread_results[i]);
  }
  thread_results[0].set_shape(outer_shape);
  __itt_pause();
  std::chrono::high_resolution_clock::time_point t1 =
      std::chrono::high_resolution_clock::now();
  auto time_span =
      std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0);
  std::cout << "Time for fused multiply: " << time_span.count() << std::endl;
  ListTensor<double> final_result = thread_results[0].template flatten<double>();
  std::cout << "Got final result with " << final_result.run_through_nnz()
            << " nnzs" << std::endl;
  //std::ofstream outfile("result_eq0_fused.tns");
  //outfile << final_result.to_string();
}

void run_eq0_unfused(FastccTensor<double> &g0, FastccTensor<double> &g1,
                     FastccTensor<double> &c) {

  if (fork() == 0) {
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
        int0.multiply_3d<double>(lc, {}, {0}, {1, 2, 3}, {}, {1}, {0, 2});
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

    exit(0);
  } else {
    int stat;
    wait(&stat);
  }
}

void compare_permutation(FastccTensor<double> TA_result, FastccTensor<double> fastcc_result){
    // TA_result is i, mu, k, a.
    // ours is mu, k, i, a.
    IndexedTensor<double> their = IndexedTensor<double>(TA_result, {1, 2, 0, 3});
    IndexedTensor<double> ours = IndexedTensor<double>(fastcc_result, {0, 1, 2, 3});

    if(their == ours){
        std::cout<<"all entries from ours match theirs"<<std::endl;
    }
    if(ours == their){
        std::cout<<"all entries from theirs match ours"<<std::endl;
    }

}



void run_line3(FastccTensor<double> &g0, FastccTensor<double> &c, FastccTensor<double> &their_result) {
  // g0(u1, u2, k1) * c(i1, u1, a1) = I0(u2, k1, i1, a1)

  int tile_size = 256;
  if (fork() == 0) {
    ListTensor<double> lg0 = ListTensor<double>(g0);
    ListTensor<double> lc = ListTensor<double>(c);
    std::chrono::high_resolution_clock::time_point t1 =
        std::chrono::high_resolution_clock::now();
    ListTensor<double> int0 =
        lg0.multiply_3d<double>(lc, {}, {0}, {1, 2}, {}, {1}, {0, 2});
    std::chrono::high_resolution_clock::time_point t2 =
        std::chrono::high_resolution_clock::now();

    auto time_span =
        std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1);
    std::cout << "Time for 3d multiply: " << time_span.count() << std::endl;
    std::cout << "result has " << int0.run_through_nnz() << " nnzs"
              << std::endl;
    FastccTensor<double> result = int0.to_tensor();
    result._infer_dimensionality();
    result._infer_shape();
    compare_permutation(their_result, result);
    result.write("./result_line3.tns");
    exit(0);
  } else {
    int stat;
    wait(&stat);
  }
}

void run_test_example(FastccTensor<double> &opq) {

    // r(o,q,r) = i(o,p,q) * i(o,p,r)
    opq._infer_dimensionality();
    opq._infer_shape();
    ListTensor<double> opq_lt = ListTensor<double>(opq);
    ListTensor<double> result =
        opq_lt.multiply_3d<double>(opq_lt, {0, 1}, {}, {2}, {0, 1}, {}, {2});
    FastccTensor<double> resultff = result.to_tensor();
    resultff._infer_dimensionality();
    resultff._infer_shape();
    resultff.write("./result_fastcc.tns");
}

int main() {

  FastccTensor<double> g0 = FastccTensor<double>("./g_m1_m2_k1.tns", false);
  FastccTensor<double> c = FastccTensor<double>("./C_i1_m1_a1.tns", false);
  g0._infer_dimensionality();
  g0._infer_shape();
  c._infer_dimensionality();
  c._infer_shape();
  FastccTensor<double> g1 = FastccTensor<double>("./g_i2_i1_k1.tns", false);
  g1._infer_dimensionality();
  g1._infer_shape();
  //run_eq0_fused_nonindexed(g0, g1, c);
  //run_eq0_fused(g0, g1, c);
  run_eq0_unfused(g0, g1, c);

  //FastccTensor<double> their_result = FastccTensor<double>("./I_i1_m2_k1_a1.tns", false);
  //their_result._infer_dimensionality();
  //their_result._infer_shape();
  //run_line3(g, c, their_result);
  //g1._infer_dimensionality();
  //g1._infer_shape();

  //FastccTensor<double> C_o_p_q = FastccTensor<double>("./C_o_p_q.tns", false);
  //run_test_example(C_o_p_q);

  //FastccTensor<double> our_result = FastccTensor<double>("./result_line3.tns", true);
  //our_result._infer_dimensionality();
  //our_result._infer_shape();
  //compare_permutation(their_result, our_result);
  //run_test_example(opq);
}
