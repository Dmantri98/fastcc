#ifndef CONTRACT_HPP
#define CONTRACT_HPP
#include "coordinate.hpp"
#include "taskflow/taskflow/taskflow.hpp"
#include "timer.hpp"
#include "types.hpp"
#include "index_tensors.hpp"
#include <algorithm>
//#include <ankerl/unordered_dense.h>
#include "unordered_dense/include/ankerl/unordered_dense.h"
#include <omp.h>
#include <atomic>
#include <chrono>
#include <forward_list>
#include <iostream>
#include <ranges>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

template <class DT> class FastccTensor {
private:
  std::vector<NNZ<DT>> nonzeros;
  int *shape;
  int dimensionality = 42;

public:
  using iterator = typename std::vector<NNZ<DT>>::iterator;
  using value_type = typename std::vector<NNZ<DT>>::value_type;
  iterator begin() { return nonzeros.begin(); }
  iterator end() { return nonzeros.end(); }
  FastccTensor(std::string fname, bool);
  double reduce() {
    double sum = 0;
    for (auto &nnz : nonzeros) {
      sum += nnz.get_data();
    }
    return sum;
  }
  void write(std::string fname);
  int get_dimensionality() const {
    if (dimensionality == 42) {
        std::cerr << "Error, trying to access dimensionality of an uninitialized tensor" << std::endl;
        exit(1);
    }
    return dimensionality;
  }
  // Constructor for a tensor of given shape and number of non-zeros, fills
  // with random values and indices
  FastccTensor(int size, int dimensionality, int *shape) {
    this->shape = shape;
    this->dimensionality = dimensionality;
    nonzeros.reserve(size);
    for (int i = 0; i < size; i++) {
      nonzeros.emplace_back(dimensionality, shape);
    }
  }
  std::string to_string() {
    std::string str = "";
    for (auto &nnz : nonzeros) {
      str += nnz.to_string() + "\n";
    }
    return str;
  }
  // Make a tensor with just ones at given positions
  template <class It> FastccTensor(It begin, It end) {
    for (auto it = begin; it != end; it++) {
      if constexpr (std::is_class<DT>::value) {
        nonzeros.emplace_back(DT(), *it);
      } else {
        nonzeros.emplace_back(1.0, *it);
      }
    }
    this->_infer_dimensionality();
    this->_infer_shape();
  }
  FastccTensor(int size = 0) { nonzeros.reserve(size); }
  std::vector<NNZ<DT>> &get_nonzeros() { return nonzeros; }
  const NNZ<DT> &nnz_at(int index) const { return nonzeros[index]; }
  int get_size() const { return nonzeros.size(); }
  void _infer_dimensionality() {
    if (nonzeros.size() > 0) {
      dimensionality = nonzeros[0].get_coords().get_dimensionality();
    }
  }
  std::string get_shape_string() {
    if (dimensionality == 42) {
      this->_infer_dimensionality();
      this->_infer_shape();
    }
    std::string str = "";
    for (int i = 0; i < dimensionality; i++) {
      str += std::to_string(shape[i]) + " ";
    }
    return str;
  }
  int *get_shape_ref() {
    if (dimensionality == 42) {
      this->_infer_dimensionality();
      this->_infer_shape();
    }
    return shape;
  }
  void _infer_shape() {
    // TODO this is a mem-leak. Add a guard before allocation
    if (nonzeros.size() > 0) {
      shape = new int[dimensionality];
      for (int i = 0; i < dimensionality; i++) {
        shape[i] = 0;
      }
      for (auto &nnz : nonzeros) {
        auto coords = nnz.get_coords();
        for (int i = 0; i < dimensionality; i++) {
          if (coords.get_index(i) > shape[i]) {
            shape[i] = coords.get_index(i);
          }
        }
      }
      std::vector<int> shape_vec(shape, shape + dimensionality);
      for (auto &nnz : nonzeros) {
        nnz.get_coords().set_shape(shape_vec);
      }
    }
  }

  template <class Right>
  std::pair<uint64_t, uint64_t> bound_output_nnz_inner_outer(FastccTensor<Right> &other,
                                                 CoOrdinate left_contr,
                                                 CoOrdinate right_contr) {
    // first compute number of FLOPs
    std::vector<int> all_indices = std::vector<int>(this->get_dimensionality());
    std::iota(all_indices.begin(), all_indices.end(), 0);
    CoOrdinate left_external = CoOrdinate(all_indices).remove(left_contr);
    SmallIndexedTensor<DT> left_indexed =
        SmallIndexedTensor<DT>(*this, left_external);
    SmallIndexedTensor<Right> right_indexed =
        SmallIndexedTensor<Right>(other, right_contr);
    uint64_t flop_count = 0;
    uint64_t lower_bound = 0;
    uint64_t upper_bound = 0;
    for (auto &left_slice : left_indexed.indexed_tensor) {
      uint64_t row_nnz_lb = 0;
      uint64_t row_nnz_ub = 0;
      for (auto &left_pair : left_slice.second) {
        flop_count += right_indexed.row_size_of(left_pair.first);
        row_nnz_lb += right_indexed.row_size_of(left_pair.first);
        row_nnz_ub += right_indexed.row_size_of(left_pair.first);
      }
      row_nnz_lb = row_nnz_lb / left_slice.second.size() +
                         (row_nnz_lb % left_slice.second.size() != 0);
      row_nnz_ub = std::min(row_nnz_ub, right_indexed.get_linearization_bound());
      upper_bound += row_nnz_ub;
      lower_bound += row_nnz_lb;
    }
    // lower bound is F/NNZ_l
    // upper bound is F
    return {lower_bound, upper_bound};
  }

  template <class Right>
  std::pair<uint64_t, uint64_t> bound_output_nnz_outer_outer(FastccTensor<Right> &other,
                                                 CoOrdinate left_contr,
                                                 CoOrdinate right_contr) {
    // first compute number of FLOPs
    SmallIndexedTensor<DT> left_indexed =
        SmallIndexedTensor<DT>(*this, left_contr);
    SmallIndexedTensor<Right> right_indexed =
        SmallIndexedTensor<Right>(other, right_contr);
    uint64_t lower_bound = 0;
    uint64_t upper_bound = 0;
    for (auto &left_slice : left_indexed.indexed_tensor) {
      auto &right_slice = right_indexed.indexed_tensor[left_slice.first];
      uint64_t this_size = left_slice.second.size() * right_slice.size();
      upper_bound += this_size;
      if (lower_bound < this_size)
        lower_bound = this_size;
    }
    return {lower_bound, upper_bound};
  }

template <class RES, class RIGHT>
  ListTensor<RES>
  fastcc_multiply(FastccTensor<RIGHT> &other, CoOrdinate left_contr,
                                 CoOrdinate right_contr, int tile_size = 100) {
    // for l_T
    //   for r_T
    //      for c
    //         for T_r
    //             for T_l
    int result_dimensionality =
        this->get_dimensionality() + other.get_dimensionality() -
        (left_contr.get_dimensionality() + right_contr.get_dimensionality());
    BoundedCoordinate sample_left = this->nonzeros[0]
                                      .get_coords()
                                      .remove(left_contr)
                                      .get_bounded();
    BoundedCoordinate sample_right = other.nonzeros[0]
                                         .get_coords()
                                         .remove(right_contr)
                                         .get_bounded();
    int num_workers = std::thread::hardware_concurrency() / 2;
    //int num_workers = 1;
    init_heaps(num_workers);
    tf::Taskflow taskflow;
    tf::Executor executor(num_workers);

    TileIndexedTensor<DT>* left_indexed = nullptr;
    TileIndexedTensor<DT>* right_indexed = nullptr; //TODO change to RIGHT
    omp_set_nested(1);
#pragma omp parallel num_threads(2)
    {
        if(omp_get_thread_num() == 0){
            left_indexed = new TileIndexedTensor<DT>(*this, left_contr, tile_size);
        }
        else{
            right_indexed = new TileIndexedTensor<DT>(other, right_contr, tile_size); //TODO same as above
        }

    }
    uint64_t left_inner_max = left_indexed->tile_size;
    uint64_t right_inner_max = right_indexed->tile_size;

    std::vector<TileAccumulatorDense<DT>> thread_local_accumulators; //TODO change to RES

    ListTensor<RES>* thread_local_results = (ListTensor<RES>*) malloc(num_workers * sizeof(ListTensor<RES>));
    for (int _iter = 0; _iter < num_workers; _iter++) {
      thread_local_accumulators.push_back(
          TileAccumulatorDense<DT>(left_inner_max, right_inner_max, _iter));
      thread_local_results[_iter] = ListTensor<RES>(result_dimensionality, _iter);
    }


    for (int i = 0; i < left_indexed->num_tiles(); i++){
      for (int j = 0; j < right_indexed->num_tiles(); j++){
          auto &left_tile = left_indexed->indexed_tensor[i];
          auto &right_tile = right_indexed->indexed_tensor[j];

        taskflow.emplace([&, i, j]() mutable {
          int my_id = executor.this_worker_id();
          TileAccumulatorDense<DT> &myacc =
              thread_local_accumulators[my_id];
          myacc.reset_accumulator(i, j);
          for (const auto &left_entry : left_tile) {
            auto right_entry = right_tile.find(left_entry.first);
            if (right_entry != right_tile.end()) {
              for (auto &left_ev :
                   left_entry.second) { // loop over (e_l, nnz_l): external
                                        // left, nnz at that external left.
                for (auto &right_ev : right_entry->second) {
                  uint64_t co_ordinate =
                      left_ev.first * right_inner_max + right_ev.first;
                  myacc.update(co_ordinate, left_ev.second * right_ev.second); //TODO change the * to an overload on DT and RIGHT template types
                }
              }
            }
          }
          myacc.drain_into(thread_local_results[my_id],
                           sample_left, sample_right);
        });
      }
    }
    executor.run(taskflow).wait();

    ListTensor<RES>& result_tensor = thread_local_results[0];
    for (int iter = 1; iter < num_workers; iter++) {
      result_tensor.concatenate(thread_local_results[iter]);
    }
    return result_tensor;
  }

  template <class RES, class RIGHT>
  ListTensor<RES>
  tile2d_outer_multiply(FastccTensor<RIGHT> &other, CoOrdinate left_contr,
                       CoOrdinate right_contr, int tile_size = 100) {
    // for l_T
    //   for r_T
    //      for c
    //         for T_r
    //             for T_l
    int result_dimensionality =
        this->get_dimensionality() + other.get_dimensionality() -
        (left_contr.get_dimensionality() + right_contr.get_dimensionality());
    BoundedCoordinate sample_left = this->nonzeros[0]
                                        .get_coords()
                                        .remove(left_contr)
                                        .get_bounded(this->get_shape_ref());
    BoundedCoordinate sample_right = other.nonzeros[0]
                                         .get_coords()
                                         .remove(right_contr)
                                         .get_bounded(other.get_shape_ref());
    std::cout << "Result dimensionality: " << result_dimensionality
              << std::endl;
    std::chrono::high_resolution_clock::time_point start, end;
    start = std::chrono::high_resolution_clock::now();

    TileIndexedTensor<DT> left_indexed =
        TileIndexedTensor<DT>(*this, left_contr, tile_size);
    uint64_t left_inner_max = left_indexed.tile_size;
    TileIndexedTensor<RIGHT> right_indexed =
        TileIndexedTensor<RIGHT>(other, right_contr, left_indexed.tile_size);
    uint64_t right_inner_max = right_indexed.tile_size;

    TileAccumulatorMap<RES> tile_accumulator(left_inner_max, right_inner_max);
    end = std::chrono::high_resolution_clock::now();
    double time_taken =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count();
    std::cout << "Time taken to index: " << time_taken << std::endl;
    ListTensor<RES> result_tensor(result_dimensionality);
    Timer mytimer;

    start = std::chrono::high_resolution_clock::now();

    for (auto &left_tile : left_indexed.indexed_tensor) {
      for (auto &right_tile : right_indexed.indexed_tensor) {
        tile_accumulator.reset_accumulator(left_tile.first, right_tile.first);
        for (const auto &left_entry : left_tile.second) {
          auto right_entry =
              right_tile.second.find(left_entry.first);
          if (right_entry != right_tile.second.end()) {
            for (auto &left_ev :
                 left_entry.second) { // loop over (e_l, nnz_l): external
                                      // left, nnz at that external left.
              for (auto &right_ev : right_entry->second) {
                tile_accumulator.update(left_ev.first * right_inner_max +
                                            right_ev.first,
                                        left_ev.second * right_ev.second);
              }
            }
          }
        }
        // drain here.
        mytimer.start_timer("drain");
        tile_accumulator.drain_into(result_tensor, sample_left, sample_right);
        mytimer.end_timer("drain");
      }
    }
    end = std::chrono::high_resolution_clock::now();
    time_taken =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count();
    std::cout << "Time taken to contract: " << time_taken << std::endl;
    mytimer.print_all_times();

    start = std::chrono::high_resolution_clock::now();

    end = std::chrono::high_resolution_clock::now();
    time_taken =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count();
    std::cout << "Time taken to writeback: " << time_taken << std::endl;
    std::cout << "Got " << result_tensor.compute_nnz_count() << " nonzeros"
              << std::endl;
    return result_tensor;
  }

  // ASSUMEs batch indices have same shape in both tensors.
  template <class RES, class RIGHT>
  ListTensor<RES> multiply_3d(FastccTensor<RIGHT> &other, CoOrdinate left_batch,
                              CoOrdinate left_contr, CoOrdinate left_ex,
                              CoOrdinate right_batch, CoOrdinate right_contr,
                              CoOrdinate right_ex) {
    // always run 4D loop structure, if the coordinates are empty then the
    // iteration is a singleton.
    // for b
    //    for l
    //       for c
    //           for r
    BoundedCoordinate sample_batch =
        this->nonzeros[0].get_coords().gather(left_batch).get_bounded();
    BoundedCoordinate sample_rightex =
        other.nonzeros[0].get_coords().gather(right_ex).get_bounded();
    BoundedCoordinate sample_leftex =
        this->nonzeros[0].get_coords().gather(left_ex).get_bounded();
    uint64_t batch_max = sample_batch.get_linear_bound();
    if (batch_max == 1) {
      assert(left_batch.get_dimensionality() == 0);
      assert(right_batch.get_dimensionality() == 0);
    } else {
      assert(left_batch.get_dimensionality() > 0);
      assert(right_batch.get_dimensionality() ==
             left_batch.get_dimensionality());
    }
    if (left_contr.get_dimensionality() != 0) {
      assert(this->get_nonzeros()[0]
                 .get_coords()
                 .gather(left_contr)
                 .get_linearized_max() == other.get_nonzeros()[0]
                                              .get_coords()
                                              .gather(right_contr)
                                              .get_linearized_max());
    }
    InputTensorMap3D<DT> left_indexed =
        InputTensorMap3D<DT>(*this, left_batch, left_ex, left_contr, batch_max);
    InputTensorMap3D<RIGHT> right_indexed = InputTensorMap3D<RIGHT>(
        other, right_batch, right_contr, right_ex, batch_max);
    init_heaps(1);

    RES *workspace =
        (RES *)calloc(sample_rightex.get_linear_bound(), sizeof(RES));
    ListTensor<RES> result_tensor(sample_batch.get_dimensionality() +
                                      sample_leftex.get_dimensionality() +
                                      sample_rightex.get_dimensionality(),
                                  0);

    for (uint64_t batch_iter = 0; batch_iter < batch_max; batch_iter++) {
        // TODO check for right_indexed[batch_iter] == empty
      for (auto &left_slice_l : left_indexed.indexed_tensor[batch_iter]) { //left_slice_l is type of key value pair of hashmap
        for (auto &left_slice_c : left_slice_l.second) { //left_slice_c is type of pair of c and data nnz (iterator of vector)
          auto right_iter_r =
              right_indexed.indexed_tensor[batch_iter].find(left_slice_c.first);
          if (right_iter_r == right_indexed.indexed_tensor[batch_iter].end()) {
            continue;
          }
          for (auto &right_nnz : right_iter_r->second) {
            auto ws_index =
                right_nnz.first == uint64_t(-1) ? 0 : right_nnz.first;
            workspace[ws_index] += left_slice_c.second * right_nnz.second;
          }
        }
        // delinearize b, l, r and put data.
        for (uint64_t ws_iter = 0; ws_iter < sample_rightex.get_linear_bound();
             ws_iter++) {
          if (workspace[ws_iter] != RES()) {
            // put data
            CompactCordinate res_cord =
                CompactCordinate(batch_iter, sample_batch, left_slice_l.first,
                                 sample_leftex, ws_iter, sample_rightex, 0);
            result_tensor.push_nnz(workspace[ws_iter], res_cord);
          }
        }
        memset(workspace, 0, sample_rightex.get_linear_bound() * sizeof(RES));
      }
    }
    return result_tensor;
  }

template <class RES, class RIGHT>
  ListTensor<RES> multiply_3d_parallel(FastccTensor<RIGHT> &other, CoOrdinate left_batch,
                              CoOrdinate left_contr, CoOrdinate left_ex,
                              CoOrdinate right_batch, CoOrdinate right_contr,
                              CoOrdinate right_ex) {
    // always run 4D loop structure, if the coordinates are empty then the
    // iteration is a singleton.
    // for b
    //    for l
    //       for c
    //           for r
    BoundedCoordinate sample_batch =
        this->nonzeros[0].get_coords().gather(left_batch).get_bounded();
    BoundedCoordinate sample_rightex =
        other.nonzeros[0].get_coords().gather(right_ex).get_bounded();
    BoundedCoordinate sample_leftex =
        this->nonzeros[0].get_coords().gather(left_ex).get_bounded();
    uint64_t batch_max = sample_batch.get_linear_bound();
    if (batch_max == 1) {
      assert(left_batch.get_dimensionality() == 0);
      assert(right_batch.get_dimensionality() == 0);
    } else {
      assert(left_batch.get_dimensionality() > 0);
      assert(right_batch.get_dimensionality() ==
             left_batch.get_dimensionality());
    }
    if (left_contr.get_dimensionality() != 0) {
      assert(this->get_nonzeros()[0]
                 .get_coords()
                 .gather(left_contr)
                 .get_linearized_max() == other.get_nonzeros()[0]
                                              .get_coords()
                                              .gather(right_contr)
                                              .get_linearized_max());
    }
    InputTensorMap3D<DT> left_indexed =
        InputTensorMap3D<DT>(*this, left_batch, left_ex, left_contr, batch_max);
    InputTensorMap3D<RIGHT> right_indexed = InputTensorMap3D<RIGHT>(
        other, right_batch, right_contr, right_ex, batch_max);
    int num_workers = std::thread::hardware_concurrency() / 2;
    init_heaps(num_workers);

    RES** workspaces = (RES**)malloc(num_workers * sizeof(RES*));
    ListTensor<RES>* result_tensors = (ListTensor<RES>*)malloc(num_workers * sizeof(ListTensor<RES>));
    for (int _titer = 0; _titer < num_workers; _titer++) {
      workspaces[_titer] =
          (RES *)calloc(sample_rightex.get_linear_bound(), sizeof(RES));
      result_tensors[_titer] =
          ListTensor<RES>(sample_batch.get_dimensionality() +
                              sample_leftex.get_dimensionality() +
                              sample_rightex.get_dimensionality(),
                          _titer);
    }
    tf::Taskflow taskflow;
    tf::Executor executor(num_workers);

    for (uint64_t batch_iter = 0; batch_iter < batch_max; batch_iter++) {
      for (auto &left_slice_l :
           left_indexed
               .indexed_tensor[batch_iter]) { // left_slice_l is type of key
                                              // value pair of hashmap
        taskflow.emplace([&, batch_iter, left_slice_l]() mutable {
          int my_id = executor.this_worker_id();
          for (auto &left_slice_c :
               left_slice_l.second) { // left_slice_c is type of pair of c and
                                      // data nnz (iterator of vector)
            auto right_iter_r = right_indexed.indexed_tensor[batch_iter].find(
                left_slice_c.first);
            if (right_iter_r ==
                right_indexed.indexed_tensor[batch_iter].end()) {
              continue;
            }
            for (auto &right_nnz : right_iter_r->second) {
              auto ws_index =
                  right_nnz.first == uint64_t(-1) ? 0 : right_nnz.first;
              workspaces[my_id][ws_index] +=
                  left_slice_c.second * right_nnz.second;
            }
          }
          // delinearize b, l, r and put data.
          for (uint64_t ws_iter = 0;
               ws_iter < sample_rightex.get_linear_bound(); ws_iter++) {
            if (workspaces[my_id][ws_iter] != RES()) {
              // put data
              CompactCordinate res_cord =
                  CompactCordinate(batch_iter, sample_batch, left_slice_l.first,
                                   sample_leftex, ws_iter, sample_rightex, my_id);
              result_tensors[my_id].push_nnz(workspaces[my_id][ws_iter],
                                             res_cord);
            }
          }
          memset(workspaces[my_id], 0,
                 sample_rightex.get_linear_bound() * sizeof(RES));
        });
      }
    }
    executor.run(taskflow).wait();
    for (int iter = 1; iter < num_workers; iter++) {
      result_tensors[0].concatenate(result_tensors[iter]);
    }

    return result_tensors[0];
  }


  // TODO redo this with indexed tensor maybe.
  // In-place eltwise operations
  // For sparse tensors, the += can in-fact increase non-zeros.
#define OVERLOAD_OP(OP)                                                        \
  void operator OP(Tensor<DT> *other) {                                        \
    hashmap_vals indexed_tensor;                                               \
    for (auto &nnz : nonzeros) {                                               \
      indexed_tensor[nnz.get_coords()] = nnz.get_data();                       \
    }                                                                          \
    nonzeros.clear();                                                          \
    for (auto &nnz : (*other)) {                                               \
      auto ref = indexed_tensor.find(nnz.get_coords());                        \
      if (ref != indexed_tensor.end()) {                                       \
        ref.value() OP nnz.get_data();                                         \
      } else {                                                                 \
        nonzeros.push_back(nnz);                                               \
      }                                                                        \
    }                                                                          \
    for (auto &entry : indexed_tensor) {                                       \
      nonzeros.push_back(NNZ<DT>(entry.second, entry.first));                  \
    }                                                                          \
  }
  DT operator[](CoOrdinate cord) {
    for (auto &nnz : nonzeros) {
      if (nnz.get_coords() == cord) {
        return nnz.get_data();
      }
    }
    return DT();
  }
  void sort_nnz(){
    std::sort(nonzeros.begin(), nonzeros.end(), [](NNZ<DT> &a, NNZ<DT> &b) {
      return a.get_coords() < b.get_coords();
    });
  }
  bool operator==(const FastccTensor<DT> &other) const{
      //EXPECTS SORTED TENSORS
    if (this->get_dimensionality() != other.get_dimensionality()) {
      return false;
    }
    if (this->get_size() != other.get_size()) {
      return false;
    }
    for (int iter = 0; iter < this->get_size(); iter++) {
      if (!(nnz_at(iter) == other.nnz_at(iter))) {
        return false;
      }
    }
    return true;
  }

};

template <class LEFT>
template <class RES, class RIGHT>
ListTensor<RES>
ListTensor<LEFT>::multiply_3d(ListTensor<RIGHT> &other, CoOrdinate left_batch,
                              CoOrdinate left_contr, CoOrdinate left_ex,
                              CoOrdinate right_batch, CoOrdinate right_contr,
                              CoOrdinate right_ex) {
  // always run 4D loop structure, if the coordinates are empty then the
  // iteration is a singleton.
  // for b
  //    for l
  //       for c
  //           for r
  BoundedCoordinate sample_batch =
      this->nonzeros[0].get_coords().gather(left_batch).get_bounded();
  BoundedCoordinate sample_rightex =
      other.nonzeros[0].get_coords().gather(right_ex).get_bounded();
  BoundedCoordinate sample_leftex =
      this->nonzeros[0].get_coords().gather(left_ex).get_bounded();
  uint64_t batch_max = sample_batch.get_linear_bound();
  if (batch_max == 1) {
    assert(left_batch.get_dimensionality() == 0);
    assert(right_batch.get_dimensionality() == 0);
  } else {
    assert(left_batch.get_dimensionality() > 0);
    assert(right_batch.get_dimensionality() == left_batch.get_dimensionality());
  }
  if (left_contr.get_dimensionality() != 0) {
    assert(this->get_nonzeros()[0]
               .get_coords()
               .gather(left_contr)
               .get_linearized_max() == other.get_nonzeros()[0]
                                            .get_coords()
                                            .gather(right_contr)
                                            .get_linearized_max());
  }
  InputTensorMap3D<LEFT> left_indexed =
      InputTensorMap3D<LEFT>(*this, left_batch, left_ex, left_contr, batch_max);
  InputTensorMap3D<RIGHT> right_indexed = InputTensorMap3D<RIGHT>(
      other, right_batch, right_contr, right_ex, batch_max);
  init_heaps(1);

  RES *workspace =
      (RES *)calloc(sample_rightex.get_linear_bound(), sizeof(RES));
  ListTensor<RES> result_tensor(sample_batch.get_dimensionality() +
                                    sample_leftex.get_dimensionality() +
                                    sample_rightex.get_dimensionality(),
                                0);

  for (uint64_t batch_iter = 0; batch_iter < batch_max; batch_iter++) {
    for (auto &left_slice_l :
         left_indexed.indexed_tensor[batch_iter]) { // left_slice_l is type of
                                                    // key value pair of hashmap
      for (auto &left_slice_c :
           left_slice_l.second) { // left_slice_c is type of pair of c and data
                                  // nnz (iterator of vector)
        auto right_iter_r =
            right_indexed.indexed_tensor[batch_iter].find(left_slice_c.first);
        if (right_iter_r == right_indexed.indexed_tensor[batch_iter].end()) {
          continue;
        }
        for (auto &right_nnz : right_iter_r->second) {
          auto ws_index = right_nnz.first == uint64_t(-1) ? 0 : right_nnz.first;
          workspace[ws_index] += left_slice_c.second * right_nnz.second;
        }
      }
      // delinearize b, l, r and put data.
      for (uint64_t ws_iter = 0; ws_iter < sample_rightex.get_linear_bound();
           ws_iter++) {
        if (workspace[ws_iter] != RES()) {
          // put data
          CompactCordinate res_cord =
              CompactCordinate(batch_iter, sample_batch, left_slice_l.first,
                               sample_leftex, ws_iter, sample_rightex);
          result_tensor.push_nnz(workspace[ws_iter], res_cord);
        }
      }
      memset(workspace, 0, sample_rightex.get_linear_bound() * sizeof(RES));
    }
  }
  return result_tensor;
}

template <class DT> FastccTensor<DT> CompactTensor<DT>::to_tensor() {
  FastccTensor<DT> result;
  for (int iter = 0; iter < num_nonzeros; iter++) {
    CompactNNZ<DT> *nnz = &nonzeros[iter];
    result.get_nonzeros().push_back(NNZ<DT>(
        nnz->get_data(), nnz->get_cord().as_coordinate(this->dimensionality)));
  }
  return result;
}
#endif
