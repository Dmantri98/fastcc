#ifndef CONTRACT_HPP
#define CONTRACT_HPP
#include "coordinate.hpp"
#include "taskflow.hpp"
#include "timer.hpp"
#include "types.hpp"
#include "index_tensors.hpp"
#include <algorithm>
#include <ankerl/unordered_dense.h>
#include <omp.h>
#include <atomic>
#include <chrono>
#include <forward_list>
#include <iostream>
#include <ranges>
#include <tsl/hopscotch_map.h>
#include <tsl/hopscotch_set.h>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

template <class DT> class Tensor {
private:
  std::vector<NNZ<DT>> nonzeros;
  int *shape;
  int dimensionality = 42;

public:
  using iterator = typename std::vector<NNZ<DT>>::iterator;
  using value_type = typename std::vector<NNZ<DT>>::value_type;
  iterator begin() { return nonzeros.begin(); }
  iterator end() { return nonzeros.end(); }
  Tensor(std::string fname, bool);
  double reduce() {
    double sum = 0;
    for (auto &nnz : nonzeros) {
      sum += nnz.get_data();
    }
    return sum;
  }
  void write(std::string fname);
  int get_dimensionality() {
    if (dimensionality == 42) {
      this->_infer_dimensionality();
    }
    return dimensionality;
  }
  // Constructor for a tensor of given shape and number of non-zeros, fills
  // with random values and indices
  Tensor(int size, int dimensionality, int *shape) {
    this->shape = shape;
    this->dimensionality = dimensionality;
    nonzeros.reserve(size);
    for (int i = 0; i < size; i++) {
      nonzeros.emplace_back(dimensionality, shape);
    }
  }
  void delete_old_values() {
    // TODO: might be a leak....but need to replace with smart pointers maybe.
    // if constexpr (std::is_class<DT>::value) {
    //   for (auto &nnz : nonzeros) {
    //     nnz.get_data().free();
    //   }
    // }
    nonzeros.clear();
  }
  // Make a tensor with just ones at given positions
  template <class It> Tensor(It begin, It end) {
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
  Tensor(SymbolicTensor &sym) {
    for (auto &cord : sym) {
      if constexpr (std::is_class<DT>::value) {
        nonzeros.emplace_back(DT(), cord);
      } else {
        nonzeros.emplace_back(0.0, cord);
      }
    }
    this->_infer_dimensionality();
    this->_infer_shape();
  }
  Tensor(int size = 0) { nonzeros.reserve(size); }
  std::vector<NNZ<DT>> &get_nonzeros() { return nonzeros; }
  int get_size() { return nonzeros.size(); }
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
  DT get_valat(CoOrdinate coords) {
    // TODO: merge this with the operator[]
    for (auto &nnz : nonzeros) {
      auto this_coords = nnz.get_coords();
      if (this_coords == coords) {
        return nnz.get_data();
      } else {
      }
    }
    std::cerr << "Error, trying to access a non-existent coordinate"
              << std::endl;
    exit(1);
  }

  template <class Right>
  std::pair<uint64_t, uint64_t> bound_output_nnz_inner_outer(Tensor<Right> &other,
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
  std::pair<uint64_t, uint64_t> bound_output_nnz_outer_outer(Tensor<Right> &other,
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
  fastcc_multiply(Tensor<RIGHT> &other, CoOrdinate left_contr,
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
    int num_workers = std::thread::hardware_concurrency() / 2;
    init_heaps(num_workers);
    tf::Taskflow taskflow;
    tf::Executor executor(num_workers);

    TileIndexedTensor<DT>* left_indexed = nullptr;
    TileIndexedTensor<DT>* right_indexed = nullptr;
    omp_set_nested(1);
#pragma omp parallel num_threads(2)
    {
        if(omp_get_thread_num() == 0){
            left_indexed = new TileIndexedTensor<DT>(*this, left_contr, tile_size);
        }
        else{
            right_indexed = new TileIndexedTensor<DT>(other, right_contr, tile_size);
        }

    }
    uint64_t left_inner_max = left_indexed->tile_size;
    uint64_t right_inner_max = right_indexed->tile_size;

    std::vector<TileAccumulatorDense<DT>> thread_local_accumulators;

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
                  myacc.update(co_ordinate, left_ev.second * right_ev.second);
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
    std::cout<<"Got "<<result_tensor.compute_nnz_count()<<" nonzeros"<<std::endl; //TODO remove before flight
    return result_tensor;
  }


  // Needs shape for left and right tensors
  // full outer multiplication
  template <class RIGHT>
  void microbench_outer_outer(Tensor<RIGHT> &other,
                                          CoOrdinate left_contr,
                                          CoOrdinate right_contr) {
      std::cout<<"microbench outer outer"<<std::endl;
    std::chrono::high_resolution_clock::time_point start, end;
    start = std::chrono::high_resolution_clock::now();
    SmallIndexedTensor<DT> left_indexed =
        SmallIndexedTensor<DT>(*this, left_contr);
    uint64_t left_inner_max = left_indexed.get_linearization_bound();
    SmallIndexedTensor<RIGHT> right_indexed =
        SmallIndexedTensor<RIGHT>(other, right_contr);
    uint64_t right_inner_max = right_indexed.get_linearization_bound();

    DT *accumulator =
        (DT *)malloc((left_inner_max + 1) * (right_inner_max + 1) * sizeof(DT));
    std::fill(accumulator,
              accumulator + (left_inner_max + 1) * (right_inner_max + 1), DT());
    if (accumulator == nullptr) {
      std::cerr << "Failed to allocate memory for accumulator" << std::endl;
      exit(1);
    } else {
      std::cout << "Allocated " << (left_inner_max + 1) * (right_inner_max + 1)
                << " elts for accumulator" << std::endl;
    }
    end = std::chrono::high_resolution_clock::now();
    double time_taken =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count();
    std::cout << "Time taken to index: " << time_taken << std::endl;
    uint64_t body_count = 0;
    start = std::chrono::high_resolution_clock::now();

    for (auto &left_entry : left_indexed.indexed_tensor) {
      auto right_entry = right_indexed.indexed_tensor.find(left_entry.first);
      if (right_entry != right_indexed.indexed_tensor.end()) {
        for (auto &left_ev :
             left_entry.second) { // loop over (e_l, nnz_l): external
                                  // left, nnz at that external left.
          for (auto &right_ev : right_entry->second) {
              body_count++;
          }
        }
      }
    }
    end = std::chrono::high_resolution_clock::now();
    time_taken =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count();
    std::cout << "Time taken to contract: " << time_taken << std::endl;
    std::cout<<"body was hit "<<body_count<<" times"<<std::endl;
    return;
  }

  template <class RIGHT>
  void microbench_tile2d(Tensor<RIGHT> &other, CoOrdinate left_contr,
                         CoOrdinate right_contr, int tile_size = 100) {
    // for l_T
    //   for r_T
    //      for c
    //         for T_r
    //             for T_l
      std::cout<<"microbench tile2d outer, tile size is "<<tile_size<<std::endl;

    std::chrono::high_resolution_clock::time_point start, end;
    start = std::chrono::high_resolution_clock::now();

    TileIndexedTensor<DT> left_indexed =
        TileIndexedTensor<DT>(*this, left_contr, tile_size);
    uint64_t left_inner_max = left_indexed.tile_size;
    TileIndexedTensor<RIGHT> right_indexed =
        TileIndexedTensor<RIGHT>(other, right_contr, left_indexed.tile_size);
    uint64_t right_inner_max = right_indexed.tile_size;

    end = std::chrono::high_resolution_clock::now();
    double time_taken =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count();
    std::cout << "Time taken to index: " << time_taken << std::endl;
    start = std::chrono::high_resolution_clock::now();

    uint64_t body_count = 0;
#pragma omp parallel for num_threads(8)
    for (auto left_tile = left_indexed.indexed_tensor.begin(); left_tile != left_indexed.indexed_tensor.end(); left_tile++) {
#pragma omp parallel for num_threads(8)
      for (auto right_tile = right_indexed.indexed_tensor.begin(); right_tile != right_indexed.indexed_tensor.end(); right_tile++) {

        for (const auto &left_entry : left_tile->second) {
          auto right_entry = right_tile->second.find(left_entry.first);
          if (right_entry != right_tile->second.end()) {
            for (auto &left_ev :
                 left_entry.second) { // loop over (e_l, nnz_l): external
                                      // left, nnz at that external left.
              for (auto &right_ev : right_entry->second) {
                int co_ordinate =
                    left_ev.first * right_inner_max + right_ev.first;
                body_count++;
              }
            }
          }
        }
      }
    }
    end = std::chrono::high_resolution_clock::now();
    time_taken =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count();
    std::cout << "Time taken to contract: " << time_taken << std::endl;
    std::cout << "body was hit " << body_count << " times" << std::endl;
  }

template <class RES, class RIGHT>
  ListTensor<RES>
  tile2d_outer_multiply(Tensor<RIGHT> &other, CoOrdinate left_contr,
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


  // This version has no batch indices
  template <class RES, class RIGHT>
  CompactTensor<RES>
  inner_outer_multiply(Tensor<RIGHT> &other, CoOrdinate left_contr,
                       CoOrdinate right_contr) {
    // for l
    //    for coiter
    //       for r

    std::chrono::high_resolution_clock::time_point start, end;
    start = std::chrono::high_resolution_clock::now();
    // Make a vector with 0 to dimensionality - 1.
    std::vector<int> all_indices = std::vector<int>(this->get_dimensionality());
    std::iota(all_indices.begin(), all_indices.end(), 0);
    CoOrdinate left_external = CoOrdinate(all_indices).remove(left_contr);
    SmallIndexedTensor<DT> left_indexed =
        SmallIndexedTensor<DT>(*this, left_external);

    SmallIndexedTensor<RIGHT> right_indexed =
        SmallIndexedTensor<RIGHT>(other, right_contr);
    BoundedCoordinate sample_left = this->nonzeros[0]
                                        .get_coords()
                                        .remove(left_contr)
                                        .get_bounded(this->get_shape_ref());
    BoundedCoordinate sample_right = other.nonzeros[0]
                                         .get_coords()
                                         .remove(right_contr)
                                         .get_bounded(other.get_shape_ref());
    end = std::chrono::high_resolution_clock::now();
    double time_taken =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count();
    std::cout << "Time taken to index: " << time_taken << std::endl;

    start = std::chrono::high_resolution_clock::now();
    OutputTensorHashMap2D<RES> result;
    for (auto &left_slice : left_indexed) {
      result.add_row(left_slice.first);
      for (auto left_nnz : left_slice.second) {
        auto right_slice = right_indexed.indexed_tensor.find(left_nnz.first);
        if (right_slice != right_indexed.indexed_tensor.end()) {
          // There is atleast one nnz matching
          for (auto &right_nnz : right_slice->second) {
            DT left_val = left_nnz.second;
            RIGHT right_val = right_nnz.second;
            RES outp;
            if constexpr (std::is_same<DT, densevec>() &&
                          std::is_same<RIGHT, densevec>() &&
                          std::is_same<RES, densemat>()) {
              outp = left_val.densevec::outer(right_val);
            } else if constexpr (std::is_same<DT, densemat>() &&
                                 std::is_same<RIGHT, densemat>() &&
                                 std::is_same<RES, double>()) {
              outp = left_val.mult_reduce(right_val);

            } else {
              outp = left_val * right_val;
            }
            result.update_last_row(right_nnz.first, outp);
          }
        }
      }
    }
    end = std::chrono::high_resolution_clock::now();
    time_taken =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count();
    std::cout << "Time taken to contract: " << time_taken << std::endl;
    std::cout << "Got " << result.get_nnz_count() << " nonzeros" << std::endl;
    start = std::chrono::high_resolution_clock::now();

    CompactTensor<RES> result_tensor =
        result.drain(sample_left, sample_right);
    end = std::chrono::high_resolution_clock::now();
    time_taken =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count();
    std::cout << "Time taken to writeback: " << time_taken << std::endl;
    std::cout << "Got " << result_tensor.get_nnz_count() << " nonzeros"
              << std::endl;

    return result_tensor;
  }


  // TODO redo this to give list tensor, just kill compact tensor.
  template <class RES, class RIGHT>
  CompactTensor<RES>
  parallel_inner_outer_multiply(Tensor<RIGHT> &other, CoOrdinate left_contr,
                                CoOrdinate left_batch, CoOrdinate right_contr,
                                CoOrdinate right_batch) {
    // for l
    //    for coiter
    //       for r

    std::chrono::high_resolution_clock::time_point start, end;
    start = std::chrono::high_resolution_clock::now();
    CoOrdinate left_coiteration = CoOrdinate(left_batch, left_contr);
    // Make a vector with 0 to dimensionality - 1.
    std::vector<int> all_indices = std::vector<int>(this->get_dimensionality());
    std::iota(all_indices.begin(), all_indices.end(), 0);
    CoOrdinate left_external = CoOrdinate(all_indices).remove(left_coiteration);
    IndexedTensor<DT> left_indexed = IndexedTensor<DT>(*this, left_external);
    std::vector<int> batch_pos_afterhash(left_batch.get_dimensionality());
    std::iota(batch_pos_afterhash.begin(), batch_pos_afterhash.end(), 0);
    BoundedPosition batchpos = BoundedPosition(batch_pos_afterhash);

    CoOrdinate right_coiteration = CoOrdinate(right_batch, right_contr);
    IndexedTensor<RIGHT> right_indexed =
        IndexedTensor<RIGHT>(other, right_coiteration);
    end = std::chrono::high_resolution_clock::now();
    double time_taken =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count();
    std::cout << "Time taken to index: " << time_taken << std::endl;

    tf::Executor exec;
    tf::Taskflow taskflow;
    std::forward_list<OutputTensorHashMap3D<RES>> task_local_results;
    start = std::chrono::high_resolution_clock::now();
    for (auto &left_slice : left_indexed) {
      // OutputTensorHashMap<RES> result;
      task_local_results.push_front(OutputTensorHashMap3D<RES>());
      OutputTensorHashMap3D<RES> &result = task_local_results.front();
      taskflow.emplace([&]() {
        const BoundedCoordinate &left_ext_cordinate = left_slice.first;
        result.add_row(left_ext_cordinate);
        for (auto left_nnz : left_slice.second) {
          BoundedCoordinate batch_coord = left_nnz.first.gather(batchpos);
          result.move_sliceptr(left_ext_cordinate, batch_coord);
          auto right_slice = right_indexed.indexed_tensor.find(left_nnz.first);
          if (right_slice != right_indexed.indexed_tensor.end()) {
            // There is atleast one nnz matching
            for (auto &right_nnz : right_slice->second) {
              const BoundedCoordinate &right_ext_cordinate = right_nnz.first;
              DT left_val = left_nnz.second;
              RIGHT right_val = right_nnz.second;
              RES outp;
              if constexpr (std::is_same<DT, densevec>() &&
                            std::is_same<RIGHT, densevec>() &&
                            std::is_same<RES, densemat>()) {
                outp = left_val.densevec::outer(right_val);
              } else if constexpr (std::is_same<DT, densemat>() &&
                                   std::is_same<RIGHT, densemat>() &&
                                   std::is_same<RES, double>()) {
                outp = left_val.mult_reduce(right_val);

              } else {
                outp = left_val * right_val;
              }
              result.update_last_row(right_ext_cordinate, outp);
            }
          }
        }
      });
    }
    exec.run(taskflow).wait();

    end = std::chrono::high_resolution_clock::now();
    time_taken =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count();
    std::cout << "Time taken to contract: " << time_taken << std::endl;

    BoundedCoordinate sample_batch =
        left_indexed.begin()->second.begin()->first.gather(batchpos);
    BoundedCoordinate sample_left = left_indexed.begin()->first;
    BoundedCoordinate sample_right =
        right_indexed.begin()->second.begin()->first;
    int total_nnz = 0;
    for (auto &res : task_local_results) {
      total_nnz += res.get_nnz_count();
    }
    std::cout << "Got " << total_nnz << " nonzeros" << std::endl;
    start = std::chrono::high_resolution_clock::now();
    CompactTensor<RES> result_tensor(total_nnz,
                                     sample_batch.get_dimensionality() +
                                         sample_left.get_dimensionality() +
                                         sample_right.get_dimensionality());
    int pos = 0;
    tf::Executor exec2;
    tf::Taskflow taskflow2;
    for (auto &res : task_local_results) {
      CompactTensor<RES> this_res =
          result_tensor.cut_at(pos, res.get_nnz_count());
      taskflow.emplace([res, this_res, &sample_batch, &sample_left,
                        &sample_right]() mutable {
        res.drain_into(this_res, sample_batch, sample_left, sample_right);
      });
      pos += res.get_nnz_count();
    }
    assert(pos == total_nnz);
    exec2.run(taskflow2).wait();
    end = std::chrono::high_resolution_clock::now();
    time_taken =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count();
    std::cout << "Time taken to writeback: " << time_taken << std::endl;

    return result_tensor;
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
};

template <class DT> Tensor<DT> CompactTensor<DT>::to_tensor() {
  Tensor<DT> result;
  for (int iter = 0; iter < num_nonzeros; iter++) {
    CompactNNZ<DT> *nnz = &nonzeros[iter];
    result.get_nonzeros().push_back(NNZ<DT>(
        nnz->get_data(), nnz->get_cord().as_coordinate(this->dimensionality)));
  }
  return result;
}
#endif
