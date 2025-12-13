#ifndef CONTRACT_HPP
#define CONTRACT_HPP
#include "coordinate.hpp"
#include "taskflow/taskflow/taskflow.hpp"
#include "timer.hpp"
#include "types.hpp"
#include "index_tensors.hpp"
#include <algorithm>
#include <execution>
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
  using nnz_type = CompactNNZ<DT>;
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
  void destroy(){
      auto myvec = std::vector<NNZ<DT>>({});
      this->nonzeros.swap(myvec);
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
  std::vector<int> get_shape(){
    if (dimensionality == 42) {
      this->_infer_dimensionality();
      this->_infer_shape();
    }
    std::vector<int> shape_vec(shape, shape + dimensionality);
    return shape_vec;
  }
  std::vector<int> get_shape() const{
    std::vector<int> shape_vec(shape, shape + dimensionality);
    return shape_vec;
  }

  void mark_shape(std::vector<int> const& some_shape){
      for (auto &nnz : nonzeros) {
        nnz.get_coords().set_shape(some_shape);
      }
      this->shape = new int[some_shape.size()];
      this->dimensionality = some_shape.size();
      memcpy(this->shape, some_shape.data(), some_shape.size() * sizeof(int));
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

  FastccTensor<DT> coarsen(int factor = 2){
      // iterate over non-zeros, divide each coordinate by factor of factor, and sum duplicates
      // return a new FastccTensor
      // if factor doesn't divide the co-ordinate, round up
      //
      // e.g. if factor = 2, and coordinate is 3, new coordinate is 2
      this->_infer_dimensionality();
      this->_infer_shape();
      this->sort_nnz();
      FastccTensor<DT> result;
      CoOrdinate prev_coord = CoOrdinate(std::vector<int>(this->get_dimensionality(), -1));
      for(auto &nnz : this->nonzeros){
          CoOrdinate new_coord = nnz.get_coords().coarsen(factor);
          if(new_coord == prev_coord){
              continue;
          }
          else{
              result.nonzeros.push_back(NNZ<DT>(nnz.get_data(), new_coord));
              prev_coord = new_coord;
          }
      }
      return result;
  }

  uint64_t get_max_fibre_size(int dimension) {
    this->_infer_dimensionality();
    this->_infer_shape();
    std::unordered_map<uint64_t, uint64_t> fibre_sizes;
    for (auto &nnz : nonzeros) {
      uint64_t fibre_index = nnz.get_coords().get_index(dimension);
      auto it = fibre_sizes.find(fibre_index);
      if (it != fibre_sizes.end()) {
        it->second += 1;
      } else {
        fibre_sizes[fibre_index] = 1;
      }
    }
    uint64_t max_size = 0;
    for (auto &entry : fibre_sizes) {
      if (entry.second > max_size) {
        max_size = entry.second;
      }
    }
    return max_size;
  }

template <class RES, class RIGHT>
  ListTensor<RES>
  fastcc_multiply(FastccTensor<RIGHT> &other, CoOrdinate left_contr,
                                 CoOrdinate right_contr, int tile_size = 256) {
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

    std::vector<TileAccumulatorDense<RES>> thread_local_accumulators; //TODO change to RES

    ListTensor<RES>* thread_local_results = (ListTensor<RES>*) malloc(num_workers * sizeof(ListTensor<RES>));
    for (int _iter = 0; _iter < num_workers; _iter++) {
      thread_local_accumulators.push_back(
          TileAccumulatorDense<DT>(left_inner_max, right_inner_max));
      thread_local_results[_iter] = ListTensor<RES>(result_dimensionality);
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

  operator ListTensor<DT>() {
      this->_infer_dimensionality();
      this->_infer_shape();
    ListTensor<DT> result(dimensionality);
    for (auto &nnz : nonzeros) {
      result.push_nnz(nnz);
    }
    result.set_shape(this->get_shape_ref());
    return result;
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
    } else if(left_batch.get_dimensionality() > 0) {
      assert(right_contr.get_dimensionality() == 0);
      ListTensor<DT> left = ListTensor<DT>(*this);
      ListTensor<RIGHT> right = ListTensor<RIGHT>(other);
      if (this->get_size() >= other.get_size()) {
        // index right
        return left.template outer_product<RES>(
            right, BoundedPosition(left_batch), BoundedPosition(left_ex),
            BoundedPosition(right_batch), BoundedPosition(right_ex));
      } else {
        return right.template outer_product<RES>(
            left, BoundedPosition(right_batch), BoundedPosition(right_ex),
            BoundedPosition(left_batch), BoundedPosition(left_ex));
      }
     }
    InputTensorMap3D<DT> left_indexed =
        InputTensorMap3D<DT>(*this, left_batch, left_ex, left_contr, batch_max);
    InputTensorMap3D<RIGHT> right_indexed = InputTensorMap3D<RIGHT>(
        other, right_batch, right_contr, right_ex, batch_max);

    RES *workspace =
        (RES *)calloc(sample_rightex.get_linear_bound(), sizeof(RES));
    ListTensor<RES> result_tensor(sample_batch.get_dimensionality() +
                                      sample_leftex.get_dimensionality() +
                                      sample_rightex.get_dimensionality());

    for (uint64_t batch_iter = 0; batch_iter < batch_max; batch_iter++) {
      // TODO check for right_indexed[batch_iter] == empty
      for (auto &left_slice_l :
           left_indexed
               .indexed_tensor[batch_iter]) { // left_slice_l is type of key
                                              // value pair of hashmap
        for (auto &left_slice_c :
             left_slice_l.second) { // left_slice_c is type of pair of c and
                                    // data nnz (iterator of vector)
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
            result_tensor.push_nnz(workspace[ws_iter], batch_iter, sample_batch, left_slice_l.first,
                                   sample_leftex, ws_iter, sample_rightex);
          }
        }
        memset(workspace, 0, sample_rightex.get_linear_bound() * sizeof(RES));
      }
    }
    free(workspace);
    left_indexed.destroy();
    right_indexed.destroy();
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

    RES** workspaces = (RES**)malloc(num_workers * sizeof(RES*));
    ListTensor<RES>* result_tensors = (ListTensor<RES>*)malloc(num_workers * sizeof(ListTensor<RES>));
    for (int _titer = 0; _titer < num_workers; _titer++) {
      workspaces[_titer] =
          (RES *)calloc(sample_rightex.get_linear_bound(), sizeof(RES));
      result_tensors[_titer] =
          ListTensor<RES>(sample_batch.get_dimensionality() +
                              sample_leftex.get_dimensionality() +
                              sample_rightex.get_dimensionality());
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
              result_tensors[my_id].push_nnz(workspaces[my_id][ws_iter],
                                      batch_iter, sample_batch, left_slice_l.first,
                                      sample_leftex, ws_iter, sample_rightex);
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
    std::sort(std::execution::par_unseq, nonzeros.begin(), nonzeros.end(), [](NNZ<DT> const &a, NNZ<DT> const &b) {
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
    if(this->get_shape() != other.get_shape()){
        std::cout<<"Comparing permuted shapes, left shape: ";
        for(auto dim : this->get_shape()){
            std::cout<<dim<<" ";
        }
        std::cout<<", right shape: ";
        for(auto dim : other.get_shape()){
            std::cout<<dim<<" ";
        }
        std::cout<<std::endl;
        std::vector<int> left_coord, right_coord;
        for(int i = 0; i < this->get_shape().size(); i++){
            left_coord.push_back(i);
            std::vector<int> other_shape = other.get_shape();
            int other_index = std::find(other_shape.begin(), other_shape.end(), this->get_shape()[i]) - other_shape.begin();
            right_coord.push_back(other_index);
        }
        FastccTensor<DT> left = FastccTensor<DT>(*this);
        FastccTensor<DT> right = FastccTensor<DT>(other);
        IndexedTensor<DT> left_indexed = IndexedTensor<DT>(left, CoOrdinate(left_coord));
        IndexedTensor<DT> right_indexed = IndexedTensor<DT>(right, CoOrdinate(right_coord));
        return left_indexed == right_indexed;
    }
    for (int iter = 0; iter < this->get_size(); iter++) {
     
      if (!(nnz_at(iter) == other.nnz_at(iter))) {
          std::cout<<"Failed equality of fastcc tenosrs at index "<<iter <<" out of "<<this->get_size()<<std::endl;
        return false;
      }
    }
    return true;
  }

};

template <class LEFT>
template <class RES, class RIGHT>
ListTensor<RES>
ListTensor<LEFT>::multiply_3d(ListTensor<RIGHT> &other, BoundedPosition left_batch,
                              BoundedPosition left_contr, BoundedPosition left_ex,
                              BoundedPosition right_batch, BoundedPosition right_contr,
                              BoundedPosition right_ex) {
  // always run 4D loop structure, if the coordinates are empty then the
  // iteration is a singleton.
  // for b
  //    for l
  //       for c
  //           for r

    BoundedCoordinate this_sample_cord = this->get_cord_at(0).get_bounded(this->get_shape());
    BoundedCoordinate other_sample_cord = other.get_cord_at(0).get_bounded(other.get_shape());
  BoundedCoordinate sample_batch = this_sample_cord.gather(left_batch);
  BoundedCoordinate sample_rightex = other_sample_cord.gather(right_ex);
  BoundedCoordinate sample_leftex = this_sample_cord.gather(left_ex);
  uint64_t batch_max = sample_batch.get_linear_bound();
  if (batch_max == 1) {
    assert(left_batch.get_dimensionality() == 0);
    assert(right_batch.get_dimensionality() == 0);
  } else {
    assert(left_batch.get_dimensionality() > 0);
    assert(right_batch.get_dimensionality() == left_batch.get_dimensionality());
  }
  if (left_contr.get_dimensionality() != 0) {
      if(this->get_cord_at(0)
                .get_bounded(this->get_shape())
               .gather(left_contr)
               .get_linear_bound() != other.get_cord_at(0)
                                            .get_bounded(other.get_shape())
                                            .gather(right_contr)
                                            .get_linear_bound()){
          std::cout<<"Contraction dimension mismatch in multiply_3d: left side has size "
                   <<this->get_cord_at(0)
                .get_bounded(this->get_shape())
               .gather(left_contr)
               .get_linear_bound()
                   <<", right side has size "
                   <<other.get_cord_at(0)
                                            .get_bounded(other.get_shape())
                                            .gather(right_contr)
                                            .get_linear_bound()
                   <<std::endl;

      }
    assert(this->get_cord_at(0)
                .get_bounded(this->get_shape())
               .gather(left_contr)
               .get_linear_bound() == other.get_cord_at(0)
                                            .get_bounded(other.get_shape())
                                            .gather(right_contr)
                                            .get_linear_bound());
  } else if(left_batch.get_dimensionality() > 0) {
    assert(right_contr.get_dimensionality() == 0);
    return this->outer_product<RES>(other, left_batch, left_ex, right_batch,
                                    right_ex);
  }
  return this->multiply_3d_tiled<RES>(other, left_batch, left_contr, left_ex, right_batch, right_contr, right_ex, 2048);
  InputTensorMap3D<LEFT> left_indexed =
      InputTensorMap3D<LEFT>(*this, left_batch, left_ex, left_contr, batch_max);
  InputTensorMap3D<RIGHT> right_indexed = InputTensorMap3D<RIGHT>(
      other, right_batch, right_contr, right_ex, batch_max);

  RES *workspace =
      (RES *)calloc(sample_rightex.get_linear_bound(), sizeof(RES));
  ListTensor<RES> result_tensor(sample_batch.get_dimensionality() +
                                    sample_leftex.get_dimensionality() +
                                    sample_rightex.get_dimensionality());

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
          result_tensor.push_nnz(workspace[ws_iter], batch_iter, sample_batch, left_slice_l.first,
                                 sample_leftex, ws_iter, sample_rightex);
        }
      }
      memset(workspace, 0, sample_rightex.get_linear_bound() * sizeof(RES));
    }
  }
  free(workspace);
  left_indexed.destroy();
  right_indexed.destroy();
  int* res_shape = new int[result_tensor.get_dimensionality()];
  BoundedCoordinate res_coord = BoundedCoordinate(sample_batch, sample_leftex, sample_rightex);
  res_coord.get_shape(res_shape);
  result_tensor.set_shape(res_shape);
  return result_tensor;
}

template <class RES>
template <class LEFT, class RIGHT>
void TileIndexedTensor<RES>::einsum_mac(TileIndexedTensor<LEFT> &left, TileIndexedTensor<RIGHT> &right, BoundedPosition left_batch,
                                        BoundedPosition left_contr, BoundedPosition result_index_coords, int result_tile_size) {
  assert(left.get_shape().size() > 0);
  assert(right.get_shape().size() > 0);
  int num_workers = std::thread::hardware_concurrency() / 2;
  TileAccumulator<RES> my_accumulator(left.tile_size, right.tile_size);
  //std::cout<<"Starting einsum mac with "<<left.num_tiles()<<" left tiles and "<<right.num_tiles()<<" right tiles."<<std::endl;
  //std::cout<<"Left tile size: "<<left.tile_size<<", right tile size: "<<right.tile_size<<std::endl;
  int result_dimensionality = left.get_removed_shape().size() + right.get_removed_shape().size() + left_batch.get_dimensionality();
  std::vector<int> zeros_like(left_batch.get_dimensionality(), 0);
  std::vector<int> left_batch_shape = left.gather_from_shape(left_batch);
  BoundedCoordinate sample_left_batch = BoundedCoordinate(zeros_like.data(), left_batch_shape.data(), left_batch.get_dimensionality());
  zeros_like = std::vector<int>(left.get_removed_shape().size(), 0);
  std::vector<int> left_external_shape = left.get_removed_shape();
  BoundedCoordinate sample_left_external = BoundedCoordinate(zeros_like.data(), left_external_shape.data(), left_external_shape.size());
  std::vector<int> left_bc_shape = left.indexed_shape;
  assert(left_bc_shape.size() == left_batch.get_dimensionality() + left_contr.get_dimensionality());
  std::vector<int> right_bc_shape = right.indexed_shape;
  if (left_bc_shape != right_bc_shape) {
    std::cout << "Error: left and right bounded coordinate shapes do not match in einsum_mac. Left bc shape : ";
    for (auto l : left_bc_shape) {
        std::cout << l << " ";
    }
    std::cout << std::endl;
    std::cout<<" Right shape is :";
    for( auto r : right_bc_shape){
        std::cout << r << " ";
    }
    std::cout<<std::endl;
  }
  assert(left_bc_shape == right_bc_shape);
  zeros_like = std::vector<int>(left.indexed_shape.size(), 0);
  BoundedCoordinate sample_left_bc = BoundedCoordinate(zeros_like.data(), left_bc_shape.data(), left_bc_shape.size());
  //std::cout<<"sample_left_bc "<<sample_left_bc.to_string()<<std::endl;
  std::vector<int> right_external_shape = right.get_removed_shape();
  zeros_like = std::vector<int>(right_external_shape.size(), 0);
  BoundedCoordinate sample_right_external = BoundedCoordinate(zeros_like.data(), right_external_shape.data(), right_external_shape.size());
std::vector<int> batch_within_bc_dims;
  for(int i = 0; i < left_batch.get_dimensionality(); i++){
      batch_within_bc_dims.push_back(i);
  }
  BoundedPosition left_batch_within_bc = BoundedPosition(batch_within_bc_dims.begin(), batch_within_bc_dims.end());
  assert(sample_right_external.get_dimensionality() == right.get_removed_shape().size());
  this->tile_size = result_tile_size;
  for (int i = 0; i < left.num_tiles(); i++) {
    for (int j = 0; j < right.num_tiles(); j++) {
      auto &left_tile = left.indexed_tensor[i];
      auto &right_tile = right.indexed_tensor[j];
        my_accumulator.reset_accumulator(i, j);
        uint64_t running_batch = uint64_t(-1);
        auto left_tile_begin = left_tile.begin();
        auto left_tile_end = left_tile.end();

        for (auto left_entry : left_tile) {
          auto right_entry = right_tile.find(left_entry.first);
          if (right_entry != right_tile.end()) {
            uint64_t batch_index = BoundedCoordinate(left_entry.first, sample_left_bc).gather_linearize(left_batch_within_bc);
            if (batch_index != running_batch) {
              if (running_batch != uint64_t(-1)) {
                my_accumulator.drain_into(*this, running_batch, sample_left_batch, sample_left_external, sample_right_external, result_index_coords);
              }
              running_batch = batch_index;
            }
            for (auto &left_ev : left_entry.second) {
              for (auto &right_ev : right_entry->second) {
                uint64_t co_ordinate = left_ev.first * right.tile_size + right_ev.first;
                my_accumulator.update(co_ordinate, left_ev.second * right_ev.second);
              }
            }
          }
        }
        if (running_batch != uint64_t(-1))
          my_accumulator.drain_into(*this, running_batch, sample_left_batch, sample_left_external, sample_right_external, result_index_coords);
    }
  }
  my_accumulator.destroy();
  std::vector<int> res_shape_vec;
  res_shape_vec.insert(res_shape_vec.end(), left_batch_shape.begin(), left_batch_shape.end());
  res_shape_vec.insert(res_shape_vec.end(), left_external_shape.begin(), left_external_shape.end());
  res_shape_vec.insert(res_shape_vec.end(), right_external_shape.begin(), right_external_shape.end());
  this->set_shape(res_shape_vec);
}

template <class LEFT>
template <class RES, class RIGHT>
ListTensor<RES> ListTensor<LEFT>::multiply_3d_tiled(ListTensor<RIGHT> &other, BoundedPosition left_batch, BoundedPosition left_contr,
                                                    BoundedPosition left_ex, BoundedPosition right_batch, BoundedPosition right_contr,
                                                    BoundedPosition right_ex, int tile_size) {

  if (tile_size & (tile_size - 1) != 0) {
    std::cerr << "Error: tile size must be power of 2" << std::endl;
    exit(1);
  }
  if (left_batch.get_dimensionality() != right_batch.get_dimensionality()) {
    std::cerr << "Error: batch dimensionality mismatch in tiled multiply 3d" << std::endl;
    exit(1);
  }
  if (left_batch.get_dimensionality() == 0) {
    return this->fastcc_multiply<RES>(other, left_contr, right_contr, tile_size);
  }
  BoundedPosition left_bc = BoundedPosition(left_batch, left_contr);
  BoundedPosition right_bc = BoundedPosition(right_batch, right_contr);
  BoundedCoordinate sample_left_external = this->get_cord_at(0).get_bounded(this->get_shape()).remove(left_bc);
  BoundedCoordinate sample_right_external = other.get_cord_at(0).get_bounded(other.get_shape()).remove(right_bc);
  TileIndexedTensor<LEFT> *left_indexed = nullptr;
  TileIndexedTensor<RIGHT> *right_indexed = nullptr;
  int left_tile_size = tile_size, right_tile_size = tile_size;
  //if (sample_left_external.get_dimensionality() == 0) {
  //  left_tile_size = 1;
  //  right_tile_size = tile_size * tile_size;
  //} else if (sample_right_external.get_dimensionality() == 0) {
  //  right_tile_size = 1;
  //  left_tile_size = tile_size * tile_size;
  //}
  left_indexed = new TileIndexedTensor<LEFT>(*this, left_bc, left_tile_size);
  assert(left_indexed->compute_nnz_count() == this->compute_nnz_count());
  left_indexed->sort_keys();
  
  right_indexed = new TileIndexedTensor<RIGHT>(other, right_bc, right_tile_size);
  assert(right_indexed->compute_nnz_count() == other.compute_nnz_count());
  return left_indexed->template einsum_generic<RES, RIGHT>(*right_indexed, left_batch, left_contr);
  //ListTensor<RES> result_tensor = left_indexed->template einsum_generic<RES, RIGHT>(*right_indexed, left_batch, left_contr);
  //left_indexed->destroy();
  //right_indexed->destroy();
  //return result_tensor;
}


template <class LEFT>
template <class RES, class RIGHT>
ListTensor<RES> TileIndexedTensor<LEFT>::einsum_generic(TileIndexedTensor<RIGHT> &other, BoundedPosition left_batch, BoundedPosition left_contr) {
    assert(this->get_shape().size() > 0);
    assert(other.get_shape().size() > 0);
  int num_workers = std::thread::hardware_concurrency() / 2;
  //int num_workers = 1;
  std::vector<TileAccumulator<RES>> thread_local_accumulators;
  std::vector<ListTensor<RES>> thread_local_results;
  int result_dimensionality = this->get_removed_shape().size() + other.get_removed_shape().size() + left_batch.get_dimensionality();
  for (int thread_id = 0; thread_id < num_workers; thread_id++) {
    thread_local_accumulators.push_back(TileAccumulator<RES>(this->tile_size, other.tile_size));
    thread_local_results.push_back(ListTensor<RES>(result_dimensionality));
  }
  //TileAccumulator<RES> myacc(this->tile_size, other.tile_size);
  //ListTensor<RES> result_tensor(result_dimensionality);
  std::vector<int> zeros_like(left_batch.get_dimensionality(), 0);
  std::vector<int> left_batch_shape = this->gather_from_shape(left_batch);
  BoundedCoordinate sample_left_batch = BoundedCoordinate(zeros_like.data(), left_batch_shape.data(), left_batch.get_dimensionality());
  zeros_like = std::vector<int>(this->get_removed_shape().size(), 0);
  std::vector<int> left_external_shape = this->get_removed_shape();
  BoundedCoordinate sample_left_external = BoundedCoordinate(zeros_like.data(), left_external_shape.data(), left_external_shape.size());
  std::vector<int> left_bc_shape = this->indexed_shape;
  zeros_like = std::vector<int>(this->indexed_shape.size(), 0);
  BoundedCoordinate sample_left_bc = BoundedCoordinate(zeros_like.data(), left_bc_shape.data(), left_bc_shape.size());
  std::vector<int> right_bc_shape = other.indexed_shape;
  if (left_bc_shape != right_bc_shape) {
    std::cout << "Error: left and right bounded coordinate shapes do not match in einsum_generic. Left bc shape : ";
    for (auto l : left_bc_shape) {
        std::cout << l << " ";
    }
    std::cout << std::endl;
    std::cout<<" Right shape is :";
    for( auto r : right_bc_shape){
        std::cout << r << " ";
    }
    std::cout<<std::endl;
  }
  assert(left_bc_shape == right_bc_shape);
  std::vector<int> right_external_shape = other.get_removed_shape();
  zeros_like = std::vector<int>(right_external_shape.size(), 0);
  BoundedCoordinate sample_right_external = BoundedCoordinate(zeros_like.data(), right_external_shape.data(), right_external_shape.size());
  //std::cout<<"sample left batch "<<sample_left_batch.to_string()<<std::endl;
  //std::cout<<"sample left external "<<sample_left_external.to_string()<<std::endl;
  //std::cout<<"sample right external "<<sample_right_external.to_string()<<std::endl;
  //std::cout<<"sample left bc "<<sample_left_bc.to_string()<<std::endl;
  uint64_t batch_span = sample_left_batch.get_linear_bound();
  //std::cout<<"Max possible batch val: "<<batch_span<<std::endl;
  std::vector<int> batch_within_bc_dims;
  for(int i = 0; i < left_batch.get_dimensionality(); i++){
      batch_within_bc_dims.push_back(i);
  }
  BoundedPosition left_batch_within_bc = BoundedPosition(batch_within_bc_dims.begin(), batch_within_bc_dims.end());
  //std::cout<<"Left tile size: "<<this->tile_size<<", right tile size: "<<other.tile_size<<std::endl;
  
  tf::Taskflow taskflow;
  tf::Executor executor(num_workers);
  for (int i = 0; i < this->num_tiles(); i++) {
    for (int j = 0; j < other.num_tiles(); j++) {
      auto &left_tile = this->indexed_tensor[i];
      auto &right_tile = other.indexed_tensor[j];
      taskflow.emplace([&, i, j]() mutable {
        int my_id = executor.this_worker_id();
        thread_local_accumulators[my_id].reset_accumulator(i, j);
        auto &myacc = thread_local_accumulators[my_id];
        auto &result_tensor = thread_local_results[my_id];
        //myacc.reset_accumulator(i, j);
        uint64_t running_batch = uint64_t(-1);
        for (auto left_entry : left_tile) {
          auto right_entry = right_tile.find(left_entry.first);
          if (right_entry != right_tile.end()) {
            uint64_t batch_index = BoundedCoordinate(left_entry.first, sample_left_bc).gather_linearize(left_batch_within_bc);
            //if(batch_index >= batch_span){
            //    std::cout<<"Error: batch index "<<batch_index<<" exceeds max possible batch value "<<batch_span<<" in einsum."<<std::endl;
            //    assert(batch_index < batch_span);
            //}

            if (batch_index != running_batch) {
              if (running_batch != uint64_t(-1)) {
                myacc.drain_into(result_tensor, running_batch, sample_left_batch, sample_left_external, sample_right_external);
              }
              running_batch = batch_index;
            }
            for (auto &left_ev : left_entry.second) {
              for (auto &right_ev : right_entry->second) {
                uint64_t co_ordinate = left_ev.first * other.tile_size + right_ev.first;
                myacc.update(co_ordinate, left_ev.second * right_ev.second);
              }
            }
          }
        }
        if (running_batch != uint64_t(-1))
          myacc.drain_into(result_tensor, running_batch, sample_left_batch, sample_left_external, sample_right_external);
      });
    }
  }
  executor.run(taskflow).wait();
  ListTensor<RES>& result_tensor = thread_local_results[0];
  uint64_t total_nnz = thread_local_accumulators[0].get_total_nnz();
  thread_local_accumulators[0].destroy();
  for (int thread_id = 1; thread_id < num_workers; thread_id++) {
    result_tensor.concatenate(thread_local_results[thread_id]);
    total_nnz += thread_local_accumulators[thread_id].get_total_nnz();
    thread_local_accumulators[thread_id].destroy();
  }
  assert(result_tensor.compute_nnz_count() == total_nnz);
  //std::cout<<myacc.get_total_nnz()<<" non-zeros computed in einsum."<<std::endl;
  int *res_shape = new int[result_dimensionality];
  BoundedCoordinate res_cord = BoundedCoordinate(sample_left_batch, sample_left_external, sample_right_external);
  res_cord.get_shape(res_shape);
  result_tensor.set_shape(res_shape);
  //auto first_coord = result_tensor.get_cord_at(0);
  //std::cout<<"First coord of einsum result: "<<first_coord.to_string()<<std::endl;
  //std::vector<int> dims;
  //for(int i = 0; i < result_tensor.get_dimensionality(); i++){
  //    dims.push_back(i);
  //}
  //SmallIndexedTensor<RES> checker(result_tensor, BoundedPosition(dims.begin(), dims.end()));
  //std::cout<<"Einsum result nnz check: "<<checker.get_size()<<std::endl;
  //std::cout<<"Einsum result nnz count: "<<result_tensor.compute_nnz_count()<<std::endl;
  return result_tensor;
}

template <class LEFT>
template <class RES, class RIGHT>
  ListTensor<RES>
  ListTensor<LEFT>::fastcc_multiply(ListTensor<RIGHT> &other, BoundedPosition left_contr,
                                 BoundedPosition right_contr, int tile_size) {
    // for l_T
    //   for r_T
    //      for c
    //         for T_r
    //             for T_l
    int result_dimensionality =
        this->get_dimensionality() + other.get_dimensionality() -
        (left_contr.get_dimensionality() + right_contr.get_dimensionality());
    BoundedCoordinate sample_left = this->get_cord_at(0).get_bounded(this->get_shape()).remove(left_contr);
    BoundedCoordinate sample_right = other.get_cord_at(0).get_bounded(other.get_shape()).remove(right_contr);
    assert((tile_size & (tile_size - 1)) == 0); // tile size must be power of 2
    int num_workers = std::thread::hardware_concurrency() / 2;
    tf::Taskflow taskflow;
    tf::Executor executor(num_workers);

    TileIndexedTensor<LEFT>* left_indexed = nullptr;
    TileIndexedTensor<RIGHT>* right_indexed = nullptr;

    left_indexed = new TileIndexedTensor<RES>(*this, left_contr, tile_size);
    right_indexed = new TileIndexedTensor<RES>(other, right_contr, tile_size);
    uint64_t left_inner_max = left_indexed->tile_size;
    uint64_t right_inner_max = right_indexed->tile_size;

    std::vector<TileAccumulator<RES>> thread_local_accumulators;

    //ListTensor<RES>* thread_local_results = (ListTensor<RES>*) malloc(num_workers * sizeof(ListTensor<RES>));
    std::vector<ListTensor<RES>> thread_local_results;
    for (int _iter = 0; _iter < num_workers; _iter++) {
      thread_local_accumulators.push_back(
          TileAccumulator<RES>(left_inner_max, right_inner_max));
      thread_local_results.push_back(ListTensor<RES>(result_dimensionality));
    }


    for (int i = 0; i < left_indexed->num_tiles(); i++){
      for (int j = 0; j < right_indexed->num_tiles(); j++){
          auto &left_tile = left_indexed->indexed_tensor[i];
          auto &right_tile = right_indexed->indexed_tensor[j];

        taskflow.emplace([&, i, j]() mutable {
          int my_id = executor.this_worker_id();
          TileAccumulator<RES> &myacc =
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
    thread_local_accumulators[0].destroy();
    for (int iter = 1; iter < num_workers; iter++) {
      result_tensor.concatenate(thread_local_results[iter]);
      thread_local_accumulators[iter].destroy();
      //thread_local_results[iter].destroy();
    }
    int* res_shape = new int[result_dimensionality];
    BoundedCoordinate res_cord = BoundedCoordinate(sample_left, sample_right);
    res_cord.get_shape(res_shape);
    result_tensor.set_shape(res_shape);
    left_indexed->destroy();
    right_indexed->destroy();
    return result_tensor;
  }


template<class LEFT>
template <class RES, class RIGHT>
ListTensor<RES> TileIndexedTensor<LEFT>::fastcc_multiply(TileIndexedTensor<RIGHT>& other){
        uint64_t left_inner_max = this->tile_size;
        uint64_t right_inner_max = other.tile_size;

        TileAccumulator<data_type> myacc = TileAccumulator<data_type>(left_inner_max, right_inner_max);
        ListTensor<RES> result_tensor(this->removed_shape.size() + other.get_removed_shape().size());

        for (int i = 0; i < this->num_tiles(); i++) {
            for (int j = 0; j < other.num_tiles(); j++) {
                auto &left_tile = this->indexed_tensor[i];
                auto &right_tile = other.indexed_tensor[j];

                myacc.reset_accumulator(i, j);
                for (const auto &left_entry : left_tile) {
                    auto right_entry = right_tile.find(left_entry.first);
                    if (right_entry != right_tile.end()) {
                        for (auto &left_ev : left_entry.second) { // loop over (e_l, nnz_l): external
                                            // left, nnz at that external left.
                          for (auto &right_ev : right_entry->second) {
                            uint64_t co_ordinate = left_ev.first * right_inner_max + right_ev.first;
                            myacc.update(co_ordinate, left_ev.second * right_ev.second);
                          }
                        }
                    }
                }
                myacc.drain_into(result_tensor, this->get_removed_shape(), other.get_removed_shape());
            }
        }
        int* result_shape = new int[result_tensor.get_dimensionality()];
        for(int iter = 0; iter < this->removed_shape.size(); iter++){
            result_shape[iter] = this->removed_shape[iter];
        }
        for(int iter = 0; iter < other.get_removed_shape().size(); iter++){
            result_shape[iter + this->removed_shape.size()] = other.get_removed_shape()[iter];
        }
        result_tensor.set_shape(result_shape);
        myacc.destroy();
        return result_tensor;

}

template<class LEFT>
template <class RES, class RIGHT>
ListTensor<RES> TileIndexedTensor<LEFT>::fastcc_multiply_parallel(TileIndexedTensor<RIGHT>& other){
    uint64_t left_inner_max = this->tile_size;
    uint64_t right_inner_max = other.tile_size;
    
    int num_workers = std::thread::hardware_concurrency();
    tf::Taskflow taskflow;
    tf::Executor executor(num_workers);

    std::vector<TileAccumulator<data_type>> thread_accs;
    std::vector<ListTensor<RES>> thread_results(num_workers);
    
    int res_dims = this->removed_shape.size() + other.get_removed_shape().size();
    
    for(int i=0; i<num_workers; ++i) {
        thread_accs.emplace_back(left_inner_max, right_inner_max);
        thread_results[i] = ListTensor<RES>(res_dims);
    }
    
    for (int i = 0; i < this->num_tiles(); i++) {
        for (int j = 0; j < other.num_tiles(); j++) {
            taskflow.emplace([&, i, j]() mutable {
                int tid = executor.this_worker_id();
                auto &left_tile = this->indexed_tensor[i];
                auto &right_tile = other.indexed_tensor[j];
                auto &myacc = thread_accs[tid];
                
                myacc.reset_accumulator(i, j);
                
                for (const auto &left_entry : left_tile) {
                    auto right_entry = right_tile.find(left_entry.first);
                    if (right_entry != right_tile.end()) {
                        for (auto &left_ev : left_entry.second) { 
                            for (auto &right_ev : right_entry->second) {
                                uint64_t co_ordinate = left_ev.first * right_inner_max + right_ev.first;
                                myacc.update(co_ordinate, left_ev.second * right_ev.second);
                            }
                        }
                    }
                }
                myacc.drain_into(thread_results[tid], this->get_removed_shape(), other.get_removed_shape());
            });
        }
    }
    
    executor.run(taskflow).wait();
    
    // Merge results
    ListTensor<RES> result_tensor = std::move(thread_results[0]);
    for (int i = 1; i < num_workers; ++i) {
        result_tensor.concatenate(thread_results[i]);
        thread_accs[i].destroy();
    }
    thread_accs[0].destroy();
    
    int* result_shape = new int[result_tensor.get_dimensionality()];
    for(int iter = 0; iter < this->removed_shape.size(); iter++){
        result_shape[iter] = this->removed_shape[iter];
    }
    for(int iter = 0; iter < other.get_removed_shape().size(); iter++){
        result_shape[iter + this->removed_shape.size()] = other.get_removed_shape()[iter];
    }
    result_tensor.set_shape(result_shape);
    
    return result_tensor;
}

template<class RES>
template<class LEFT, class RIGHT>
void TileIndexedTensor<RES>::fastcc_mac(TileIndexedTensor<LEFT>& left, TileIndexedTensor<RIGHT>& right, BoundedPosition result_index_coords, int result_tile_size){
    uint64_t left_inner_max = left.tile_size;
    uint64_t right_inner_max = right.tile_size;
    //std::cout<<"Left tile size: "<<left_inner_max<<", right tile size: "<<right_inner_max<<std::endl;
    std::vector<int> zeros_like = std::vector<int>(left.get_removed_shape().size(), 0);
    BoundedCoordinate sample_left = BoundedCoordinate(zeros_like.data(), left.get_removed_shape().data(), left.get_removed_shape().size());
    zeros_like = std::vector<int>(right.get_removed_shape().size(), 0);
    BoundedCoordinate sample_right = BoundedCoordinate(zeros_like.data(), right.get_removed_shape().data(), right.get_removed_shape().size());
    TileAccumulator<RES> myacc = TileAccumulator<RES>(left_inner_max, right_inner_max);
    this->tile_size = result_tile_size;
    //std::cout<<"Left num tiles : "<<left.num_tiles()<<", right num tiles: "<<right.num_tiles()<<std::endl;

    for( int i = 0; i < left.num_tiles(); i++) {
        for (int j = 0; j < right.num_tiles(); j++) {
            auto &left_tile = left.indexed_tensor[i];
            auto &right_tile = right.indexed_tensor[j];

            myacc.reset_accumulator(i, j);
            for (const auto &left_entry : left_tile) {
                auto right_entry = right_tile.find(left_entry.first);
                if (right_entry != right_tile.end()) {
                    for (auto &left_ev : left_entry.second) { // loop over (e_l, nnz_l): external
                                        // left, nnz at that external left.
                      for (auto &right_ev : right_entry->second) {
                        uint64_t co_ordinate = left_ev.first * right_inner_max + right_ev.first;
                        myacc.update(co_ordinate, left_ev.second * right_ev.second);
                      }
                    }
                }
            }
            myacc.drain_into(*this, sample_left, sample_right, result_index_coords);
        }
    }
}

template <class LEFT>
template <class RES, class RIGHT>
ListTensor<RES> ListTensor<LEFT>::outer_product(ListTensor<RIGHT> &other,
                                                BoundedPosition left_batch,
                                                BoundedPosition left_ex,
                                                BoundedPosition right_batch,
                                                BoundedPosition right_ex) {
  // there are no contraction indices, need to just deduplicate batch.
  // for b
  //    for l
  //           for r

  BoundedCoordinate this_sample_cord =
      this->get_cord_at(0).get_bounded(this->get_shape());
  BoundedCoordinate other_sample_cord =
      other.get_cord_at(0).get_bounded(other.get_shape());
  BoundedCoordinate sample_batch = this_sample_cord.gather(left_batch);
  BoundedCoordinate sample_rightex = other_sample_cord.gather(right_ex);
  BoundedCoordinate sample_leftex = this_sample_cord.gather(left_ex);
  uint64_t batch_max = sample_batch.get_linear_bound();
  assert(batch_max > 1);
  assert(left_batch.get_dimensionality() > 0);
  assert(right_batch.get_dimensionality() == left_batch.get_dimensionality());

  SmallIndexedTensor<RIGHT> right_tensor =
      SmallIndexedTensor<RIGHT>(other, right_batch);

  ListTensor<RES> result_tensor(sample_batch.get_dimensionality() +
                                    sample_leftex.get_dimensionality() +
                                    sample_rightex.get_dimensionality());
  auto left_shape = this->get_shape();

  for (NNZNode<LEFT> *current = this->get_head(); current != nullptr;
       current = current->get_next()) {
    uint64_t outer_index = 0;
    uint64_t inner_index = 0;
    outer_index =
        current->get_nnz().get_coords().gather_linearize(left_batch, left_shape);
    inner_index =
        current->get_nnz().get_coords().gather_linearize(left_ex, left_shape);
    auto right_iter = right_tensor.indexed_tensor.find(outer_index);
    if (right_iter != right_tensor.indexed_tensor.end()) {
      for (std::pair<uint64_t, RIGHT> &right_pair : right_iter->second) {
        result_tensor.push_nnz(current->get_nnz().get_data() * right_pair.second, outer_index, sample_batch, inner_index, sample_leftex,
                               right_pair.first, sample_rightex);
      }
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
