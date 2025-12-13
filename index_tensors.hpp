#include "unordered_dense/include/ankerl/unordered_dense.h"
#include "coordinate.hpp"
#include "taskflow/taskflow/taskflow.hpp"
#include "timer.hpp"
#include <omp.h>
#include <forward_list>
#include <list>
#include <random>
#include <cmath>
template<class DT> class NNZ;

template <class DT> class CompactNNZ {
  CompactCordinate cord;
  DT data;

public:
  CompactNNZ(DT data, CompactCordinate cord) : data(data), cord(cord) {}
  DT get_data() const { return data; }
  CompactCordinate get_coords() const { return cord; }
  std::string to_string() {
    if constexpr (std::is_class<DT>::value) {
      return cord.to_string() + ": " + data.to_string();
    } else {
      return cord.to_string() + ": " + std::to_string(data);
    }
  }
};

template <class DT> class FastccTensor;
template <class DT> class IndexedTensor;
template <class InnerTensorType> class GroupedTensor;

template <class DT> class NNZNode {
private:
  CompactNNZ<DT> nnz;
  NNZNode<DT> *next = nullptr;

public:
  NNZNode(DT data, CompactCordinate cord) : nnz(data, cord), next(nullptr) {}
  NNZNode<DT> *get_next() { return next; }
  void set_next(NNZNode<DT> *next) { this->next = next; }
  CompactNNZ<DT>const & get_nnz() { return nnz; }
  int get_dimensionality() { return nnz.get_coords().get_dimensionality(); }
  std::string to_string() { return nnz.to_string(); }
  DT get_data(){ return nnz.get_data();}
};


template <class DT> class ListTensor {
  NNZNode<DT>* head = nullptr;
  NNZNode<DT>* tail = nullptr;
  int dimensionality = 0;
  uint64_t count = 0;
  int* shape = nullptr;
  ManagedHeap* my_own_heap = nullptr;

public:
  using data_type = DT;
  using nnz_type = CompactNNZ<DT>;
  ListTensor(int dimensionality = 0):dimensionality(dimensionality) {
          //my_own_heap = new ManagedHeap(1<<29); // 256 MB heap
          my_own_heap = new ManagedHeap(1<<10); // 1KB heap
  }

  void push_nnz(DT data, CompactCordinate cord) {
      NNZNode<DT> *new_node = (NNZNode<DT> *)my_own_heap->alloc(sizeof(NNZNode<DT>));
      *new_node = NNZNode<DT>(data, cord);
      count++;
      if (head == tail && head == nullptr) {
          head = new_node;
          tail = new_node;
      } else if (head == tail) {
          head->set_next(new_node);
          tail = new_node;
      } else {
          tail->set_next(new_node);
          tail = new_node;
      }
  }
  template <class OTHER> ListTensor<OTHER> flatten(){
      ListTensor<OTHER> result;
        for (NNZNode<DT> *current = head; current != nullptr;
             current = current->get_next()) {
            if constexpr (std::is_same<DT, ListTensor<OTHER>>::value) {
                // If I am of type ListTensor<ListTensor<OTHER>> then I don't need to flatten the child
                for (NNZNode<OTHER> *innode = current->get_data().get_head(); innode != nullptr;
                     innode = innode->get_next()) {
                    BoundedCoordinate parent_cord = current->get_nnz().get_coords().get_bounded(this->get_shape());
                    BoundedCoordinate child_cord = innode->get_nnz().get_coords().get_bounded(current->get_data().get_shape());
                    BoundedCoordinate combined_cord = BoundedCoordinate(parent_cord, child_cord);
                    result.push_nnz(innode->get_data(), combined_cord);
                    if(current == head){
                        int result_dimensionality = combined_cord.get_dimensionality();
                        int* result_shape = new int[result_dimensionality];
                        combined_cord.get_shape(result_shape);
                        result.set_shape(result_shape);
                    }
                }
            }
            else if constexpr (std::is_same<DT, ListTensor>::value) {
                // If I am of type ListTensor<ListTensor<ListTensor<...OTHER>>> then I need to flatten each chilld.
                ListTensor<OTHER> inner = current->get_data().template flatten<OTHER>();
                for (NNZNode<OTHER> *innode = inner->get_data().get_head(); innode != nullptr;
                     innode = innode->get_next()) {
                    BoundedCoordinate parent_cord = current->get_nnz().get_cord().get_bounded(this->get_shape());
                    BoundedCoordinate child_cord = innode->get_nnz().get_cord().get_bounded(current->get_data().get_shape());
                    BoundedCoordinate combined_cord = BoundedCoordinate(parent_cord, child_cord);
                    result.push_nnz(innode->get_data(), combined_cord);
                    if(current == head){
                        int result_dimensionality = combined_cord.get_dimensionality();
                        int* result_shape = new int[result_dimensionality];
                        combined_cord.get_shape(result_shape);
                        result.set_shape(result_shape);
                    }
                }
                inner.destroy();
            }
        }
        return result;
  }
  template <typename nnz_type> void push_nnz(nnz_type &nnz) {
    this->push_nnz(nnz.get_data(), CompactCordinate(nnz.get_coords(), *this->my_own_heap));
  }
  // this is when the caller gives you integers to delinearize into a co-ordinate
  template<typename... Args>
  void push_nnz(DT data, Args... args){
      CompactCordinate cord = CompactCordinate(args..., *this->my_own_heap);
      this->push_nnz(data, cord);
  }
  void set_shape(std::vector<int> const &some_shape) {
    this->shape = new int[some_shape.size()];
    for (int i = 0; i < some_shape.size(); i++) {
        this->shape[i] = some_shape[i];
    }
  }
  void set_shape(int* some_shape) {
    this->shape = some_shape;
  }
  int* get_shape() const{ // the pointer she told you not to worry about
      return shape;
  }
  void _infer_shape(){
      if(shape != nullptr){
          return;
      }
      int *shape = new int[this->get_dimensionality()];
      for(int i = 0; i < this->get_dimensionality(); i++){
          shape[i] = 0;
      }
      for (NNZNode<DT> *current = head; current != nullptr;
           current = current->get_next()) {
          CompactCordinate const &cord = current->get_nnz().get_coords();
          for(int i = 0; i < cord.get_dimensionality(); i++){
              if(cord.get_at(i) + 1 > shape[i]){
                  shape[i] = cord.get_at(i) + 1;
              }
          }
      }
  }
  int * get_shape_ref() {
      return shape;
  }
  NNZNode<DT>* get_head(){ // not safe, but when you really need head
      return head;
  }
  int compute_nnz_count() const{
      if constexpr (std::is_class<DT>::value) {
        int count = 0;
        for (NNZNode<DT> *current = head; current != nullptr;
             current = current->get_next()) {
            DT& data = current->get_data();
          count += current->get_data().compute_nnz_count();
        }
        return count;
      } else {
        return count;
      }
  }
  int run_through_nnz() const{
      if constexpr (std::is_class<DT>::value) {
        int count = 0;
        for (NNZNode<DT> *current = head; current != nullptr;
             current = current->get_next()) {
          count += current->get_data().run_through_nnz();
        }
        return count;
      } else {
        int count = 0;
        for (NNZNode<DT> *current = head; current != nullptr;
             current = current->get_next()) {
          count++;
        }
        return count;
      }
  }
  CompactCordinate get_cord_at(int index){
      NNZNode<DT>* current = head;
      for(int i = 0; i < index; i++){
          current = current->get_next();
          if (current == nullptr){
              std::cerr << "Index out of bounds to get coordinate out of list tensor" << std::endl;
              exit(1);
          }
      }
      return current->get_nnz().get_coords();
  }
  int get_dimensionality() const{
      return this->head->get_dimensionality();
  }
  void concatenate(ListTensor& other){
      if(this->tail == nullptr){
          assert(this->head == nullptr && this->count == 0);
          this->head = other.head;
          this->tail = other.tail;
          this->count = other.count;
          return;
      }
      this->tail->set_next(other.head);
      if(other.tail != nullptr){
          this->tail = other.tail;
      }
      count += other.count;
  }
  std::string to_string(){
      std::string str = "";
      for(NNZNode<DT>* current = head; current != nullptr; current = current->get_next()){
          str += current->to_string() + "\n";
      }
      return str;
  }
  template<class RES, class OTHER>
  ListTensor<RES> multiply_3d(ListTensor<OTHER>& other, BoundedPosition left_batch,
                              BoundedPosition left_contr, BoundedPosition left_ex,
                              BoundedPosition right_batch, BoundedPosition right_contr,
                              BoundedPosition right_ex);

  template<class RES, class OTHER>
  ListTensor<RES> multiply_3d_tiled(ListTensor<OTHER>& other, BoundedPosition left_batch,
                              BoundedPosition left_contr, BoundedPosition left_ex,
                              BoundedPosition right_batch, BoundedPosition right_contr,
                              BoundedPosition right_ex, int tile_size);

  template<class RES, class OTHER>
  ListTensor<RES> outer_product(ListTensor<OTHER>& other, BoundedPosition left_batch, BoundedPosition left_ex, BoundedPosition right_batch, BoundedPosition right_ex);

  template<class RES, class OTHER>
  ListTensor<RES> fastcc_multiply(ListTensor<OTHER>& other, BoundedPosition left_contr, BoundedPosition right_contr, int tile_size);

  FastccTensor<DT> to_tensor() {
      FastccTensor<DT> result;
      for (NNZNode<DT> *current = head; current != nullptr;
           current = current->get_next()) {
          NNZ<DT> nnz = NNZ<DT>(current->get_nnz().get_data(),
                                current->get_nnz().get_coords().as_coordinate());
          result.get_nonzeros().push_back(nnz);
      }
      assert(this->compute_nnz_count() == result.get_size());
      assert(this->run_through_nnz() == result.get_size());
      
      return result;
  }
  void destroy(){
      delete[] shape;
      delete my_own_heap;
  }

  uint64_t get_max_fibre_size(int dimension) {
    std::unordered_map<uint64_t, uint64_t> fibre_sizes;
    for (auto const &nnz : *this) {
      uint64_t fibre_index = nnz.get_coords().get_at(dimension);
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

  class Iterator {
    NNZNode<DT>* current;
    public:
    using iterator_category = std::input_iterator_tag;
    using value_type = CompactNNZ<DT>;
    using difference_type = std::ptrdiff_t;
    using pointer = CompactNNZ<DT>*;
    using reference = CompactNNZ<DT>&;

    Iterator(NNZNode<DT>* start) : current(start) {}
    bool operator!=(const Iterator& other) const {
        return current != other.current;
    }
    CompactNNZ<DT> operator*() const {
        return current->get_nnz();
    }
    Iterator& operator++() {
        current = current->get_next();
        return *this;
    }
  };
  Iterator begin() {
    return Iterator(head);
  }
  Iterator end() {
    return Iterator(nullptr);
  }
};


template <class DT> class CompactTensor {
  uint64_t num_nonzeros = 0;
  CompactNNZ<DT> *nonzeros = nullptr;
  // int iter = 0;
  uint64_t iter = 0;
  int dimensionality = 42;

public:
  CompactTensor(uint64_t num_nonzeros, int dimensionality = 0) {
    this->num_nonzeros = num_nonzeros;
    nonzeros = (CompactNNZ<DT> *)malloc(num_nonzeros * sizeof(CompactNNZ<DT>));
    this->dimensionality = dimensionality;
  }

  CompactTensor<DT> cut_at(int position, int extent) {
    assert(position < num_nonzeros);
    assert(extent < num_nonzeros);
    assert(position + extent <= num_nonzeros);
    CompactTensor<DT> result(extent, this->dimensionality);
    result.nonzeros = nonzeros + position;
    return result;
  }
  void push_nnz(DT data, CompactCordinate cord) {
    if (iter >= num_nonzeros) {
      std::cerr << "Tried to push more nonzeros than allocated" << std::endl;
      std::cerr << "Current iter is " << iter << std::endl;
      exit(1);
    }
    nonzeros[iter++] = CompactNNZ<DT>(data, cord);
  }
  int get_reserved_count() { return num_nonzeros; }
  int get_nnz_count() { return iter; }
  FastccTensor<DT> to_tensor();
};

template <class DT> class NNZ {
  DT data;
  CoOrdinate coords = CoOrdinate(0, nullptr);

public:
  // Constructor for a random value and coordinates
  NNZ(int dimensionality, int *shape) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> disf(0.4, 1);
    std::uniform_int_distribution<> dis_cords[dimensionality];
    for (int i = 0; i < dimensionality; i++) {
      dis_cords[i] = std::uniform_int_distribution<>(0, shape[i]);
    }
    std::vector<int> temp_coords;
    this->data = disf(gen);
    for (int i = 0; i < dimensionality; i++) {
      temp_coords.push_back(dis_cords[i](gen));
    }
    this->coords = CoOrdinate(temp_coords);
  }
  std::string to_string() const {
    std::string str = "";
    str += coords.to_string() + "/";
    for(auto s: coords.get_shape()){
        str += std::to_string(s) + ",";
    }
    str += " : ";
    str += std::to_string(data);
    return str;
  }
  const std::vector<int> &get_shape() const { return this->coords.get_shape(); }
  int get_dimensionality() const {
    return this->coords.get_dimensionality();
  }
  int get_index(int dim) { return coords.get_index(dim); }
  DT get_data() const { return data; }
  void set_zero();
  void operator+=(DT other) {
    data += other;
    if constexpr (std::is_class<DT>::value) {
      other.free();
    }
  }

  CoOrdinate& get_coords() { return coords; }
  CoOrdinate const & get_coords() const { return coords; }

  // Constructor for a given value and coordinates
  NNZ(DT data, int dimensionality, int *coords)
      : data(data), coords(dimensionality, coords) {}
  NNZ(DT data, CoOrdinate coords) : data(data), coords(coords) {}
  NNZ(DT data, BoundedCoordinate bc) : data(data) {
    std::vector<int> vecords;
    for (int i = 0; i < bc.get_dimensionality(); i++) {
      vecords.push_back(bc.get_coordinate(i));
    }
    std::vector<int> shape(bc.get_dimensionality(), 0);
    bc.get_shape(shape.data());
    coords = CoOrdinate(vecords, shape);
  }
  bool operator==(const NNZ &other) const {
    return data == other.data && coords == other.coords;
  }
};
template <> void NNZ<double>::set_zero() { data = 0.0; }
template <> void NNZ<float>::set_zero() { data = 0.0; }

template <class DT> class SmallIndexedTensor {
  using lowest_type = std::vector<std::pair<uint64_t, DT>>;
  using hashmap_vals = ankerl::unordered_dense::map<uint64_t, lowest_type>;
  // using hashmap_vals =
  //     tsl::hopscotch_map<uint64_t, std::vector<std::pair<uint64_t, DT>>>;

public:
  hashmap_vals indexed_tensor;
  int *shape = nullptr;
  uint64_t max_inner_val = 0;
  BoundedPosition index_positions;

  using iterator = typename hashmap_vals::iterator;
  using value_type = typename hashmap_vals::value_type;
  iterator begin() { return indexed_tensor.begin(); }
  iterator end() { return indexed_tensor.end(); }

  SmallIndexedTensor(FastccTensor<DT> &base_tensor, CoOrdinate index_coords) {
    // base_tensor._infer_shape();
    auto removed_shape = base_tensor.get_nonzeros()[0]
                             .get_coords()
                             .remove(index_coords)
                             .get_shape();
    for (auto &nnz : base_tensor) {
      uint64_t index = nnz.get_coords().gather_linearize(index_coords);
      uint64_t remaining =
          nnz.get_coords().remove_linearize(index_coords, removed_shape);
      if (remaining >= max_inner_val) {
              max_inner_val = remaining;
      }
      auto it = indexed_tensor.find(index);
      if (it != indexed_tensor.end()) {
              it->second.push_back({remaining, nnz.get_data()});
              // it.value().push_back({remaining, nnz.get_data()});
      } else {
              indexed_tensor[index] = {{remaining, nnz.get_data()}};
      }
    }
  }

  SmallIndexedTensor(std::vector<int> & shape, BoundedPosition index_coords) : index_positions(index_coords) {
      this->shape = new int[shape.size()];
      std::vector<int> indexed_shape;
      for(int i = 0; i < shape.size(); i++){
          this->shape[i] = shape[i];
          if(index_coords.has_position(i)){
              indexed_shape.push_back(shape[i]);
          }
      }
      this->max_inner_val = 1;
      for(auto s: indexed_shape){
          this->max_inner_val *= s;
      }
    indexed_tensor.reserve(1024);
  }

  SmallIndexedTensor(ListTensor<DT> &base, BoundedPosition index_coords): index_positions(index_coords) {
    assert(base.get_shape() != nullptr);
    assert(index_coords.get_dimensionality() > 0);
    indexed_tensor.reserve(base.compute_nnz_count());
    auto _shape = base.get_shape();
    std::vector<int> removed_shape;
    for (int i = 0; i < base.get_dimensionality(); i++) {
      if (index_coords.has_position(i))
              continue;
      removed_shape.push_back(_shape[i]);
    }
    for (NNZNode<DT> *current = base.get_head(); current != nullptr;
         current = current->get_next()) {
      uint64_t outer_index = 0;
      uint64_t inner_index = 0;
      if (index_coords.get_dimensionality() > 0) {
              outer_index = current->get_nnz().get_coords().gather_linearize(
                  index_coords, base.get_shape());
              inner_index = current->get_nnz().get_coords().remove_linearize(
                  index_coords, removed_shape);
      }
      auto lowest_iter = indexed_tensor.find(outer_index);

      if (lowest_iter != indexed_tensor.end()) {
          //std::cout<<"Collision detected in SmallIndexedTensor construction at "<<current->get_nnz().get_coords().to_string()<<std::endl;
              lowest_iter->second.push_back(
                  {inner_index, current->get_nnz().get_data()});
      } else {
              lowest_type new_lowest = {
                  {inner_index, current->get_nnz().get_data()}};
              indexed_tensor[outer_index] = new_lowest;
      }
    }
  }

  void operator+=(ListTensor<DT> &other) {
      std::vector<int> other_shape = std::vector<int>(other.get_dimensionality());
    assert(other.get_shape() != nullptr);
    memcpy(other_shape.data(), other.get_shape(), other.get_dimensionality()*sizeof(int));
    for(NNZNode<DT> *current = other.get_head(); current != nullptr;
         current = current->get_next()) {
      uint64_t outer_index = 0;
      uint64_t inner_index = 0;
      if (index_positions.get_dimensionality() > 0) {
              outer_index = current->get_nnz().get_coords().gather_linearize(
                  index_positions, other.get_shape());
              inner_index = current->get_nnz().get_coords().remove_linearize(
                  index_positions, other_shape);
      }
      auto lowest_iter = indexed_tensor.find(outer_index);

      if (lowest_iter != indexed_tensor.end()) {
          //find the inner index to see if it exists, if it does, add to it
          auto inner_vec = &lowest_iter->second;
          auto inner_it = std::find_if(inner_vec->begin(), inner_vec->end(),
                                       [inner_index](const std::pair<uint64_t, DT>& element) {
                                           return element.first == inner_index;
                                       });
          if (inner_it != inner_vec->end()) {
              inner_it->second += current->get_nnz().get_data();
          } else {
              lowest_iter->second.push_back(
                  {inner_index, current->get_nnz().get_data()});
          }
      } else {
              lowest_type new_lowest = {
                  {inner_index, current->get_nnz().get_data()}};
              indexed_tensor[outer_index] = new_lowest;
      }
    }
  }

  uint64_t get_size() { return indexed_tensor.size(); }
  uint64_t get_linearization_bound() { return max_inner_val; }
  uint64_t row_size_of(uint64_t rowind) {
    auto it = indexed_tensor.find(rowind);
    if (it == indexed_tensor.end()) {
      return 0;
    }
    return uint64_t(it->second.size());
  }
};

void make_next_power_of_two(std::vector<int> &shape) {
  for (int i = 0; i < shape.size(); i++) {
    if ((shape[i] & shape[i] - 1) != 0) {
      // copied from stack overflow post
      // https://stackoverflow.com/questions/466204/rounding-up-to-next-power-of-2
      shape[i]--;
      shape[i] |= shape[i] >> 1;
      shape[i] |= shape[i] >> 2;
      shape[i] |= shape[i] >> 4;
      shape[i] |= shape[i] >> 8;
      shape[i] |= shape[i] >> 16;
      shape[i]++;
    } else{
        shape[i] = shape[i]<<1;
    }
    shape[i] = int(log2(shape[i]));
  }
  return;
}

template <class DT> class TileIndexedTensor {
  using inner_list = std::vector<std::pair<uint64_t, DT>>;
  using middle_map = ankerl::unordered_dense::map<uint64_t, inner_list>;
  // Not sure about this, could be a vector if tiles are not degenerate.
  using tile_map = middle_map*;

public:
  tile_map indexed_tensor = nullptr;
  using data_type = DT;
  std::vector<int> shape;
  std::vector<int> removed_shape;
  std::vector<int> indexed_shape;
  int tile_size = 0;
  uint64_t ntiles = 0;
  uint64_t max_inner_val = 0;

  ~TileIndexedTensor() { }//make it leak, for now.
  TileIndexedTensor(int _dimensionality, BoundedPosition& contraction_pos){this->tile_size = 2048; using tile_map = std::vector<middle_map>;}
  TileIndexedTensor(){}
  TileIndexedTensor(ListTensor<DT> &base_tensor, BoundedPosition index_coords,
                    int tile_size)
      : tile_size(tile_size) {
    // Tile the dense space 0 to max_inner_val.
    if (this->tile_size == 0) {
      this->tile_size = 1;
    }
    this->shape = base_tensor.get_shape() != nullptr
                      ? std::vector<int>(base_tensor.get_shape(), base_tensor.get_shape() + base_tensor.get_dimensionality())
                      : std::vector<int>();
    std::vector<int> removed_shape;
    auto _shape = base_tensor.get_shape();
    for(auto pos: index_coords){
        this->indexed_shape.push_back(_shape[pos]);
    }
    for (int i = 0; i < base_tensor.get_dimensionality(); i++) {
      if (!index_coords.has_position(i))
        removed_shape.push_back(_shape[i]);
    }
    this->removed_shape = removed_shape;
    uint64_t span = 1;
    for (auto &cord : removed_shape) {
      span *= (cord + 1);
    }
    if(span < tile_size){
        this->tile_size = span;
    }
    this->ntiles = (span / tile_size) + (span % tile_size != 0);
    this->indexed_tensor = new middle_map[this->ntiles];
    int num_threads = std::min((uint64_t)this->ntiles, (uint64_t)std::thread::hardware_concurrency()/8);
    if( num_threads == 0){
        num_threads = 1;
    }
    std::cout<<"Using "<<num_threads<<" threads for TileIndexedTensor construction."<<" numnber of tiles: "<<this->ntiles<<std::endl;
#pragma omp parallel num_threads(num_threads) shared(indexed_tensor, base_tensor)
    for (NNZNode<DT> *current = base_tensor.get_head(); current != nullptr;
         current = current->get_next()) {
      uint64_t remaining = current->get_nnz().get_coords().remove_linearize(index_coords, removed_shape);
      uint64_t tile = remaining / this->tile_size;
      if (tile % num_threads != omp_get_thread_num())
          continue;
      uint64_t contraction_index = current->get_nnz().get_coords().gather_linearize(index_coords, base_tensor.get_shape());
      uint64_t inner = remaining % this->tile_size;
      DT data = current->get_nnz().get_data();
      middle_map &middle_slice = indexed_tensor[tile];
      auto inner_slice = middle_slice.find(contraction_index);
      if (inner_slice != middle_slice.end()) {
          inner_slice->second.push_back({inner, data});
      } else {
          middle_slice[contraction_index] = {{inner, data}};
      }
    }
  }
  TileIndexedTensor(FastccTensor<DT> &base_tensor, CoOrdinate index_coords,
                    int tile_size)
      : tile_size(tile_size) {
    // Tile the dense space 0 to max_inner_val.
    if (this->tile_size == 0) {
      this->tile_size = 1;
    }
    this->shape = base_tensor.get_nonzeros()[0].get_coords().get_shape();
    std::vector<int> removed_shape = base_tensor.get_nonzeros()[0]
                                         .get_coords()
                                         .remove(index_coords)
                                         .get_shape();
    this->indexed_shape = base_tensor.get_nonzeros()[0]
                              .get_coords()
                              .gather(index_coords)
                              .get_shape();
    this->removed_shape = removed_shape;
    uint64_t span = 1;
    for (auto &cord : removed_shape) {
      span *= (cord + 1);
    }
    if(span < tile_size){
        this->tile_size = span;
    }
    this->ntiles = (span / tile_size) + (span % tile_size != 0);
    this->indexed_tensor = new middle_map[this->ntiles];
    //this->indexed_tensor = (middle_map *)calloc(this->ntiles, sizeof(middle_map));
    //for(int i = 0; i < this->ntiles; i++){
    //    indexed_tensor[i] = middle_map();
    //}
    int num_threads = std::min((uint64_t)this->ntiles, (uint64_t)std::thread::hardware_concurrency()/2);
    if( num_threads == 0){
        num_threads = 1;
    }
    std::cout<<"Using "<<num_threads<<" threads for TileIndexedTensor construction."<<" numnber of tiles: "<<this->ntiles<<std::endl;
    std::cout<<"Number of nonzeros in base tensor: "<<base_tensor.get_size()<<std::endl;
#pragma omp parallel num_threads(num_threads) shared(indexed_tensor, base_tensor)
    for (auto &nnz : base_tensor) {
      uint64_t remaining = nnz.get_coords().remove_linearize(index_coords, removed_shape);
      uint64_t tile = remaining / this->tile_size;
      if (tile % num_threads != omp_get_thread_num()){
          continue;
      }
      uint64_t contraction_index = nnz.get_coords().gather_linearize(index_coords);
      uint64_t inner = remaining % this->tile_size;
      DT data = nnz.get_data();
      middle_map &middle_slice = indexed_tensor[tile];
      auto inner_slice = middle_slice.find(contraction_index);
      if (inner_slice != middle_slice.end()) {
          inner_slice->second.push_back({inner, data});
      } else {
          middle_slice[contraction_index] = {{inner, data}}; // bottleneck 1
      }
    }
  }
  template <typename nnz_type> void push_nnz(nnz_type &nnz, BoundedPosition& index_coords) {
      if(this->removed_shape.size() == 0){
          this->removed_shape = nnz.get_coords().remove(index_coords).get_shape();
      }
      if(this->indexed_shape.size() == 0){
          this->indexed_shape = nnz.get_coords().gather(index_coords).get_shape();
      }
      if(this->shape.size() == 0){
          this->shape = nnz.get_coords().get_shape();
      }
    if (this->indexed_tensor == nullptr) {
        uint64_t span = 1;
        for (auto &cord : this->removed_shape) {
            span *= (cord + 1);
        }
        if(span < tile_size){
            this->tile_size = span;
        }
        this->ntiles = (span / tile_size) + (span % tile_size != 0);
        this->indexed_tensor = new middle_map[this->ntiles];
    }
    uint64_t remaining = nnz.get_coords().remove_linearize(index_coords, this->removed_shape);
    uint64_t tile = remaining / this->tile_size;
    uint64_t contraction_index = nnz.get_coords().gather_linearize(index_coords);
    uint64_t inner = remaining % this->tile_size;
    DT data = nnz.get_data();
    middle_map &middle_slice = indexed_tensor[tile];
    auto inner_slice = middle_slice.find(contraction_index);
    if (inner_slice != middle_slice.end()) {
        inner_slice->second.push_back({inner, data});
    } else {
        middle_slice[contraction_index] = {{inner, data}};
    }
    
  }

  uint64_t compute_nnz_count() {
    uint64_t count = 0;
    for (uint64_t i = 0; i < this->ntiles; i++) {
      for (auto &inner : indexed_tensor[i]) {
        count += inner.second.size();
      }
    }
    return count;
  }
  uint64_t get_linear_index(uint64_t tile_index, uint64_t index_in_tile) {
    return tile_index * tile_size + index_in_tile;
  }
  void set_shape(std::vector<int> const& some_shape) {
      this->shape = some_shape;
  }
  void sort_keys() {
    for (int i = 0; i < this->num_tiles(); i++) {
      std::sort(this->indexed_tensor[i].begin(), this->indexed_tensor[i].end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    }
  }
  std::vector<int>& get_shape(){
      return this->shape;
  }
  std::vector<int>& get_removed_shape(){
      return this->removed_shape;
  }
  std::vector<int> gather_from_shape(BoundedPosition& index_coords){
      std::vector<int> result;
      for(auto pos: index_coords){
          result.push_back(this->shape[pos]);
      }
      return result;
  }
  uint64_t num_tiles() { return this->ntiles; }
  void destroy(){
      delete[] indexed_tensor;
  }
  // convert to ListTensor
  operator ListTensor<data_type>() {
      ListTensor<data_type> result;
      for (uint64_t t = 0; t < this->ntiles; t++) {
        middle_map &middle_slice = this->indexed_tensor[t];
        for (auto &outer_pair : middle_slice) {
          uint64_t middle_index = outer_pair.first;
          inner_list &inner_slice = outer_pair.second;
          for (auto &inner_pair : inner_slice) {
                    uint64_t inner_index = inner_pair.first;
                    data_type data = inner_pair.second;
                    uint64_t linear_index =
                        this->get_linear_index(t, inner_index);
                    result.push_nnz(data, middle_index, indexed_shape,
                                    linear_index, removed_shape);
          }
        }
      }
      std::vector<int> new_shape = this->indexed_shape;
      new_shape.insert(new_shape.end(), this->removed_shape.begin(), this->removed_shape.end());
      result.set_shape(new_shape);
      return result;
  }

  void concatenate(TileIndexedTensor<DT> &other) {
      for (uint64_t i = 0; i < this->ntiles; i++) {
          middle_map &my_map = this->indexed_tensor[i];
          middle_map &other_map = other.indexed_tensor[i];
          for (auto &pair : other_map) {
              auto it = my_map.find(pair.first);
              if (it != my_map.end()) {
                  // merge vectors
                  it->second.insert(it->second.end(), pair.second.begin(), pair.second.end());
              } else {
                  my_map.insert(pair);
              }
          }
      }
  }

  template<class RES, class OTHER>
  ListTensor<RES> fastcc_multiply(TileIndexedTensor<OTHER>& other);

  template<class RES, class OTHER>
  ListTensor<RES> fastcc_multiply_parallel(TileIndexedTensor<OTHER>& other);

  template<class RES, class OTHER>
  ListTensor<RES> einsum_generic(TileIndexedTensor<OTHER>& other,
                                 BoundedPosition left_batch, BoundedPosition left_contr);

  template<class LEFT, class RIGHT>
  void fastcc_mac(TileIndexedTensor<LEFT>& left, TileIndexedTensor<RIGHT>& right, BoundedPosition result_index_coords, int result_tile_size);

  template<class LEFT, class RIGHT>
  void einsum_mac(TileIndexedTensor<LEFT>& left, TileIndexedTensor<RIGHT>& right,
                   BoundedPosition left_batch, BoundedPosition left_contr,
                   BoundedPosition result_index_coords, int result_tile_size);
};

template <class DT> class IndexedTensor {
  using hashmap_vals =
      ankerl::unordered_dense::map<BoundedCoordinate,
                       std::vector<std::pair<BoundedCoordinate, DT>>>;

public:
  hashmap_vals indexed_tensor;
  int *shape = nullptr;

  using iterator = typename hashmap_vals::iterator;
  using value_type = typename hashmap_vals::value_type;
  iterator begin() { return indexed_tensor.begin(); }
  iterator end() { return indexed_tensor.end(); }

  IndexedTensor(ListTensor<DT> &base_tensor, CoOrdinate index_coords) {
    base_tensor._infer_shape();
    shape = base_tensor.get_shape_ref();
    BoundedPosition filter_pos =
        BoundedPosition(index_coords.begin(), index_coords.end());
    int max_indexed_shape = 0;
    for (auto &icord : index_coords) {
      max_indexed_shape =
          shape[icord] > max_indexed_shape ? shape[icord] : max_indexed_shape;
    }
    indexed_tensor.reserve(max_indexed_shape);
    uint64_t nnz_count = 0, inserted_count = 0;
    for(NNZNode<DT>* current = base_tensor.get_head(); current != nullptr;
         current = current->get_next()) {
        nnz_count++;
      BoundedCoordinate full_coordinate = current->get_nnz().get_coords().get_bounded(shape);
      //std::cout<<"Full coord: "<<full_coordinate.to_string()<<std::endl;
      //std::cout<<"Filter pos: "<<filter_pos.to_string()<<std::endl;
      BoundedCoordinate index = full_coordinate.gather(filter_pos);
      //std::cout<<"Index coord: "<<index.to_string()<<std::endl;
      BoundedCoordinate remaining = full_coordinate.remove(filter_pos);
      //std::cout<<"Remaining coord: "<<remaining.to_string()<<std::endl;
      auto it = indexed_tensor.find(index);
      if (it != indexed_tensor.end()) {
        it->second.push_back({remaining, current->get_nnz().get_data()});
      } else {
        indexed_tensor[index] = {{remaining, current->get_nnz().get_data()}};
        inserted_count++;
      }
    }
    std::cout<<"Indexed tensor created with "<<inserted_count<<" keys from "<<nnz_count<<" nonzeros."<<std::endl;
  }

  IndexedTensor(FastccTensor<DT> &base_tensor, CoOrdinate index_coords) {
    base_tensor._infer_shape();
    shape = base_tensor.get_shape_ref();
    BoundedPosition filter_pos =
        BoundedPosition(index_coords.begin(), index_coords.end());
    int max_indexed_shape = 0;
    for (auto &icord : index_coords) {
      max_indexed_shape =
          shape[icord] > max_indexed_shape ? shape[icord] : max_indexed_shape;
    }
    indexed_tensor.reserve(max_indexed_shape);
    for (auto &nnz : base_tensor) {
      BoundedCoordinate full_coordinate = nnz.get_coords().get_bounded();
      BoundedCoordinate index = full_coordinate.gather(filter_pos);
      BoundedCoordinate remaining = full_coordinate.remove(filter_pos);
      auto it = indexed_tensor.find(index);
      if (it != indexed_tensor.end()) {
        it->second.push_back({remaining, nnz.get_data()});
      } else {
        indexed_tensor[index] = {{remaining, nnz.get_data()}};
      }
    }
  }


  DT get_valat(CoOrdinate index_coords, CoOrdinate rem_coords) {
    BoundedCoordinate remaining_coords = rem_coords.get_bounded();
    auto it = indexed_tensor.find(index_coords.get_bounded());
    if (it != indexed_tensor.end()) {
      for (auto &pair : it.value()) {
        if (pair.first == remaining_coords) {
          return pair.second;
        }
      }
      std::cerr << "Found outer cord, can't find inner coordinate" << std::endl;
      exit(1);
    } else {
      std::cerr << "Can't even find outer coord" << index_coords.to_string()
                << std::endl;
      for (auto &cord : indexed_tensor) {
        std::cout << cord.first.to_string() << std::endl;
      }
      exit(1);
    }
  }
  uint64_t row_size_of(BoundedCoordinate& rowind) {
    auto it = indexed_tensor.find(rowind);
    if (it == indexed_tensor.end()) {
      return 0;
    }
    return uint64_t(it->second.size());
  }

  // This is not exactly an equality operator, it just checks if the other
  // tensor has every value that this tensor has. Use it with a flip on the two
  // tensors to get equality operator. I'm lazy and didn't want to write a new
  // function.
  bool operator==(const IndexedTensor &other) const {
    if (indexed_tensor.size() != other.indexed_tensor.size()) {
      std::cerr << "Size mismatch, left was " << indexed_tensor.size()
                << ", right was " << other.indexed_tensor.size() << std::endl;
      assert(false);
      return false;
    }
    for (auto &entry : indexed_tensor) {
      auto ref = other.indexed_tensor.find(entry.first);
      if (ref == other.indexed_tensor.end()) {
        std::cerr << "Index mismatch" << std::endl;
        return false;
      }
      if constexpr (std::is_class<DT>::value) {
        if (ref.value() != entry.second) {
          std::cerr << "Value mismatch" << std::endl;
          std::cerr << "Left: " << entry.second[0].second.to_string()
                    << std::endl;
          std::cerr << "Right: " << ref.value()[0].second.to_string()
                    << std::endl;
          return false;
        }
      } else {
#define FP_EQ(a, b) (fabs((a) - (b)) <= 5e-4)
        return FP_EQ(ref->second[0].second, entry.second[0].second);
      }
    }
    return true;
  }
};

template <class DT>
DT sort_join(std::vector<std::pair<uint64_t, DT>> &left,
             std::vector<std::pair<uint64_t, DT>> &right) {
  std::vector<std::pair<uint64_t, DT>> &smallref =
      left.size() < right.size() ? left : right;
  std::vector<std::pair<uint64_t, DT>> &largeref =
      left.size() < right.size() ? right : left;
  std::sort(smallref.begin(), smallref.end(),
            [](auto a, auto b) { return a.first < b.first; });
  // linear on the smaller vector, binary search on the larger.
  DT sum = DT();
  for (auto p1 = largeref.begin(); p1 != largeref.end(); p1++) {
    auto it = std::lower_bound(smallref.begin(), smallref.end(), p1->first,
                               [](auto a, auto b) { return a.first < b; });
    if (it != smallref.end() && it->first == p1->first) {
      sum += it->second * p1->second;
    }
  }
  return sum;
}
template <class DT>
DT hash_join(std::vector<std::pair<uint64_t, DT>> &left,
             std::vector<std::pair<uint64_t, DT>> &right) {
  using hashmap = ankerl::unordered_dense::map<uint64_t, DT>;
  std::vector<std::pair<uint64_t, DT>> &smallref =
      left.size() < right.size() ? left : right;
  std::vector<std::pair<uint64_t, DT>> &largeref =
      left.size() < right.size() ? right : left;
  hashmap map;
  map.reserve(smallref.size());
  for (auto &p : smallref) {
    map[p.first] = p.second;
  }
  DT sum = DT();
  for (auto &p : largeref) {
    auto it = map.find(p.first);
    if (it != map.end()) {
      sum += it->second * p.second;
    }
  }
  return sum;
}

template <class DT> class OutputTensorHashMap2D {
private:
  using lowest_map = ankerl::unordered_dense::map<uint64_t, DT>;
  std::forward_list<std::pair<uint64_t, lowest_map>> nonzeros;

public:
  void add_row(uint64_t left_cord) { nonzeros.push_front({left_cord, lowest_map(5000)}); }
  void set_row(uint64_t left_cord) {
    nonzeros = {{left_cord, {}}};
  }
  void update_last_row(uint64_t right_cord, DT data) {
    lowest_map &current_lowest = nonzeros.front().second;
    auto col_entry = current_lowest.find(right_cord);
    if (col_entry != current_lowest.end()) {
      col_entry->second += data;
    } else {
      current_lowest[right_cord] = data;
    }
  }

  CompactTensor<DT> drain(BoundedCoordinate &sample_left,
                          BoundedCoordinate &sample_right) {
    CompactTensor<DT> result(this->get_nnz_count(),
                             sample_left.get_dimensionality() +
                                 sample_right.get_dimensionality());
    this->drain_into(result, sample_left, sample_right);
    return result;
  }
  template<class SomeTensor> void drain_into(SomeTensor &result, BoundedCoordinate &sample_left,
                  BoundedCoordinate &sample_right) {
    for (auto &first_slice : nonzeros) {
      for (auto &nnz : first_slice.second) {
        CompactCordinate this_cord = CompactCordinate(
            first_slice.first, sample_left, nnz.first, sample_right, 0);
        result.push_nnz(nnz.second, this_cord);
      }
    }
  }
  int get_nnz_count() {
    int count = 0;
    for (auto &top_slice : nonzeros) {
      count += top_slice.second.size();
    }
    return count;
  }
};

template <class DT> class TileAccumulatorDense {
private:
  DT *data_accumulator;
  int left_tile_dim = 0;
  int right_tile_dim = 0;
  int left_tile_index = 0;
  int right_tile_index = 0;

public:
  TileAccumulatorDense(int left_tile_dim, int right_tile_dim)
      : left_tile_dim(left_tile_dim), right_tile_dim(right_tile_dim){
    int tile_area = left_tile_dim * right_tile_dim;
    this->data_accumulator = (DT *)calloc(tile_area, sizeof(DT));
  }
  void reset_accumulator(int left_tile_index, int right_tile_index) {
    this->left_tile_index = left_tile_index;
    this->right_tile_index = right_tile_index;
  }
  void update(uint64_t pos, DT val) {
    this->data_accumulator[pos] += val;
  }
  template <class TensorType, class BCType>
  void drain_into(TensorType &result_tensor, BCType &sample_left,
                  BCType &sample_right) {
    for (int i = 0; i < left_tile_dim; i++) {
      for (int j = 0; j < right_tile_dim; j++) {
        if (data_accumulator[i * right_tile_dim + j] == DT())
          continue;
        uint64_t left_index = this->left_tile_index * left_tile_dim + i;
        uint64_t right_index = this->right_tile_index * right_tile_dim + j;
        result_tensor.push_nnz(data_accumulator[i * right_tile_dim + j],
                               left_index, sample_left, right_index, sample_right);
        data_accumulator[i * right_tile_dim + j] = DT();
      }
    }
  }
  template <class TensorType>
  void drain_into(TensorType &result_tensor, std::vector<int> &left_shape, std::vector<int> &right_shape) {
    for (int i = 0; i < left_tile_dim; i++) {
      for (int j = 0; j < right_tile_dim; j++) {
        if (data_accumulator[i * right_tile_dim + j] == DT())
          continue;
        uint64_t left_index = this->left_tile_index * left_tile_dim + i;
        uint64_t right_index = this->right_tile_index * right_tile_dim + j;
        result_tensor.push_nnz(data_accumulator[i * right_tile_dim + j], left_index, left_shape,
                               right_index, right_shape);
        data_accumulator[i * right_tile_dim + j] = DT();
      }
    }
  }

  template <typename InnerTensorType, typename... Args>
  void drain_into(GroupedTensor<InnerTensorType> &result_tensor,
                  BoundedCoordinate &sample_left,
                  BoundedCoordinate &sample_right, Args... inner_tensor_push_args) {
    for (int i = 0; i < left_tile_dim; i++) {
      for (int j = 0; j < right_tile_dim; j++) {
        if (data_accumulator[i * right_tile_dim + j] == DT())
          continue;
        uint64_t left_index = this->left_tile_index * left_tile_dim + i;
        uint64_t right_index = this->right_tile_index * right_tile_dim + j;
        BoundedCoordinate left_bc = BoundedCoordinate(left_index, sample_left);
        BoundedCoordinate right_bc = BoundedCoordinate(right_index, sample_right);
        StackNNZ<DT> nnz(data_accumulator[i * right_tile_dim + j], BoundedCoordinate(left_bc, right_bc));
        result_tensor.push_nnz(nnz, inner_tensor_push_args...);
        data_accumulator[i * right_tile_dim + j] = DT();
      }
    }
  }
  void destroy(){
      free(this->data_accumulator);
  }
};

template <class DT> class TileAccumulatorMap {
  using accmap = ankerl::unordered_dense::map<uint64_t, DT>;

private:
  accmap accumulator;
  uint64_t left_tile_dim = 0, right_tile_dim = 0;
  uint64_t left_tile_index = 0, right_tile_index = 0;

public:
  TileAccumulatorMap(int left_tile_dim, int right_tile_dim)
      : left_tile_dim(left_tile_dim), right_tile_dim(right_tile_dim) {
    uint64_t tile_area = left_tile_dim * right_tile_dim;
    accumulator = accmap(20000);
  }
  void reset_accumulator(int left_tile_index, int right_tile_index) {
    this->left_tile_index = left_tile_index;
    this->right_tile_index = right_tile_index;
    accumulator.clear();
  }
  void update(uint64_t pos, DT val) {
    auto it = this->accumulator.find(pos);
    if (it != this->accumulator.end())
      it->second += val;
    else
      this->accumulator[pos] = val;
  }
  template <class TensorType, class BCType>
  void drain_into(TensorType &result_tensor, BCType &sample_left,
                  BCType &sample_right) {
    for (auto &p : accumulator) {
      uint64_t i = p.first / right_tile_dim;
      uint64_t j = p.first % right_tile_dim;
      uint64_t left_index = this->left_tile_index * left_tile_dim + i;
      uint64_t right_index = this->right_tile_index * right_tile_dim + j;
      result_tensor.push_nnz(p.second, left_index, sample_left, right_index, sample_right);
    }
  }
};

template <class DT> class TileAccumulator {
private:
  DT *data_accumulator;
  uint8_t *bitmask;
  uint64_t *active_positions;
  uint64_t pos_iter = 0;
  uint64_t global_count = 0;
  int num_tiles = 1;
  uint64_t left_tile_dim = 0;
  uint64_t right_tile_dim = 0;
  uint64_t left_tile_index = 0;
  uint64_t right_tile_index = 0;

public:
  TileAccumulator(int left_tile_dim, int right_tile_dim)
      : left_tile_dim(left_tile_dim), right_tile_dim(right_tile_dim) {
    int tile_area = left_tile_dim * right_tile_dim;
    //assert(((right_tile_dim & (right_tile_dim - 1)) == 0));
    //my_heap = new ManagedHeap(left_tile_dim * right_tile_dim * (sizeof(DT) + sizeof(uint8_t) + sizeof(uint64_t)));
    this->data_accumulator = (DT *)calloc(tile_area, sizeof(DT));
    this->bitmask = (uint8_t *)calloc((tile_area / 8 + 1), sizeof(uint8_t));
    this->active_positions = (uint64_t *)calloc(tile_area, sizeof(uint64_t));
  }
  void reset_accumulator(int left_tile_index, int right_tile_index) {
    this->left_tile_index = left_tile_index;
    this->right_tile_index = right_tile_index;
  }
  void update(uint64_t pos, DT val) {
    uint8_t bitpos = 1 << (7 - (pos % 8));
    int bytepos = pos / 8;
    uint8_t old_mask = this->bitmask[bytepos] & bitpos;
    if (old_mask == 0) {
      active_positions[this->pos_iter++] = pos;
      this->bitmask[bytepos] += bitpos;
    }
    this->data_accumulator[pos] += val;
  }
  template <class TensorType, class BCType>
  void drain_into(TensorType &result_tensor, uint64_t lineaized_batch, BCType& sample_batch, BCType& sample_left,
             BCType& sample_right) {
    for (int iter = 0; iter < pos_iter; iter++) {
      uint64_t i = active_positions[iter] / right_tile_dim;
      uint64_t j = active_positions[iter] % right_tile_dim;
      uint64_t left_index = this->left_tile_index * left_tile_dim + i;
          //left_indexed.get_linear_index(this->left_tile_index, i);
      uint64_t right_index = this->right_tile_index * right_tile_dim + j;
          //right_indexed.get_linear_index(this->right_tile_index, j);
          //
      
      result_tensor.push_nnz(data_accumulator[active_positions[iter]],
                             lineaized_batch, sample_batch,
                             left_index, sample_left, right_index, sample_right);
      data_accumulator[active_positions[iter]] = DT();
      bitmask[active_positions[iter]/8] = 0;
      active_positions[iter] = 0;
    }
    this->global_count += pos_iter;
    this->pos_iter = 0;
    this->num_tiles++;
  }
  template <class TensorType, class BCType, typename... Args>
  void drain_into(TensorType &result_tensor, uint64_t lineaized_batch, BCType &sample_batch, BCType &sample_left, BCType &sample_right,
                  Args... inner_tensor_push_args) {
    for (int iter = 0; iter < pos_iter; iter++) {
      uint64_t i = active_positions[iter] / right_tile_dim;
      uint64_t j = active_positions[iter] % right_tile_dim;
      uint64_t left_index = this->left_tile_index * left_tile_dim + i;
      // left_indexed.get_linear_index(this->left_tile_index, i);
      uint64_t right_index = this->right_tile_index * right_tile_dim + j;
      // right_indexed.get_linear_index(this->right_tile_index, j);
      BoundedCoordinate batch = BoundedCoordinate(lineaized_batch, sample_batch);
      BoundedCoordinate left = BoundedCoordinate(left_index, sample_left);
      BoundedCoordinate right = BoundedCoordinate(right_index, sample_right);

      StackNNZ<DT> nnz(data_accumulator[active_positions[iter]], BoundedCoordinate(batch, left, right));
      result_tensor.push_nnz(nnz, inner_tensor_push_args...);
      data_accumulator[active_positions[iter]] = DT();
      bitmask[active_positions[iter] / 8] = 0;
      active_positions[iter] = 0;
    }
    this->global_count += pos_iter;
    this->pos_iter = 0;
    this->num_tiles++;
  }
  template <class TensorType, class BCType>
  void drain_into(TensorType &result_tensor, BCType& sample_left,
             BCType& sample_right) {
    for (int iter = 0; iter < pos_iter; iter++) {
      uint64_t i = active_positions[iter] / right_tile_dim;
      uint64_t j = active_positions[iter] % right_tile_dim;
      uint64_t left_index = this->left_tile_index * left_tile_dim + i;
          //left_indexed.get_linear_index(this->left_tile_index, i);
      uint64_t right_index = this->right_tile_index * right_tile_dim + j;
          //right_indexed.get_linear_index(this->right_tile_index, j);
      
      result_tensor.push_nnz(data_accumulator[active_positions[iter]],
                             left_index, sample_left, right_index, sample_right);
      data_accumulator[active_positions[iter]] = DT();
      bitmask[active_positions[iter]/8] = 0;
      active_positions[iter] = 0;
    }
    this->global_count += pos_iter;
    this->pos_iter = 0;
    this->num_tiles++;
  }
  template <class TensorType>
  void drain_into(TensorType &result_tensor, std::vector<int> &left_shape,
                  std::vector<int> &right_shape) {
    for (int iter = 0; iter < pos_iter; iter++) {
      uint64_t i = active_positions[iter] / right_tile_dim;
      uint64_t j = active_positions[iter] % right_tile_dim;
      uint64_t left_index = this->left_tile_index * left_tile_dim + i;
      uint64_t right_index = this->right_tile_index * right_tile_dim + j;
      result_tensor.push_nnz(data_accumulator[i * right_tile_dim + j],
                             left_index, left_shape, right_index, right_shape);
      data_accumulator[i * right_tile_dim + j] = DT();
      bitmask[active_positions[iter] / 8] = 0;
      active_positions[iter] = 0;
    }
    this->global_count += pos_iter;
    this->pos_iter = 0;
    this->num_tiles++;
  }

  template <typename InnerTensorType, typename... Args>
  void drain_into(InnerTensorType &result_tensor,
                  BoundedCoordinate &sample_left,
                  BoundedCoordinate &sample_right, Args... inner_tensor_push_args) {
    for (int iter = 0; iter < pos_iter; iter++) {
      uint64_t i = active_positions[iter] / right_tile_dim;
      uint64_t j = active_positions[iter] % right_tile_dim;
      uint64_t left_index = this->left_tile_index * left_tile_dim + i;
      uint64_t right_index = this->right_tile_index * right_tile_dim + j;
      BoundedCoordinate left_bc = BoundedCoordinate(left_index, sample_left);
      BoundedCoordinate right_bc = BoundedCoordinate(right_index, sample_right);
      StackNNZ<DT> nnz(data_accumulator[i * right_tile_dim + j], BoundedCoordinate(left_bc, right_bc));
      result_tensor.push_nnz(nnz, inner_tensor_push_args...);
      data_accumulator[i * right_tile_dim + j] = DT();
      bitmask[active_positions[iter] / 8] = 0;
      active_positions[iter] = 0;
    }
    this->global_count += pos_iter;
    this->pos_iter = 0;
    this->num_tiles++;
  }
  float percentage_saving(){
      return 1.0 - float(this->global_count)/float(this->num_tiles * this->left_tile_dim * this->right_tile_dim);

  }
  uint64_t get_total_nnz(){
      return this->global_count;
  }
  void destroy(){
      free(this->data_accumulator);
      free(this->bitmask);
      free(this->active_positions);
  }
};


template <class DT> class InputTensorMap3D {
#define DNE uint64_t(-1)
public:
  using lowest_type = std::vector<std::pair<uint64_t, DT>>;
  using middle_type = ankerl::unordered_dense::map<uint64_t, lowest_type>;
  using outermost_type = middle_type*;
  outermost_type indexed_tensor;
  uint64_t max_outermost_val = 0;
  // Pass in max outer value as 1 if it's a degenerate dimension.
  InputTensorMap3D(FastccTensor<DT>& base, CoOrdinate outermost, CoOrdinate middle, CoOrdinate lowest, uint64_t max_outermost_val):
      max_outermost_val(max_outermost_val){
    if(outermost.get_dimensionality() == 0){
      assert(max_outermost_val == 1);
    }
    indexed_tensor = new middle_type[max_outermost_val];
    for(auto &nnz : base){
      uint64_t outer_index = 0;
      if(outermost.get_dimensionality() > 0){
        outer_index = nnz.get_coords().gather_linearize(outermost);
      }
      uint64_t middle_index = DNE;
      if(middle.get_dimensionality() > 0){
        middle_index = nnz.get_coords().gather_linearize(middle);
      }
      uint64_t lowest_index = DNE;
      if(lowest.get_dimensionality() > 0){
        lowest_index = nnz.get_coords().gather_linearize(lowest);
      }
      middle_type &middle_slice = indexed_tensor[outer_index];
      auto lowest_iter = middle_slice.find(middle_index);
      if(lowest_iter != middle_slice.end()){
        lowest_iter->second.push_back({lowest_index, nnz.get_data()});
      } else {
        middle_slice[middle_index] = {{lowest_index, nnz.get_data()}};
      }
    }
  }

  InputTensorMap3D(ListTensor<DT> &base, BoundedPosition outermost, BoundedPosition middle, BoundedPosition lowest, uint64_t max_outermost_val){
      assert(base.get_shape() != nullptr);
    if(outermost.get_dimensionality() == 0){
      assert(max_outermost_val == 1);
    }
    indexed_tensor = new middle_type[max_outermost_val];
    for(NNZNode<DT>* current = base.get_head(); current != nullptr; current = current->get_next()){
      uint64_t outer_index = 0;
      if(outermost.get_dimensionality() > 0){
        outer_index = current->get_nnz().get_coords().gather_linearize(outermost, base.get_shape());
      }
      uint64_t middle_index = DNE;
      if(middle.get_dimensionality() > 0){
        middle_index = current->get_nnz().get_coords().gather_linearize(middle, base.get_shape());
      }
      uint64_t lowest_index = DNE;
      if(lowest.get_dimensionality() > 0){
        lowest_index = current->get_nnz().get_coords().gather_linearize(lowest, base.get_shape());
      }
      middle_type &middle_slice = indexed_tensor[outer_index];
      auto lowest_iter = middle_slice.find(middle_index);
      if(lowest_iter != middle_slice.end()){
        lowest_iter->second.push_back({lowest_index, current->get_nnz().get_data()});
      } else {
        lowest_type new_lowest = {{lowest_index, current->get_nnz().get_data()}};
        middle_slice[middle_index] = new_lowest;
      }
    }
  }
  void destroy(){
      for(int i = 0; i < max_outermost_val; i++){
          for(auto &pair : indexed_tensor[i]){
              pair.second.clear();
              pair.second.shrink_to_fit();
          }
      }
      delete[] indexed_tensor;
  }
};


// This is composable, can make GroupedTensor<GroupedTensor<...>>
template <class InnerTensorType> class GroupedTensor{
    using group_map = ankerl::unordered_dense::map<uint64_t, InnerTensorType>;
private:
    group_map groups;
    BoundedPosition group_coords;
    std::vector<int> shape;
public:
    using data_type = typename InnerTensorType::data_type;
    // this gets called only when the InnerTensorType is NOT GroupedTensor.
    GroupedTensor(FastccTensor<typename InnerTensorType::data_type> &base, BoundedPosition group_coords): group_coords(group_coords){
        //TODO: Templetize the base tensor so we can get ListTensor constructor for free.
        // needs InnerTensorType to support push_nnz(NNZ<DT>&) and constructor with dimensionality and set_shape.
        base._infer_dimensionality();
        base._infer_shape();
        uint64_t max_rows  = base.get_nonzeros()[0].get_coords().gather(group_coords).get_linearized_max();
        auto inner_shape = base.get_nonzeros()[0].get_coords().remove(group_coords).get_shape();
        groups.reserve(max_rows>>2);
        for(auto &nnz : base){
            uint64_t group_index = nnz.get_coords().gather_linearize(group_coords);
            auto modified_nnz = StackNNZ<typename InnerTensorType::data_type>(nnz.get_data(),
                                                nnz.get_coords().remove(group_coords));
            auto it = groups.find(group_index);
            if(it != groups.end()){
                it->second.push_nnz(modified_nnz);
            } else {
                InnerTensorType new_inner(modified_nnz.get_dimensionality());
                new_inner.set_shape(inner_shape);
                new_inner.push_nnz(modified_nnz);
                groups.insert({group_index, new_inner});
            }
        }
        this->shape = base.get_shape();
    }
    template <typename... Args> GroupedTensor(FastccTensor<typename InnerTensorType::data_type> &base,
                  BoundedPosition first_group_coords,
                  Args... further_group_coords)
        : group_coords(first_group_coords) {
        // Make an empty first inner type
        // iterate over nnz in base
        // push_nnz recursively to the inner grouped tensor.
        base._infer_dimensionality();
        base._infer_shape();
        uint64_t max_rows = base.get_nonzeros()[0]
                                .get_coords()
                                .gather(first_group_coords)
                                .get_linearized_max();
        auto inner_shape = base.get_nonzeros()[0]
                               .get_coords()
                               .remove(first_group_coords)
                               .get_shape();
        groups.reserve(max_rows >> 2);
        for (auto &nnz : base) {
            uint64_t group_index =
                nnz.get_coords().gather_linearize(first_group_coords);
            auto modified_nnz = StackNNZ<typename InnerTensorType::data_type>(nnz.get_data(),
                                                nnz.get_coords().remove(first_group_coords));
            auto it = groups.find(group_index);
            if (it != groups.end()) {
                it->second.push_nnz(modified_nnz, further_group_coords...);
            } else {
                InnerTensorType new_inner(
                    modified_nnz.get_dimensionality(),
                    further_group_coords...);
                std::vector<int> inner_shape =
                    modified_nnz.get_shape();
                new_inner.set_shape(inner_shape);
                new_inner.push_nnz(modified_nnz, further_group_coords...);
                groups.insert({group_index, new_inner});
            }
        }
    }
    GroupedTensor(int dimensionality, BoundedPosition group_coords): group_coords(group_coords){
        this->shape = std::vector<int>(dimensionality, 0);
    }
    template<typename... Args> GroupedTensor(int dimensionality, BoundedPosition first_group_coords, Args... further_group_coords)
        : group_coords(first_group_coords) {
            // This is needed when the inner type needs to forward the further group coords.
        this->shape = std::vector<int>(dimensionality, 0);
    }
    void set_shape(std::vector<int>const & shape){
        this->shape = shape;
    }
    std::vector<int>const & get_shape() const {
        return this->shape;
    }
    void push_nnz(StackNNZ<typename InnerTensorType::data_type>& nnz){
        uint64_t group_index = nnz.gather_linearize(group_coords);
        auto modified_nnz = nnz.remove(group_coords);
        auto it = groups.find(group_index);
        if(it != groups.end()){
            it->second.push_nnz(modified_nnz);
        } else {
            InnerTensorType new_inner(modified_nnz.get_dimensionality());
            std::vector<int>const & inner_shape = modified_nnz.get_shape();
            new_inner.set_shape(inner_shape);
            new_inner.push_nnz(modified_nnz);
            groups.insert({group_index, new_inner});
        }
    }
    template <typename... Args> void push_nnz(StackNNZ<typename InnerTensorType::data_type> &nnz,
                  BoundedPosition first_group_coords,
                  Args... further_group_coords) {
        uint64_t group_index = nnz.gather_linearize(first_group_coords);
        auto modified_nnz = nnz.remove(first_group_coords);
        auto it = groups.find(group_index);
        if (it != groups.end()) {
            it->second.push_nnz(modified_nnz, further_group_coords...);
        } else {
            InnerTensorType new_inner(
                modified_nnz.get_coords().get_dimensionality(),
                further_group_coords...);
            std::vector<int>const & inner_shape =
                modified_nnz.get_shape();
            new_inner.set_shape(inner_shape);
            new_inner.push_nnz(modified_nnz, further_group_coords...);
            groups.insert({group_index, new_inner});
        }
    }
    void concatenate(GroupedTensor<InnerTensorType> &other) {
        for (auto &pair : other.groups) {
            auto it = this->groups.find(pair.first);
            if (it != this->groups.end()) {
                it->second.concatenate(pair.second);
            } else {
                this->groups.insert(pair);
            }
        }

        other.groups.clear();
    }

    // This kernel does not set the shape for the result type, need to call set_shape beforehand.
    // The variadic args should include the group coords for the top-level (this) grouped tensor, and then for each inner level in-order.
    template<typename left, typename right, typename... Args> void fastcc_mac(TileIndexedTensor<left> &left_indexed,
            TileIndexedTensor<right> &right_indexed, int tile_size = 512, Args... all_index_args) {
        assert((tile_size & (tile_size - 1)) == 0); // tile size must be power of 2
        assert(this->shape.size() > 0);

        uint64_t left_inner_max = left_indexed.tile_size;
        uint64_t right_inner_max = right_indexed.tile_size;
        std::vector<int> zeros_like = std::vector<int>(left_indexed.get_removed_shape().size(), 0);
        BoundedCoordinate sample_left =
            BoundedCoordinate(zeros_like.data(), left_indexed.get_removed_shape().data(), left_indexed.get_removed_shape().size());
        zeros_like = std::vector<int>(right_indexed.get_removed_shape().size(), 0);
        BoundedCoordinate sample_right =
            BoundedCoordinate(zeros_like.data(), right_indexed.get_removed_shape().data(), right_indexed.get_removed_shape().size());

        TileAccumulator<data_type> myacc = TileAccumulator<data_type>(left_inner_max, right_inner_max);

        for (int i = 0; i < left_indexed.num_tiles(); i++) {
            for (int j = 0; j < right_indexed.num_tiles(); j++) {
                auto &left_tile = left_indexed.indexed_tensor[i];
                auto &right_tile = right_indexed.indexed_tensor[j];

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
                myacc.drain_into(*this, sample_left, sample_right, all_index_args...);
                //The parameter pack in the end is simply forwarded to the push_nnz method of *this* grouped tensor.
            }
        }
    }

    template<typename left, typename right, typename... Args> void fastcc_mac_parallel(TileIndexedTensor<left> &left_indexed,
            TileIndexedTensor<right> &right_indexed, int tile_size = 512, Args... all_index_args) {
        assert((tile_size & (tile_size - 1)) == 0);
        assert(this->shape.size() > 0);

        uint64_t left_inner_max = left_indexed.tile_size;
        uint64_t right_inner_max = right_indexed.tile_size;
        std::vector<int> zeros_like = std::vector<int>(left_indexed.get_removed_shape().size(), 0);
        BoundedCoordinate sample_left =
            BoundedCoordinate(zeros_like.data(), left_indexed.get_removed_shape().data(), left_indexed.get_removed_shape().size());
        zeros_like = std::vector<int>(right_indexed.get_removed_shape().size(), 0);
        BoundedCoordinate sample_right =
            BoundedCoordinate(zeros_like.data(), right_indexed.get_removed_shape().data(), right_indexed.get_removed_shape().size());

        int num_workers = std::thread::hardware_concurrency();
        tf::Taskflow taskflow;
        tf::Executor executor(num_workers);

        std::vector<GroupedTensor<InnerTensorType>> thread_tensors;
        std::vector<TileAccumulatorDense<data_type>> thread_accs;
        
        for(int i=0; i<num_workers; ++i) {
            thread_tensors.emplace_back(this->shape.size(), this->group_coords);
            thread_tensors.back().set_shape(this->shape);
            thread_accs.emplace_back(left_inner_max, right_inner_max);
        }

        for (int i = 0; i < left_indexed.num_tiles(); i++) {
            for (int j = 0; j < right_indexed.num_tiles(); j++) {
                taskflow.emplace([&, i, j]() mutable {
                    int tid = executor.this_worker_id();
                    auto &left_tile = left_indexed.indexed_tensor[i];
                    auto &right_tile = right_indexed.indexed_tensor[j];
                    auto &myacc = thread_accs[tid];
                    auto &my_tensor = thread_tensors[tid];
                    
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
                    myacc.drain_into(my_tensor, sample_left, sample_right, all_index_args...);
                });
            }
        }

        executor.run(taskflow).wait();

        // Merge results
        for(int i=0; i<num_workers; ++i) {
            this->concatenate(thread_tensors[i]);
            thread_accs[i].destroy();
        }
    }
    InnerTensorType& operator[](uint64_t index){
        return groups.at(index);
    }
    operator ListTensor<data_type>(){
        assert(this->group_coords.get_dimensionality() == 1);
        uint64_t total_nnz = compute_nnz_count();
        ListTensor<data_type> result(this->shape.size());
        result.set_shape(this->shape);
        int group_dim_size = this->shape[this->group_coords.get_at(0)];
        for(auto &p : groups){
            int group_idx = p.first;
            auto inner_tensor = ListTensor<data_type>(p.second);
            for(NNZNode<data_type>* current = inner_tensor.get_head(); current != nullptr; current = current->get_next()){
                BoundedCoordinate right_coord = current->get_nnz().get_coords().get_bounded(inner_tensor.get_shape());
                BoundedCoordinate group_coord(&group_idx, &group_dim_size, 1);
                BoundedCoordinate full_coord = BoundedCoordinate(group_coord, right_coord);
                result.push_nnz(current->get_nnz().get_data(), full_coord);
            }
            inner_tensor.destroy();
        }
        return result;
    }
    uint64_t compute_nnz_count(){
        uint64_t count = 0;
        for(auto &p : groups){
            count += p.second.compute_nnz_count();
        }
        return count;
    }
    using iterator = typename group_map::const_iterator;
    using value_type = typename group_map::value_type;
    iterator begin() const { return groups.begin(); }
    iterator end()  const { return groups.end(); }
     //an iterator for this only iterates over the keys of the group_map.
    class key_iterator {
    private:
        typename group_map::iterator internal_iter;
    public:
        using iterator_category = std::input_iterator_tag;
        using value_type = uint64_t;
        using difference_type = std::ptrdiff_t;
        //make it an input iterator
        using pointer = uint64_t*;
        using reference = uint64_t&;
        key_iterator(typename group_map::iterator it) : internal_iter(it) {}
        key_iterator& operator++() {
            ++internal_iter;
            return *this;
        }
        bool operator!=(const key_iterator& other) const {
            return internal_iter != other.internal_iter;
        }
        bool operator==(const key_iterator& other) const {
            return internal_iter == other.internal_iter;
        }
        uint64_t operator*() const {
            return internal_iter->first;
        }
        void operator++(int) {
            ++internal_iter;
        }
        bool operator<(const key_iterator& other) const {
            return internal_iter < other.internal_iter;
        }
    };
    key_iterator keys_begin() {
        return key_iterator(groups.begin());
    }
    key_iterator keys_end() {
        return key_iterator(groups.end());
    }
    void get_keys(std::vector<uint64_t>& keys){
        keys.clear();
        keys.reserve(groups.size());
        keys.insert(keys.end(), keys_begin(), keys_end());
    }
    void destroy(){
        for(auto &p : groups){
            p.second.destroy();
        }

    }
};

