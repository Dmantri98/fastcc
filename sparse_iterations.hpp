#ifndef SPARSE_ITERATIONS_HPP
#define SPARSE_ITERATIONS_HPP
#include <cstdint>
#include <vector>
#include <algorithm>
#include <set>
#include <forward_list>
#include <memory>
class SparseCoIterator {
  std::set<uint64_t> iteration_space;

public:
  template <typename Inner>
  SparseCoIterator(GroupedTensor<Inner> &tensor) {
    iteration_space.clear();
    iteration_space.insert(tensor.keys_begin(), tensor.keys_end());
  }
  template <typename Inner, typename... Args> SparseCoIterator(GroupedTensor<Inner> &tensor, Args... tensors) {
    iteration_space.clear();
    iteration_space.insert(tensor.keys_begin(), tensor.keys_end());
    attach(tensors...);
  }
  template <typename Inner> void attach(GroupedTensor<Inner> &tensor) {
    std::set<uint64_t> new_iteration_space;
    for (auto it = tensor.keys_begin(); it != tensor.keys_end(); it++) {
      if (iteration_space.find(*it) != iteration_space.end()) {
        new_iteration_space.insert(*it);
      }
    }
    iteration_space.clear();
    iteration_space = new_iteration_space;
  }
  using iterator = typename std::set<uint64_t>::iterator;
  iterator begin() { return iteration_space.begin(); }
  iterator end() { return iteration_space.end(); }
};

class SparseSymbol {
  private:
    int s = 0;
 public:
    SparseSymbol(){}
    bool operator==(const SparseSymbol& other){
        return this->s == other.s;
    }
};
class SparseContraction;
class TensorRef;

class MultExpr{
    private:
        std::shared_ptr<TensorRef> left, right;

    public:
    MultExpr(TensorRef& left, TensorRef& right) {
        this->left = std::make_shared<TensorRef>(left);
        this->right = std::make_shared<TensorRef>(right);
    }
    TensorRef& get_left(){
        return *this->left;
    }
    TensorRef& get_right(){
        return *this->right;
    }
};

class TensorRef{
    private:
        std::vector<SparseSymbol> fused_dims;
        std::vector<SparseSymbol> unfused_dims;
        std::shared_ptr<SparseContraction> producer;
    public:
        std::vector<SparseSymbol> shape;
    TensorRef(std::initializer_list<SparseSymbol>&& symbolic_shape): shape(symbolic_shape){}
    TensorRef& operator[](std::initializer_list<SparseSymbol>&& fused_dims){
        assert(this->fused_dims.size() == 0); // Single consumer tensor reference for now.
        this->fused_dims = fused_dims;
        return *this;
    }
    TensorRef& operator()(std::initializer_list<SparseSymbol>&& unfused_dims){
        assert(this->fused_dims.size() + unfused_dims.size() == shape.size());
        this->unfused_dims = unfused_dims;
        return *this;
    }
    int position_of(SparseSymbol& s){
        auto it = std::find(shape.begin(), shape.end(), s);
        if(it == shape.end())
            return -1;
        else
            return  it - shape.begin();
    }
    MultExpr operator*(TensorRef& other){
        return MultExpr(*this, other);
    }
    void operator=(MultExpr exp) { this->producer = std::make_shared<SparseContraction>(*this, exp.get_left(), exp.get_right()); }
};

class SparseContraction{
    private:
        std::shared_ptr<TensorRef> result;
        std::shared_ptr<TensorRef> left_op;
        std::shared_ptr<TensorRef> right_op;
    public:
        SparseContraction(TensorRef& result, TensorRef& left_op, TensorRef& right_op){
            this->result = std::make_shared<TensorRef>(result);
            this->left_op = std::make_shared<TensorRef>(left_op);
            this->right_op = std::make_shared<TensorRef>(right_op);
        }


};


#endif
