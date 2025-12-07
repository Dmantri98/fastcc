#ifndef SPARSE_ITERATIONS_HPP
#define SPARSE_ITERATIONS_HPP
#include <cstdint>
#include <set>
#include <forward_list>
class SparseCoIterator {
     std::set<uint64_t> iteration_space;

public:
     template<typename Inner, typename... Args>
    SparseCoIterator(GroupedTensor<Inner>& tensor, Args... tensors) {
        iteration_space.insert(tensor.keys_begin(), tensor.keys_end());
        attach(tensors...);
    }
     template<typename Inner>
    void attach(GroupedTensor<Inner>& tensor) {
        iteration_space.insert(tensor.keys_begin(), tensor.keys_end());
    }
    using iterator = typename std::set<uint64_t>::iterator;
    iterator begin() { return iteration_space.begin(); }
    iterator end() { return iteration_space.end(); }

};

#endif
