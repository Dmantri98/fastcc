#ifndef UTILS_HPP
#define UTILS_HPP
template <typename T> class FlopCounter {
private:
  int mults = 0;
  int adds = 0;

public:
  T mul(T a, T b) {
    mults++;
    return a * b;
  }
  T add(T a, T b) {
    adds++;
    return a + b;
  }
  int get_mults() { return mults; }
};

// Helper to create random sparse tensor
FastccTensor<float>* create_random_tensor(int dim, int* shape, float sparsity) {
    std::vector<CoOrdinate> coords;
    int total_elements = 1;
    for(int i=0; i<dim; ++i) total_elements *= shape[i];
    
    std::mt19937 gen(42);
    std::uniform_real_distribution<> dis(0.0, 1.0);
    
    // Simple generation for small tensors
    if (total_elements < 10000) {
        std::vector<int> current_idx(dim, 0);
        for(int i=0; i<total_elements; ++i) {
            if(dis(gen) < sparsity) {
                coords.push_back(CoOrdinate(current_idx));
            }
            
            // Increment index
            for(int d=dim-1; d>=0; --d) {
                current_idx[d]++;
                if(current_idx[d] < shape[d]) break;
                current_idx[d] = 0;
            }
        }
    } else {
        // For larger tensors, just pick random coordinates
        int num_nnz = total_elements * sparsity;
        for(int i=0; i<num_nnz; ++i) {
            std::vector<int> idx(dim);
            for(int d=0; d<dim; ++d) {
                idx[d] = (int)(dis(gen) * shape[d]);
                if(idx[d] >= shape[d]) idx[d] = shape[d]-1;
            }
            coords.push_back(CoOrdinate(idx));
        }
    }
    
    FastccTensor<float>* tensor = new FastccTensor<float>(coords.begin(), coords.end());
    tensor->_infer_dimensionality();
    tensor->_infer_shape();
    return tensor;
}

void delinearize(uint64_t linear_idx, const std::vector<int>& shape, std::vector<int>& coords) {
    int dim = shape.size();
    coords.resize(dim);
    for(int i = dim - 1; i >= 0; --i) {
        coords[i] = linear_idx % shape[i];
        linear_idx /= shape[i];
    }
}

FastccTensor<double> create_tensor(std::vector<int>&& shape, float sparsity) {
    uint64_t span = std::accumulate(shape.begin(), shape.end(), 1ULL, std::multiplies<uint64_t>());
    uint64_t estimated_nnz = static_cast<uint64_t>(span * sparsity);
    uint64_t step = span / estimated_nnz;
    std::vector<CoOrdinate> coord_list;
    for(uint64_t base = 0; base < span; base += step) {
        std::vector<int> coords;
        delinearize(base, shape, coords);
        coord_list.push_back(CoOrdinate(coords));
    }
    if(coord_list.size() < estimated_nnz) {
        std::vector<int> coords;
        delinearize(step-1, shape, coords);
        coord_list.push_back(CoOrdinate(coords));
    }
    return FastccTensor<double>(coord_list.begin(), coord_list.end());
}

#endif

