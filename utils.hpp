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

#endif

