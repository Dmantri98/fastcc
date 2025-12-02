#include "contract.hpp"
#include <unordered_set>
#include "read.hpp"
#include "utils.hpp"
#include <chrono>
#include <gtest/gtest.h>
#include <vector>
#include <random>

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

class FastccMatrixMultiplyTest : public ::testing::Test {
protected:
    void SetUp() override {
        std::vector<CoOrdinate> positions = {
            CoOrdinate(std::vector<int>({0, 0})),
            CoOrdinate(std::vector<int>({0, 1})),
            CoOrdinate(std::vector<int>({1, 0})),
            CoOrdinate(std::vector<int>({1, 1}))
        };
        small_matrix1 = new FastccTensor<float>(positions.begin(), positions.end());
        small_matrix1->_infer_dimensionality();
        small_matrix1->_infer_shape();
        small_matrix2 = new FastccTensor<float>(positions.begin(), positions.end());
        small_matrix2->_infer_dimensionality();
        small_matrix2->_infer_shape();
        std::vector<CoOrdinate> sparse_cords;
        for (int i = 0; i < 100; i++) {
          for (int j = 0; j < 200; j++) {
            if ((i * 200 + j) % 7 == 0) {
              sparse_cords.push_back(CoOrdinate({i, j}));
            }
          }
        }
        big_matrix1 = new FastccTensor<float>(sparse_cords.begin(), sparse_cords.end());
        sparse_cords.clear();
        for (int i = 0; i < 200; i++) {
          for (int j = 0; j < 100; j++) {
            if ((i * 100 + j) % 14 == 0) {
              sparse_cords.push_back(CoOrdinate({i, j}));
            }
          }
        }
        big_matrix2 = new FastccTensor<float>(sparse_cords.begin(), sparse_cords.end());


    }

    void TearDown() override {
        delete small_matrix1;
        delete small_matrix2;
        delete big_matrix1;
        delete big_matrix2;
    }

    FastccTensor<float>* small_matrix1;
    FastccTensor<float>* small_matrix2;
    FastccTensor<float>* big_matrix1;
    FastccTensor<float>* big_matrix2;
};

TEST_F(FastccMatrixMultiplyTest, SmallGEMM) {
    CoOrdinate left_contr({1});
    CoOrdinate right_contr({0});

    // Call fastcc_multiply method
    ListTensor<float> result = this->small_matrix1->fastcc_multiply<float>(*this->small_matrix2, left_contr, right_contr);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 2);
    EXPECT_EQ(result.compute_nnz_count(), 4);
}

TEST_F(FastccMatrixMultiplyTest, SmallGEMM_tileindexedmult) {
    CoOrdinate left_contr({1});
    CoOrdinate right_contr({0});

    // Call fastcc_multiply method
    TileIndexedTensor<float> tile_left(*this->small_matrix1, left_contr, 1);
    TileIndexedTensor<float> tile_right(*this->small_matrix2, right_contr, 1);
    std::vector<int> result_shape = {2, 2};
    ListTensor<float> result = tile_left.fastcc_multiply<float>(tile_right);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 2);
    EXPECT_EQ(result.compute_nnz_count(), 4);
}


TEST_F(FastccMatrixMultiplyTest, BigandSparseGEMM){
    CoOrdinate left_contr({1});
    CoOrdinate right_contr({0});

    // Call fastcc_multiply method
    ListTensor<float> res_list = this->big_matrix1->fastcc_multiply<float>(*this->big_matrix2, left_contr, right_contr);
    FastccTensor<float> result = res_list.to_tensor();
    result._infer_dimensionality();
    result._infer_shape();
    FastccTensor<float> ground_truth(100);
    for (int i = 0; i < 100; i++) {
        for (int k = 0; k < 100; k++) {
          auto res_nnz = 0.0;
          for (int j = 0; j < 200; j++) {
            auto left = (*this->big_matrix1)[CoOrdinate({i, j})];
            auto right = (*this->big_matrix2)[CoOrdinate({j, k})];
            res_nnz += left * right;
          }
          if (res_nnz != 0) {
            NNZ<float> nnz(res_nnz, CoOrdinate({i, k}));
            ground_truth.get_nonzeros().push_back(nnz);
          }
        }
    }
    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    result.sort_nnz();
    EXPECT_EQ(result, ground_truth);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 2);
}

TEST_F(FastccMatrixMultiplyTest, BigandSparseGEMM_tileindexedmult){
    CoOrdinate left_contr({1});
    CoOrdinate right_contr({0});

    TileIndexedTensor<float> tile_left(*this->big_matrix1, left_contr, 256);
    TileIndexedTensor<float> tile_right(*this->big_matrix2, right_contr, 256);
    // Call fastcc_multiply method
    std::vector<int> result_shape = {100, 100};
    ListTensor<float> res_list = tile_left.fastcc_multiply<float>(tile_right);
    FastccTensor<float> result = res_list.to_tensor();
    result._infer_dimensionality();
    result._infer_shape();
    FastccTensor<float> ground_truth(100);
    for (int i = 0; i < 100; i++) {
        for (int k = 0; k < 100; k++) {
          auto res_nnz = 0.0;
          for (int j = 0; j < 200; j++) {
            auto left = (*this->big_matrix1)[CoOrdinate({i, j})];
            auto right = (*this->big_matrix2)[CoOrdinate({j, k})];
            res_nnz += left * right;
          }
          if (res_nnz != 0) {
            NNZ<float> nnz(res_nnz, CoOrdinate({i, k}));
            ground_truth.get_nonzeros().push_back(nnz);
          }
        }
    }
    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    result.sort_nnz();
    EXPECT_EQ(result, ground_truth);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 2);
}

TEST_F(FastccMatrixMultiplyTest, SmallGEMM_tileindexedmult_Parallel) {
    CoOrdinate left_contr({1});
    CoOrdinate right_contr({0});

    // Call fastcc_multiply method
    TileIndexedTensor<float> tile_left(*this->small_matrix1, left_contr, 1);
    TileIndexedTensor<float> tile_right(*this->small_matrix2, right_contr, 1);
    std::vector<int> result_shape = {2, 2};
    ListTensor<float> result = tile_left.fastcc_multiply_parallel<float>(tile_right);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 2);
    EXPECT_EQ(result.compute_nnz_count(), 4);
}

TEST_F(FastccMatrixMultiplyTest, BigandSparseGEMM_tileindexedmult_Parallel){
    CoOrdinate left_contr({1});
    CoOrdinate right_contr({0});

    TileIndexedTensor<float> tile_left(*this->big_matrix1, left_contr, 256);
    TileIndexedTensor<float> tile_right(*this->big_matrix2, right_contr, 256);
    // Call fastcc_multiply method
    std::vector<int> result_shape = {100, 100};
    ListTensor<float> res_list = tile_left.fastcc_multiply_parallel<float>(tile_right);
    FastccTensor<float> result = res_list.to_tensor();
    result._infer_dimensionality();
    result._infer_shape();
    FastccTensor<float> ground_truth(100);
    for (int i = 0; i < 100; i++) {
        for (int k = 0; k < 100; k++) {
          auto res_nnz = 0.0;
          for (int j = 0; j < 200; j++) {
            auto left = (*this->big_matrix1)[CoOrdinate({i, j})];
            auto right = (*this->big_matrix2)[CoOrdinate({j, k})];
            res_nnz += left * right;
          }
          if (res_nnz != 0) {
            NNZ<float> nnz(res_nnz, CoOrdinate({i, k}));
            ground_truth.get_nonzeros().push_back(nnz);
          }
        }
    }
    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    result.sort_nnz();
    EXPECT_EQ(result, ground_truth);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 2);
}

TEST_F(FastccMatrixMultiplyTest, BigandSparseGEMM_tileindexedtiledresultmult){
    CoOrdinate left_contr({1});
    CoOrdinate right_contr({0});

    TileIndexedTensor<float> tile_left(*this->big_matrix1, left_contr, 256);
    TileIndexedTensor<float> tile_right(*this->big_matrix2, right_contr, 256);
    // Call fastcc_multiply method
    std::vector<int> result_shape = {100, 100};
    TileIndexedTensor<float> res_tiled;
    res_tiled.fastcc_mac(tile_left, tile_right, BoundedPosition({0}), 25);
    ListTensor<float> res_list = ListTensor<float>(res_tiled);
    FastccTensor<float> result = res_list.to_tensor();
    result._infer_dimensionality();
    result._infer_shape();
    FastccTensor<float> ground_truth(100);
    for (int i = 0; i < 100; i++) {
        for (int k = 0; k < 100; k++) {
          auto res_nnz = 0.0;
          for (int j = 0; j < 200; j++) {
            auto left = (*this->big_matrix1)[CoOrdinate({i, j})];
            auto right = (*this->big_matrix2)[CoOrdinate({j, k})];
            res_nnz += left * right;
          }
          if (res_nnz != 0) {
            NNZ<float> nnz(res_nnz, CoOrdinate({i, k}));
            ground_truth.get_nonzeros().push_back(nnz);
          }
        }
    }
    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    result.sort_nnz();
    EXPECT_EQ(result, ground_truth);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 2);
}

class FastccTensorMultiplyTest : public ::testing::Test {
  protected:
    void SetUp() override {
        std::vector<CoOrdinate> a_cords;
        for (int i = 0; i < I; i++) {
          for (int p = 0; p < P; p++) {
            for (int q = 0; q < Q; q++) {
              if ((i * P * Q + p * Q + q) % 11 == 0) {
                a_cords.push_back(CoOrdinate({i, p, q}));
              }
            }
          }
        }
        left_tensor = new FastccTensor<float>(a_cords.begin(), a_cords.end());
        std::vector<CoOrdinate> b_cords;
        for (int j = 0; j < J; j++) {
          for (int p = 0; p < P; p++) {
            for (int r = 0; r < R; r++) {
              if ((j * P * R + p * R + r) % 33 == 0) {
                b_cords.push_back(CoOrdinate({j, p, r}));
              }
            }
          }
        }
        right_tensor = new FastccTensor<float>(b_cords.begin(), b_cords.end());
    }

    void TearDown() override {
        delete left_tensor;
        delete right_tensor;
    }

    const int I = 10, P = 11, Q = 12, J = 13, R = 14;
    FastccTensor<float> *left_tensor;
    FastccTensor<float> *right_tensor;
};

TEST_F(FastccTensorMultiplyTest, CEMultiply) {
    CoOrdinate left_contr({1});
    CoOrdinate left_external({0, 2});
    CoOrdinate right_contr({1});
    CoOrdinate right_external({0, 2});

    // Call fastcc_multiply method
    ListTensor<float> result = this->left_tensor->multiply_3d<float>(
        *this->right_tensor, CoOrdinate({}), left_contr, left_external,
        CoOrdinate({}), right_contr, right_external);
    ListTensor<float> result_parallel = this->left_tensor->multiply_3d_parallel<float>(
        *this->right_tensor, CoOrdinate({}), left_contr, left_external,
        CoOrdinate({}), right_contr, right_external);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 4);
    EXPECT_EQ(result_parallel.get_dimensionality(), 4);
    FastccTensor<float> ground_truth(100);
    for (int i = 0; i < I; i++) {
        for (int j = 0; j < J; j++) {
          for (int q = 0; q < Q; q++) {
            for (int r = 0; r < R; r++) {
              auto res_nnz = 0.0;
              for (int p = 0; p < P; p++) {
                auto left = (*this->left_tensor)[CoOrdinate({i, p, q})];
                auto right = (*this->right_tensor)[CoOrdinate({j, p, r})];
                res_nnz += left * right;
              }
              if (res_nnz != 0) {
                NNZ<float> nnz(res_nnz, CoOrdinate({i, q, j, r}));
                ground_truth.get_nonzeros().push_back(nnz);
              }
            }
          }
        }
    }
    // std::cout<<"ground truth nnz count:
    // "<<ground_truth.get_size()<<std::endl;
    EXPECT_EQ(result.compute_nnz_count(), ground_truth.get_size());
    EXPECT_EQ(result_parallel.compute_nnz_count(), ground_truth.get_size());

    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    FastccTensor<float> result_tensor = result.to_tensor();
    result_tensor._infer_dimensionality();
    result_tensor._infer_shape();
    result_tensor.sort_nnz();
    FastccTensor<float> result_tensor_parallel = result_parallel.to_tensor();
    result_tensor_parallel._infer_dimensionality();
    result_tensor_parallel._infer_shape();
    result_tensor_parallel.sort_nnz();
    EXPECT_EQ(result_tensor, ground_truth);
    EXPECT_EQ(result_tensor_parallel, ground_truth);
}

TEST_F(FastccTensorMultiplyTest, CETileIndexedMultiply) {
    CoOrdinate left_contr({1});
    CoOrdinate left_external({0, 2});
    CoOrdinate right_contr({1});
    CoOrdinate right_external({0, 2});

    // Call fastcc_multiply method
    ListTensor<float> result = this->left_tensor->multiply_3d<float>(
        *this->right_tensor, CoOrdinate({}), left_contr, left_external,
        CoOrdinate({}), right_contr, right_external);
    GroupedTensor<ListTensor<float>> grouped_result(4, BoundedPosition({0})); 
    TileIndexedTensor<float> tile_left(*this->left_tensor, left_contr, 8);
    TileIndexedTensor<float> tile_right(*this->right_tensor, right_contr, 8);
    BoundedCoordinate sample_left = this->left_tensor->get_nonzeros()
                                          .front()
                                          .get_coords()
                                          .remove(left_contr)
                                          .get_bounded();
    BoundedCoordinate sample_right = this->right_tensor->get_nonzeros()
                                         .front()
                                         .get_coords()
                                         .remove(right_contr)
                                         .get_bounded();
    grouped_result.fastcc_mac<float>(tile_left, tile_right, sample_left, sample_right);
    ListTensor<float> result_flattened = ListTensor<float>(grouped_result);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 4);
    EXPECT_EQ(result_flattened.get_dimensionality(), 4);
    FastccTensor<float> ground_truth(100);
    for (int i = 0; i < I; i++) {
        for (int j = 0; j < J; j++) {
          for (int q = 0; q < Q; q++) {
            for (int r = 0; r < R; r++) {
              auto res_nnz = 0.0;
              for (int p = 0; p < P; p++) {
                auto left = (*this->left_tensor)[CoOrdinate({i, p, q})];
                auto right = (*this->right_tensor)[CoOrdinate({j, p, r})];
                res_nnz += left * right;
              }
              if (res_nnz != 0) {
                NNZ<float> nnz(res_nnz, CoOrdinate({i, q, j, r}));
                ground_truth.get_nonzeros().push_back(nnz);
              }
            }
          }
        }
    }
    EXPECT_EQ(result.compute_nnz_count(), ground_truth.get_size());
    EXPECT_EQ(result_flattened.compute_nnz_count(), ground_truth.get_size());

    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    FastccTensor<float> result_tensor = result.to_tensor();
    result_tensor._infer_dimensionality();
    result_tensor._infer_shape();
    result_tensor.sort_nnz();
    FastccTensor<float> result_tensor_parallel = result_flattened.to_tensor();
    result_tensor_parallel._infer_dimensionality();
    result_tensor_parallel._infer_shape();
    result_tensor_parallel.sort_nnz();
    EXPECT_EQ(result_tensor, ground_truth);
    EXPECT_EQ(result_tensor_parallel, ground_truth);
}

TEST_F(FastccTensorMultiplyTest, CETileIndexedMultiply_Parallel) {
    CoOrdinate left_contr({1});
    CoOrdinate left_external({0, 2});
    CoOrdinate right_contr({1});
    CoOrdinate right_external({0, 2});

    // Call fastcc_multiply method
    ListTensor<float> result = this->left_tensor->multiply_3d_parallel<float>(
        *this->right_tensor, CoOrdinate({}), left_contr, left_external,
        CoOrdinate({}), right_contr, right_external);
    GroupedTensor<ListTensor<float>> grouped_result(4, BoundedPosition({0})); 
    TileIndexedTensor<float> tile_left(*this->left_tensor, left_contr, 8);
    TileIndexedTensor<float> tile_right(*this->right_tensor, right_contr, 8);
    BoundedCoordinate sample_left = this->left_tensor->get_nonzeros()
                                          .front()
                                          .get_coords()
                                          .remove(left_contr)
                                          .get_bounded();
    BoundedCoordinate sample_right = this->right_tensor->get_nonzeros()
                                         .front()
                                         .get_coords()
                                         .remove(right_contr)
                                         .get_bounded();
    grouped_result.fastcc_mac_parallel<float>(tile_left, tile_right, sample_left, sample_right);
    ListTensor<float> result_flattened = ListTensor<float>(grouped_result);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 4);
    EXPECT_EQ(result_flattened.get_dimensionality(), 4);
    FastccTensor<float> ground_truth(100);
    for (int i = 0; i < I; i++) {
        for (int j = 0; j < J; j++) {
          for (int q = 0; q < Q; q++) {
            for (int r = 0; r < R; r++) {
              auto res_nnz = 0.0;
              for (int p = 0; p < P; p++) {
                auto left = (*this->left_tensor)[CoOrdinate({i, p, q})];
                auto right = (*this->right_tensor)[CoOrdinate({j, p, r})];
                res_nnz += left * right;
              }
              if (res_nnz != 0) {
                NNZ<float> nnz(res_nnz, CoOrdinate({i, q, j, r}));
                ground_truth.get_nonzeros().push_back(nnz);
              }
            }
          }
        }
    }
    EXPECT_EQ(result.compute_nnz_count(), ground_truth.get_size());
    EXPECT_EQ(result_flattened.compute_nnz_count(), ground_truth.get_size());

    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    FastccTensor<float> result_tensor = result.to_tensor();
    result_tensor._infer_dimensionality();
    result_tensor._infer_shape();
    result_tensor.sort_nnz();
    FastccTensor<float> result_tensor_parallel = result_flattened.to_tensor();
    result_tensor_parallel._infer_dimensionality();
    result_tensor_parallel._infer_shape();
    result_tensor_parallel.sort_nnz();
    EXPECT_EQ(result_tensor, ground_truth);
    EXPECT_EQ(result_tensor_parallel, ground_truth);
}

TEST_F(FastccTensorMultiplyTest, CETileIndexedTiledResultMultiply) {
    CoOrdinate left_contr({1});
    CoOrdinate left_external({0, 2});
    CoOrdinate right_contr({1});
    CoOrdinate right_external({0, 2});

    // Call fastcc_multiply method
    ListTensor<float> result = this->left_tensor->multiply_3d<float>(
        *this->right_tensor, CoOrdinate({}), left_contr, left_external,
        CoOrdinate({}), right_contr, right_external);
    TileIndexedTensor<float> tiled_result;
    TileIndexedTensor<float> tile_left(*this->left_tensor, left_contr, 8);
    TileIndexedTensor<float> tile_right(*this->right_tensor, right_contr, 8);
    BoundedCoordinate sample_left = this->left_tensor->get_nonzeros()
                                          .front()
                                          .get_coords()
                                          .remove(left_contr)
                                          .get_bounded();
    BoundedCoordinate sample_right = this->right_tensor->get_nonzeros()
                                         .front()
                                         .get_coords()
                                         .remove(right_contr)
                                         .get_bounded();
    tiled_result.fastcc_mac<float>(tile_left, tile_right, BoundedPosition({0}), 8);
    ListTensor<float> result_flattened = ListTensor<float>(tiled_result);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 4);
    EXPECT_EQ(result_flattened.get_dimensionality(), 4);
    FastccTensor<float> ground_truth(100);
    for (int i = 0; i < I; i++) {
        for (int j = 0; j < J; j++) {
          for (int q = 0; q < Q; q++) {
            for (int r = 0; r < R; r++) {
              auto res_nnz = 0.0;
              for (int p = 0; p < P; p++) {
                auto left = (*this->left_tensor)[CoOrdinate({i, p, q})];
                auto right = (*this->right_tensor)[CoOrdinate({j, p, r})];
                res_nnz += left * right;
              }
              if (res_nnz != 0) {
                NNZ<float> nnz(res_nnz, CoOrdinate({i, q, j, r}));
                ground_truth.get_nonzeros().push_back(nnz);
              }
            }
          }
        }
    }
    EXPECT_EQ(result.compute_nnz_count(), ground_truth.get_size());
    EXPECT_EQ(result_flattened.compute_nnz_count(), ground_truth.get_size());

    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    FastccTensor<float> result_tensor = result.to_tensor();
    result_tensor._infer_dimensionality();
    result_tensor._infer_shape();
    result_tensor.sort_nnz();
    FastccTensor<float> result_tensor_parallel = result_flattened.to_tensor();
    result_tensor_parallel._infer_dimensionality();
    result_tensor_parallel._infer_shape();
    result_tensor_parallel.sort_nnz();
    EXPECT_EQ(result_tensor, ground_truth);
    EXPECT_EQ(result_tensor_parallel, ground_truth);
}

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 4);
    EXPECT_EQ(result_flattened.get_dimensionality(), 4);
    FastccTensor<float> ground_truth(100);
    for (int i = 0; i < I; i++) {
        for (int j = 0; j < J; j++) {
          for (int q = 0; q < Q; q++) {
            for (int r = 0; r < R; r++) {
              auto res_nnz = 0.0;
              for (int p = 0; p < P; p++) {
                auto left = (*this->left_tensor)[CoOrdinate({i, p, q})];
                auto right = (*this->right_tensor)[CoOrdinate({j, p, r})];
                res_nnz += left * right;
              }
              if (res_nnz != 0) {
                NNZ<float> nnz(res_nnz, CoOrdinate({i, q, j, r}));
                ground_truth.get_nonzeros().push_back(nnz);
              }
            }
          }
        }
    }
    EXPECT_EQ(result.compute_nnz_count(), ground_truth.get_size());
    EXPECT_EQ(result_flattened.compute_nnz_count(), ground_truth.get_size());

    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    FastccTensor<float> result_tensor = result.to_tensor();
    result_tensor._infer_dimensionality();
    result_tensor._infer_shape();
    result_tensor.sort_nnz();
    FastccTensor<float> result_tensor_parallel = result_flattened.to_tensor();
    result_tensor_parallel._infer_dimensionality();
    result_tensor_parallel._infer_shape();
    result_tensor_parallel.sort_nnz();
    EXPECT_EQ(result_tensor, ground_truth);
    EXPECT_EQ(result_tensor_parallel, ground_truth);
}

TEST_F(FastccTensorMultiplyTest, TileIndexedTensorFlatten) {
    TileIndexedTensor<float> tile_left(*this->left_tensor, {2}, 8);
    ListTensor<float> flattened = ListTensor<float>(tile_left);
    EXPECT_EQ(flattened.get_dimensionality(), this->left_tensor->get_dimensionality());
    EXPECT_EQ(flattened.compute_nnz_count(), this->left_tensor->get_nonzeros().size());
    FastccTensor<float> flattened_tensor = flattened.to_tensor();
    flattened_tensor.sort_nnz();
    flattened_tensor._infer_dimensionality();
    flattened_tensor._infer_shape();
    this->left_tensor->_infer_dimensionality();
    this->left_tensor->_infer_shape();
    this->left_tensor->sort_nnz();
    EXPECT_EQ(flattened_tensor, *(this->left_tensor));
}

TEST_F(FastccTensorMultiplyTest, CETileIndexedTiledMultiply) {
    CoOrdinate left_contr({1});
    CoOrdinate left_external({0, 2});
    CoOrdinate right_contr({1});
    CoOrdinate right_external({0, 2});

    // Call fastcc_multiply method
    ListTensor<float> result = this->left_tensor->multiply_3d<float>(
        *this->right_tensor, CoOrdinate({}), left_contr, left_external,
        CoOrdinate({}), right_contr, right_external);
    GroupedTensor<TileIndexedTensor<float>> grouped_result(4, BoundedPosition({0})); 
    TileIndexedTensor<float> tile_left(*this->left_tensor, left_contr, 8);
    TileIndexedTensor<float> tile_right(*this->right_tensor, right_contr, 8);
    BoundedCoordinate sample_left = this->left_tensor->get_nonzeros()
                                          .front()
                                          .get_coords()
                                          .remove(left_contr)
                                          .get_bounded();
    BoundedCoordinate sample_right = this->right_tensor->get_nonzeros()
                                         .front()
                                         .get_coords()
                                         .remove(right_contr)
                                         .get_bounded();
    grouped_result.fastcc_mac<float>(tile_left, tile_right, sample_left, sample_right, 4, BoundedPosition({0}), BoundedPosition({1}));
    ListTensor<float> result_flattened = ListTensor<float>(grouped_result);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 4);
    EXPECT_EQ(result_flattened.get_dimensionality(), 4);
    FastccTensor<float> ground_truth(100);
    for (int i = 0; i < I; i++) {
        for (int j = 0; j < J; j++) {
          for (int q = 0; q < Q; q++) {
            for (int r = 0; r < R; r++) {
              auto res_nnz = 0.0;
              for (int p = 0; p < P; p++) {
                auto left = (*this->left_tensor)[CoOrdinate({i, p, q})];
                auto right = (*this->right_tensor)[CoOrdinate({j, p, r})];
                res_nnz += left * right;
              }
              if (res_nnz != 0) {
                NNZ<float> nnz(res_nnz, CoOrdinate({i, q, j, r}));
                ground_truth.get_nonzeros().push_back(nnz);
              }
            }
          }
        }
    }
    EXPECT_EQ(result.compute_nnz_count(), ground_truth.get_size());
    EXPECT_EQ(result_flattened.compute_nnz_count(), ground_truth.get_size());

    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    FastccTensor<float> result_tensor = result.to_tensor();
    result_tensor._infer_dimensionality();
    result_tensor._infer_shape();
    result_tensor.sort_nnz();
    FastccTensor<float> result_tensor_parallel = result_flattened.to_tensor();
    result_tensor_parallel._infer_dimensionality();
    result_tensor_parallel._infer_shape();
    result_tensor_parallel.sort_nnz();
    EXPECT_EQ(result_tensor, ground_truth);
    EXPECT_EQ(result_tensor_parallel, ground_truth);
}

TEST_F(FastccTensorMultiplyTest, CETileIndexedTiledMultiply_Parallel) {
    CoOrdinate left_contr({1});
    CoOrdinate left_external({0, 2});
    CoOrdinate right_contr({1});
    CoOrdinate right_external({0, 2});

    // Call fastcc_multiply method
    ListTensor<float> result = this->left_tensor->multiply_3d_parallel<float>(
        *this->right_tensor, CoOrdinate({}), left_contr, left_external,
        CoOrdinate({}), right_contr, right_external);
    GroupedTensor<TileIndexedTensor<float>> grouped_result(4, BoundedPosition({0})); 
    TileIndexedTensor<float> tile_left(*this->left_tensor, left_contr, 8);
    TileIndexedTensor<float> tile_right(*this->right_tensor, right_contr, 8);
    BoundedCoordinate sample_left = this->left_tensor->get_nonzeros()
                                          .front()
                                          .get_coords()
                                          .remove(left_contr)
                                          .get_bounded();
    BoundedCoordinate sample_right = this->right_tensor->get_nonzeros()
                                         .front()
                                         .get_coords()
                                         .remove(right_contr)
                                         .get_bounded();
    grouped_result.fastcc_mac_parallel<float>(tile_left, tile_right, sample_left, sample_right, 4, BoundedPosition({0}), BoundedPosition({1}));
    ListTensor<float> result_flattened = ListTensor<float>(grouped_result);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 4);
    EXPECT_EQ(result_flattened.get_dimensionality(), 4);
    FastccTensor<float> ground_truth(100);
    for (int i = 0; i < I; i++) {
        for (int j = 0; j < J; j++) {
          for (int q = 0; q < Q; q++) {
            for (int r = 0; r < R; r++) {
              auto res_nnz = 0.0;
              for (int p = 0; p < P; p++) {
                auto left = (*this->left_tensor)[CoOrdinate({i, p, q})];
                auto right = (*this->right_tensor)[CoOrdinate({j, p, r})];
                res_nnz += left * right;
              }
              if (res_nnz != 0) {
                NNZ<float> nnz(res_nnz, CoOrdinate({i, q, j, r}));
                ground_truth.get_nonzeros().push_back(nnz);
              }
            }
          }
        }
    }
    EXPECT_EQ(result.compute_nnz_count(), ground_truth.get_size());
    EXPECT_EQ(result_flattened.compute_nnz_count(), ground_truth.get_size());

    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    FastccTensor<float> result_tensor = result.to_tensor();
    result_tensor._infer_dimensionality();
    result_tensor._infer_shape();
    result_tensor.sort_nnz();
    FastccTensor<float> result_tensor_parallel = result_flattened.to_tensor();
    result_tensor_parallel._infer_dimensionality();
    result_tensor_parallel._infer_shape();
    result_tensor_parallel.sort_nnz();
    EXPECT_EQ(result_tensor, ground_truth);
    EXPECT_EQ(result_tensor_parallel, ground_truth);
}

TEST_F(FastccTensorMultiplyTest, SmallListTensorFastccMultiply) {
    CoOrdinate left_contr({1});
    CoOrdinate right_contr({1});

    // Call fastcc_multiply method
    ListTensor<float> left_list_tensor = ListTensor<float>(*this->left_tensor);
    ListTensor<float> right_list_tensor = ListTensor<float>(*this->right_tensor);
    ListTensor<float> result = left_list_tensor.fastcc_multiply<float>(right_list_tensor, left_contr, right_contr, 1024);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 4);
    FastccTensor<float> ground_truth(100);
    for (int i = 0; i < I; i++) {
        for (int j = 0; j < J; j++) {
          for (int q = 0; q < Q; q++) {
            for (int r = 0; r < R; r++) {
              auto res_nnz = 0.0;
              for (int p = 0; p < P; p++) {
                auto left = (*this->left_tensor)[CoOrdinate({i, p, q})];
                auto right = (*this->right_tensor)[CoOrdinate({j, p, r})];
                res_nnz += left * right;
              }
              if (res_nnz != 0) {
                NNZ<float> nnz(res_nnz, CoOrdinate({i, q, j, r}));
                ground_truth.get_nonzeros().push_back(nnz);
              }
            }
          }
        }
    }
    //std::cout<<"ground truth nnz count: "<<ground_truth.get_size()<<std::endl;
    EXPECT_EQ(result.compute_nnz_count(), ground_truth.get_size());

    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    FastccTensor<float> result_tensor = result.to_tensor();
    result_tensor._infer_dimensionality();
    result_tensor._infer_shape();
    result_tensor.sort_nnz();
    EXPECT_EQ(result_tensor, ground_truth);
}

TEST_F(FastccTensorMultiplyTest, SmallTensorFastccMultiply) {
    CoOrdinate left_contr({1});
    CoOrdinate right_contr({1});

    // Call fastcc_multiply method
    ListTensor<float> result = this->left_tensor->fastcc_multiply<float>(*this->right_tensor, left_contr, right_contr);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 4);
    FastccTensor<float> ground_truth(100);
    for (int i = 0; i < I; i++) {
        for (int j = 0; j < J; j++) {
          for (int q = 0; q < Q; q++) {
            for (int r = 0; r < R; r++) {
              auto res_nnz = 0.0;
              for (int p = 0; p < P; p++) {
                auto left = (*this->left_tensor)[CoOrdinate({i, p, q})];
                auto right = (*this->right_tensor)[CoOrdinate({j, p, r})];
                res_nnz += left * right;
              }
              if (res_nnz != 0) {
                NNZ<float> nnz(res_nnz, CoOrdinate({i, q, j, r}));
                ground_truth.get_nonzeros().push_back(nnz);
              }
            }
          }
        }
    }
    //std::cout<<"ground truth nnz count: "<<ground_truth.get_size()<<std::endl;
    EXPECT_EQ(result.compute_nnz_count(), ground_truth.get_size());

    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    FastccTensor<float> result_tensor = result.to_tensor();
    result_tensor._infer_dimensionality();
    result_tensor._infer_shape();
    result_tensor.sort_nnz();
    EXPECT_EQ(result_tensor, ground_truth);
}

class DLPNOBatchMultiplyTest : public ::testing::Test {
    // Run X(b, l, c) * Y(b, r, c) -> Z(b, l, r)
  protected:
    void SetUp() override {
        std::vector<CoOrdinate> x_cords;
        for(int b = 0; b < B; b++) {
            for(int l = 0; l < L; l++) {
                for(int c = 0; c < C; c++) {
                    if ((b * L * C + l * C + c) % 5 == 0) {
                        x_cords.push_back(CoOrdinate({b, l, c}));
                    }
                }
            }
        }
        left_tensor = new FastccTensor<float>(x_cords.begin(), x_cords.end());
        std::vector<CoOrdinate> y_cords;
        for(int b = 0; b < B; b++) {
            for(int r = 0; r < R; r++) {
                for(int c = 0; c < C; c++) {
                    if ((b * R * C + r * C + c) % 7 == 0) {
                        y_cords.push_back(CoOrdinate({b, r, c}));
                    }
                }
            }
        }
        right_tensor = new FastccTensor<float>(y_cords.begin(), y_cords.end());
        left_tensor->_infer_dimensionality();
        left_tensor->_infer_shape();
        right_tensor->_infer_dimensionality();
        right_tensor->_infer_shape();
    }

    void TearDown() override {
        delete left_tensor;
        delete right_tensor;
    }

    const int B = 17, L = 18, C = 19, R = 20;
    FastccTensor<float> *left_tensor;
    FastccTensor<float> *right_tensor;
};

TEST_F(DLPNOBatchMultiplyTest, ListTensorBCEMultiply){
    BoundedPosition left_batch({0});
    BoundedPosition left_contr({2});
    BoundedPosition left_external({1});
    BoundedPosition right_batch({0});
    BoundedPosition right_contr({2});
    BoundedPosition right_external({1});
    ListTensor<float> left_list_tensor = ListTensor<float>(*this->left_tensor);
    left_list_tensor.set_shape(this->left_tensor->get_shape_ref());
    ListTensor<float> right_list_tensor = ListTensor<float>(*this->right_tensor);
    right_list_tensor.set_shape(this->right_tensor->get_shape_ref());
    ListTensor<float> result = left_list_tensor.multiply_3d<float>(
        right_list_tensor, left_batch, left_contr, left_external,
        right_batch, right_contr, right_external);
    EXPECT_EQ(result.get_dimensionality(), 3);
    FastccTensor<float> ground_truth(100);
    for (int b = 0; b < B; b++) {
        for (int l = 0; l < L; l++) {
            for (int r = 0; r < R; r++) {
                auto res_nnz = 0.0;
                for (int c = 0; c < C; c++) {
                    auto left = (*this->left_tensor)[CoOrdinate({b, l, c})];
                    auto right = (*this->right_tensor)[CoOrdinate({b, r, c})];
                    res_nnz += left * right;
                }
                if (res_nnz != 0.0) {
                    NNZ<float> nnz(res_nnz, CoOrdinate({b, l, r}));
                    ground_truth.get_nonzeros().push_back(nnz);
                }
            }
        }
    }
    EXPECT_EQ(result.compute_nnz_count(), ground_truth.get_size());
    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    FastccTensor<float> result_tensor = result.to_tensor();
    result_tensor._infer_dimensionality();
    result_tensor._infer_shape();
    result_tensor.sort_nnz();
    EXPECT_EQ(result_tensor, ground_truth);
}

TEST_F(DLPNOBatchMultiplyTest, ListTensorBCEMultiply_Parallel){
    BoundedPosition left_batch({0});
    BoundedPosition left_contr({2});
    BoundedPosition left_external({1});
    BoundedPosition right_batch({0});
    BoundedPosition right_contr({2});
    BoundedPosition right_external({1});
    ListTensor<float> left_list_tensor = ListTensor<float>(*this->left_tensor);
    left_list_tensor.set_shape(this->left_tensor->get_shape_ref());
    ListTensor<float> right_list_tensor = ListTensor<float>(*this->right_tensor);
    right_list_tensor.set_shape(this->right_tensor->get_shape_ref());
    ListTensor<float> result = left_list_tensor.multiply_3d_parallel<float>(
        right_list_tensor, left_batch, left_contr, left_external,
        right_batch, right_contr, right_external);
    EXPECT_EQ(result.get_dimensionality(), 3);
    FastccTensor<float> ground_truth(100);
    for (int b = 0; b < B; b++) {
        for (int l = 0; l < L; l++) {
            for (int r = 0; r < R; r++) {
                auto res_nnz = 0.0;
                for (int c = 0; c < C; c++) {
                    auto left = (*this->left_tensor)[CoOrdinate({b, l, c})];
                    auto right = (*this->right_tensor)[CoOrdinate({b, r, c})];
                    res_nnz += left * right;
                }
                if (res_nnz != 0.0) {
                    NNZ<float> nnz(res_nnz, CoOrdinate({b, l, r}));
                    ground_truth.get_nonzeros().push_back(nnz);
                }
            }
        }
    }
    EXPECT_EQ(result.compute_nnz_count(), ground_truth.get_size());
    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    FastccTensor<float> result_tensor = result.to_tensor();
    result_tensor._infer_dimensionality();
    result_tensor._infer_shape();
    result_tensor.sort_nnz();
    EXPECT_EQ(result_tensor, ground_truth);
}




TEST_F(DLPNOBatchMultiplyTest, BCEMultiply){
    CoOrdinate left_batch({0});
    CoOrdinate left_contr({2});
    CoOrdinate left_external({1});
    CoOrdinate right_batch({0});
    CoOrdinate right_contr({2});
    CoOrdinate right_external({1});
    ListTensor<float> result = this->left_tensor->multiply_3d<float>(
        *this->right_tensor, left_batch, left_contr, left_external,
        right_batch, right_contr, right_external);
    ListTensor<float> result_parallel = this->left_tensor->multiply_3d_parallel<float>(
        *this->right_tensor, left_batch, left_contr, left_external,
        right_batch, right_contr, right_external);
    EXPECT_EQ(result.get_dimensionality(), 3);
    EXPECT_EQ(result_parallel.get_dimensionality(), 3);
    FastccTensor<float> ground_truth(100);
    for (int b = 0; b < B; b++) {
        for (int l = 0; l < L; l++) {
            for (int r = 0; r < R; r++) {
                auto res_nnz = 0.0;
                for (int c = 0; c < C; c++) {
                    auto left = (*this->left_tensor)[CoOrdinate({b, l, c})];
                    auto right = (*this->right_tensor)[CoOrdinate({b, r, c})];
                    res_nnz += left * right;
                }
                if (res_nnz != 0.0) {
                    NNZ<float> nnz(res_nnz, CoOrdinate({b, l, r}));
                    ground_truth.get_nonzeros().push_back(nnz);
                }
            }
        }
    }
    EXPECT_EQ(result.compute_nnz_count(), ground_truth.get_size());
    EXPECT_EQ(result_parallel.compute_nnz_count(), ground_truth.get_size());
    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    FastccTensor<float> result_tensor = result.to_tensor();
    result_tensor._infer_dimensionality();
    result_tensor._infer_shape();
    result_tensor.sort_nnz();
    FastccTensor<float> result_tensor_parallel = result_parallel.to_tensor();
    result_tensor_parallel._infer_dimensionality();
    result_tensor_parallel._infer_shape();
    result_tensor_parallel.sort_nnz();
    EXPECT_EQ(result_tensor, ground_truth);
    EXPECT_EQ(result_tensor_parallel, ground_truth);
}

TEST_F(DLPNOBatchMultiplyTest, BEMultiply){
    CoOrdinate left_batch({0});
    CoOrdinate left_contr({});
    CoOrdinate left_external({1, 2});
    CoOrdinate right_batch({0});
    CoOrdinate right_contr({});
    CoOrdinate right_external({1, 2});
    ListTensor<float> result = this->left_tensor->multiply_3d<float>(
        *this->right_tensor, left_batch, left_contr, left_external,
        right_batch, right_contr, right_external);
    ListTensor<float> result_parallel = this->left_tensor->multiply_3d_parallel<float>(
        *this->right_tensor, left_batch, left_contr, left_external,
        right_batch, right_contr, right_external);
    EXPECT_EQ(result.get_dimensionality(), 5);
    EXPECT_EQ(result_parallel.get_dimensionality(), 5);
    FastccTensor<float> ground_truth(100);
    for (int b = 0; b < B; b++) {
        for (int l = 0; l < L; l++) {
            for (int r = 0; r < R; r++) {
                for (int c1 = 0; c1 < C; c1++) {
                    for (int c2 = 0; c2 < C; c2++) {
                        auto left =
                            (*this->left_tensor)[CoOrdinate({b, l, c1})];
                        auto right =
                            (*this->right_tensor)[CoOrdinate({b, r, c2})];
                        if (left * right != 0.0) {
                          NNZ<float> nnz(left * right,
                                         CoOrdinate({b, l, c1, r, c2}));
                          ground_truth.get_nonzeros().push_back(nnz);
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(result.compute_nnz_count(), ground_truth.get_size());
    EXPECT_EQ(result_parallel.compute_nnz_count(), ground_truth.get_size());
    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    FastccTensor<float> result_tensor = result.to_tensor();
    result_tensor._infer_dimensionality();
    result_tensor._infer_shape();
    result_tensor.sort_nnz();
    FastccTensor<float> result_tensor_parallel = result.to_tensor();
    result_tensor_parallel._infer_dimensionality();
    result_tensor_parallel._infer_shape();
    result_tensor_parallel.sort_nnz();
    EXPECT_EQ(result_tensor, ground_truth);
    EXPECT_EQ(result_tensor_parallel, ground_truth);


}
class DLPNO2DMultiplyTest : public ::testing::Test {
    // Run cases with 2D inputs
    // R(b) = X(b, c) * Y(b, c)
  protected:
    void SetUp() override {
        std::vector<CoOrdinate> x_cords;
        for (int b = 0; b < B; b++) {
            for (int c = 0; c < C; c++) {
                if ((b * C + c) % 5 == 0) {
                    x_cords.push_back(CoOrdinate({b, c}));
                }
            }
        }
        left_tensor = new FastccTensor<float>(x_cords.begin(), x_cords.end());
        left_tensor->_infer_dimensionality();
        left_tensor->_infer_shape();
    }

    void TearDown() override {
        delete left_tensor;
    }

    const int C = 18, B = 20;
    FastccTensor<float> *left_tensor;
};

TEST_F(DLPNO2DMultiplyTest, BCMultiply){
    //R(b) = X(b, c) * Y(b, c)
    CoOrdinate left_batch({0});
    CoOrdinate left_contr({1});
    CoOrdinate left_external({});
    CoOrdinate right_batch({0});
    CoOrdinate right_contr({1});
    CoOrdinate right_external({});
    ListTensor<float> result = this->left_tensor->multiply_3d<float>(
        *this->left_tensor, left_batch, left_contr, left_external,
        right_batch, right_contr, right_external);
    EXPECT_EQ(result.get_dimensionality(), 1);
    ListTensor<float> result_parallel = this->left_tensor->multiply_3d_parallel<float>(
        *this->left_tensor, left_batch, left_contr, left_external,
        right_batch, right_contr, right_external);
    EXPECT_EQ(result_parallel.get_dimensionality(), 1);
    FastccTensor<float> ground_truth(10);
    for (int b = 0; b < B; b++) {
        auto res_nnz = 0.0;
        for (int c = 0; c < C; c++) {
            auto left = (*this->left_tensor)[CoOrdinate({b, c})];
            auto right = (*this->left_tensor)[CoOrdinate({b, c})];
            res_nnz += left * right;
        }
        if (res_nnz != 0.0) {
            NNZ<float> nnz(res_nnz, CoOrdinate({b}));
            ground_truth.get_nonzeros().push_back(nnz);
        }
    }
    EXPECT_EQ(result.compute_nnz_count(), ground_truth.get_size());
    EXPECT_EQ(result_parallel.compute_nnz_count(), ground_truth.get_size());
    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    FastccTensor<float> result_tensor = result.to_tensor();
    result_tensor._infer_dimensionality();
    result_tensor._infer_shape();
    result_tensor.sort_nnz();
    FastccTensor<float> result_tensor_parallel = result_parallel.to_tensor();
    result_tensor_parallel._infer_dimensionality();
    result_tensor_parallel._infer_shape();
    result_tensor_parallel.sort_nnz();
    EXPECT_EQ(result_tensor, ground_truth);
    EXPECT_EQ(result_tensor_parallel, ground_truth);
}


class DLPNO1DMultiplyTest : public ::testing::Test {
    // Run cases with 1D inputs
  protected:
    void SetUp() override {
        std::vector<CoOrdinate> x_cords;
        for (int r = 0; r < R; r++) {
            if (r % 5 == 0) {
                x_cords.push_back(CoOrdinate({r}));
            }
        }
        left_tensor = new FastccTensor<float>(x_cords.begin(), x_cords.end());
        std::vector<CoOrdinate> y_cords;
        for (int l = 0; l < L; l++) {
            if (l % 7 == 0) {
                y_cords.push_back(CoOrdinate({l}));
            }
        }
        right_tensor = new FastccTensor<float>(y_cords.begin(), y_cords.end());
        left_tensor->_infer_dimensionality();
        left_tensor->_infer_shape();
        right_tensor->_infer_dimensionality();
        right_tensor->_infer_shape();
    }

    void TearDown() override {
        delete left_tensor;
        delete right_tensor;
    }

    const int L = 18, R = 20;
    FastccTensor<float> *left_tensor;
    FastccTensor<float> *right_tensor;
};

TEST_F(DLPNO1DMultiplyTest, EMultiply){
    //R(l, r) = X(l) * Y(r)
    CoOrdinate left_batch({});
    CoOrdinate left_contr({});
    CoOrdinate left_external({0});
    CoOrdinate right_batch({});
    CoOrdinate right_contr({});
    CoOrdinate right_external({0});
    ListTensor<float> result = this->left_tensor->multiply_3d<float>(
        *this->right_tensor, left_batch, left_contr, left_external,
        right_batch, right_contr, right_external);
    EXPECT_EQ(result.get_dimensionality(), 2);
    ListTensor<float> result_parallel = this->left_tensor->multiply_3d_parallel<float>(
        *this->right_tensor, left_batch, left_contr, left_external,
        right_batch, right_contr, right_external);
    EXPECT_EQ(result_parallel.get_dimensionality(), 2);
    FastccTensor<float> ground_truth(100);
    for (int l = 0; l < L; l++) {
        for (int r = 0; r < R; r++) {
            auto left = (*this->left_tensor)[CoOrdinate({l})];
            auto right = (*this->right_tensor)[CoOrdinate({r})];
            if (left * right != 0.0) {
                NNZ<float> nnz(left * right, CoOrdinate({l, r}));
                ground_truth.get_nonzeros().push_back(nnz);
            }
        }
    }
    EXPECT_EQ(result.compute_nnz_count(), ground_truth.get_size());
    EXPECT_EQ(result_parallel.compute_nnz_count(), ground_truth.get_size());
    ground_truth._infer_dimensionality();
    ground_truth._infer_shape();
    ground_truth.sort_nnz();
    FastccTensor<float> result_tensor = result.to_tensor();
    result_tensor._infer_dimensionality();
    result_tensor._infer_shape();
    result_tensor.sort_nnz();
    EXPECT_EQ(result_tensor, ground_truth);
FastccTensor<float> result_tensor_parallel = result_parallel.to_tensor();
    result_tensor_parallel._infer_dimensionality();
    result_tensor_parallel._infer_shape();
    result_tensor_parallel.sort_nnz();
    EXPECT_EQ(result_tensor_parallel, ground_truth);

}

