#include "contract.hpp"
#include <unordered_set>
#include "read.hpp"
#include "utils.hpp"
#include <chrono>
#include <gtest/gtest.h>
#include <vector>

class FastccMultiplyTest : public ::testing::Test {
protected:
    void SetUp() override {
        std::vector<CoOrdinate> positions = {
            CoOrdinate(std::vector<int>({0, 0})),
            CoOrdinate(std::vector<int>({0, 1})),
            CoOrdinate(std::vector<int>({1, 0})),
            CoOrdinate(std::vector<int>({1, 1}))
        };
        left_tensor = new Tensor<float>(positions.begin(), positions.end());
        left_tensor->_infer_shape();
        right_tensor = new Tensor<float>(positions.begin(), positions.end());
        right_tensor->_infer_shape();
        std::vector<CoOrdinate> sparse_cords;
        for (int i = 0; i < 100; i++) {
          for (int j = 0; j < 200; j++) {
            if ((i * 200 + j) % 7 == 0) {
              sparse_cords.push_back(CoOrdinate(std::vector<int>({i, j})));
            }
          }
        }
        big_matrix1 = new Tensor<float>(sparse_cords.begin(), sparse_cords.end());
        sparse_cords.clear();
        for (int i = 0; i < 200; i++) {
          for (int j = 0; j < 100; j++) {
            if ((i * 100 + j) % 14 == 0) {
              sparse_cords.push_back(CoOrdinate(std::vector<int>({i, j})));
            }
          }
        }
        big_matrix2 = new Tensor<float>(sparse_cords.begin(), sparse_cords.end());
    }

    void TearDown() override {
        delete left_tensor;
        delete right_tensor;
        delete big_matrix1;
        delete big_matrix2;
    }

    Tensor<float>* left_tensor;
    Tensor<float>* right_tensor;
    Tensor<float>* big_matrix1;
    Tensor<float>* big_matrix2;
};

TEST_F(FastccMultiplyTest, SmallGEMM) {
    CoOrdinate left_contr({1});
    CoOrdinate right_contr({0});

    // Call fastcc_multiply method
    ListTensor<float> result = this->left_tensor->fastcc_multiply<float>(*this->right_tensor, left_contr, right_contr);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 2);
    EXPECT_EQ(result.compute_nnz_count(), 4);
}

TEST_F(FastccMultiplyTest, BigandSparseGEMM){
    CoOrdinate left_contr({1});
    CoOrdinate right_contr({0});

    // Call fastcc_multiply method
    ListTensor<float> res_list = this->big_matrix1->fastcc_multiply<float>(*this->big_matrix2, left_contr, right_contr);
    Tensor<float> result = res_list.to_tensor();
    Tensor<float> ground_truth(100);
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
    ground_truth._infer_shape();
    ground_truth._infer_dimensionality();
    ground_truth.sort_nnz();
    result.sort_nnz();
    EXPECT_EQ(result, ground_truth);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 2);
}
