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
    }

    void TearDown() override {
        delete left_tensor;
        delete right_tensor;
    }

    Tensor<float>* left_tensor;
    Tensor<float>* right_tensor;
};

TEST_F(FastccMultiplyTest, ValidMultiplicationTest) {
    CoOrdinate left_contr({1});
    CoOrdinate right_contr({0});

    // Call fastcc_multiply method
    ListTensor<float> result = this->left_tensor->fastcc_multiply<float>(*this->right_tensor, left_contr, right_contr);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 2);
    EXPECT_EQ(result.compute_nnz_count(), 4);
}
