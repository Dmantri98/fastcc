#include "contract.hpp"
#include <unordered_set>
#include "read.hpp"
#include "utils.hpp"
#include <chrono>
#include <gtest/gtest.h>
#include <vector>

// Mock Tensor class to test the function, assuming Tensor has necessary constructors and methods
class MockTensor : public Tensor<float> {
public:
    MockTensor(std::vector<std::vector<float>> data) {
        // Populate the tensor with mock data
        this->data = data;
        this->dimensionality = data.size();
        this->shape = {static_cast<int>(data.size()), static_cast<int>(data[0].size())};
    }

    int get_dimensionality() const override {
        return dimensionality;
    }

    const std::vector<int>& get_shape_ref() const override {
        return shape;
    }

    std::vector<std::vector<float>> data;
    int dimensionality;
    std::vector<int> shape;
};

class FastccMultiplyTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Setup any common test data
        left_tensor = new MockTensor({
            {1.0f, 2.0f},
            {3.0f, 4.0f}
        });

        right_tensor = new MockTensor({
            {5.0f, 6.0f},
            {7.0f, 8.0f}
        });
    }

    void TearDown() override {
        delete left_tensor;
        delete right_tensor;
    }

    MockTensor* left_tensor;
    MockTensor* right_tensor;
};

TEST(FastccMultiplyTest, ValidMultiplicationTest) {
    CoOrdinate left_contr = ...; // Set valid coordinates
    CoOrdinate right_contr = ...; // Set valid coordinates

    // Call fastcc_multiply method
    auto result = left_tensor->fastcc_multiply(*right_tensor, left_contr, right_contr);

    // Check the dimensions of the result tensor
    EXPECT_EQ(result.get_dimensionality(), 2); // Assuming 2-dimensional result
    EXPECT_EQ(result.get_shape_ref().size(), 2); // Check for correct shape
    EXPECT_GT(result.compute_nnz_count(), 0); // Ensure the result has non-zero values
}

TEST(FastccMultiplyTest, EmptyTensorMultiplication) {
    MockTensor empty_tensor({});

    CoOrdinate left_contr = ...;
    CoOrdinate right_contr = ...;

    // Call fastcc_multiply with an empty tensor
    auto result = left_tensor->fastcc_multiply(empty_tensor, left_contr, right_contr);

    // Expect the result to be an empty tensor or error-handled correctly
    EXPECT_EQ(result.compute_nnz_count(), 0);
}

TEST(FastccMultiplyTest, MismatchedShapesTest) {
    // Set mismatched tensor shapes
    MockTensor mismatched_right_tensor({
        {5.0f, 6.0f}
    });

    CoOrdinate left_contr = ...;
    CoOrdinate right_contr = ...;

    // Call fastcc_multiply with mismatched tensor shapes
    try {
        auto result = left_tensor->fastcc_multiply(mismatched_right_tensor, left_contr, right_contr);
        FAIL() << "Expected exception due to shape mismatch";
    } catch (const std::exception& e) {
        EXPECT_STREQ(e.what(), "Shape mismatch between tensors");
    }
}

TEST(FastccMultiplyTest, TileSizeTest) {
    CoOrdinate left_contr = ...;
    CoOrdinate right_contr = ...;

    // Set a custom tile size for the multiplication
    int custom_tile_size = 50;

    // Call fastcc_multiply with custom tile size
    auto result = left_tensor->fastcc_multiply(*right_tensor, left_contr, right_contr, custom_tile_size);

    // Check that the result tensor has the correct non-zero values
    EXPECT_GT(result.compute_nnz_count(), 0);
}

TEST(FastccMultiplyTest, MatrixMultiplicationTest) {
    // Define matrix A (2x3)
    MockTensor A({
        {1.0f, 2.0f, 3.0f},
        {4.0f, 5.0f, 6.0f}
    });

    // Define matrix B (3x2)
    MockTensor B({
        {7.0f, 8.0f},
        {9.0f, 10.0f},
        {11.0f, 12.0f}
    });

    // Perform tensor contraction (matrix multiplication)
    MockTensor result = fastcc_multiply(A, B);

    // Expected result (2x2 matrix)
    std::vector<std::vector<float>> expected = {
        {58.0f, 64.0f},
        {139.0f, 154.0f}
    };

    // Check dimensions of the result
    EXPECT_EQ(result.rows, 2);
    EXPECT_EQ(result.cols, 2);

    // Check that the result matches the expected values
    for (int i = 0; i < result.rows; ++i) {
        for (int j = 0; j < result.cols; ++j) {
            EXPECT_FLOAT_EQ(result.data[i][j], expected[i][j]);
        }
    }
}


TEST(FastccMultiplyTest, ParallelExecutionTest) {
    CoOrdinate left_contr = ...;
    CoOrdinate right_contr = ...;

    // Create mock executors to track the number of workers or tasks executed
    MockExecutor mock_executor;

    // Replace executor in the fastcc_multiply function with mock executor
    auto result = left_tensor->fastcc_multiply(*right_tensor, left_contr, right_contr);

    // Verify that tasks are distributed properly (this would be mock-specific)
    EXPECT_GT(mock_executor.get_task_count(), 0);
}


