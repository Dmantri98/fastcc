#include "contract.hpp"
#include <unordered_set>
#include "read.hpp"
#include "utils.hpp"
#include <chrono>
#include <gtest/gtest.h>
#include <vector>
#include <random>

class ParallelMultiplyTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Setup code if needed
    }

    void TearDown() override {
        // Teardown code if needed
    }
    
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
};

TEST_F(ParallelMultiplyTest, SmallGEMM_Parallel) {
    std::vector<CoOrdinate> positions = {
        CoOrdinate(std::vector<int>({0, 0})),
        CoOrdinate(std::vector<int>({0, 1})),
        CoOrdinate(std::vector<int>({1, 0})),
        CoOrdinate(std::vector<int>({1, 1}))
    };
    FastccTensor<float> small_matrix1(positions.begin(), positions.end());
    small_matrix1._infer_dimensionality();
    small_matrix1._infer_shape();
    FastccTensor<float> small_matrix2(positions.begin(), positions.end());
    small_matrix2._infer_dimensionality();
    small_matrix2._infer_shape();

    ListTensor<float> list_left = small_matrix1;
    ListTensor<float> list_right = small_matrix2;

    // C(i, k) = A(i, j) * B(j, k)
    // Left: Batch={}, Contract={1}, Free={0} -> (i, j) -> j is contract, i is free. 
    // Wait, multiply_3d expects: Batch, Contract, Free.
    // If A is (i, j), and we want C(i, k).
    // A(i, j) * B(j, k)
    // Left: Free=i (dim 0), Contract=j (dim 1).
    // Right: Contract=j (dim 0), Free=k (dim 1).
    
    BoundedPosition left_batch({});
    BoundedPosition left_contr({1});
    BoundedPosition left_free({0});
    
    BoundedPosition right_batch({});
    BoundedPosition right_contr({0});
    BoundedPosition right_free({1});

    ListTensor<float> result = list_left.multiply_3d_parallel<float>(
        list_right, 
        left_batch, left_contr, left_free,
        right_batch, right_contr, right_free
    );

    // Result should be 2x2 matrix with all 2s (since inputs are all 1s)
    // 1*1 + 1*1 = 2
    
    EXPECT_EQ(result.get_dimensionality(), 2);
    EXPECT_EQ(result.compute_nnz_count(), 4);
    
    // Verify values
    FastccTensor<float> res_tensor = result.to_tensor();
    for(auto& nnz : res_tensor.get_nonzeros()) {
        EXPECT_FLOAT_EQ(nnz.get_data(), 2.0f);
    }
}

TEST_F(ParallelMultiplyTest, BigSparseGEMM_Parallel) {
    // Create 100x100 matrices with some sparsity
    int shape[] = {100, 100};
    FastccTensor<float>* mat1 = create_random_tensor(2, shape, 0.1);
    FastccTensor<float>* mat2 = create_random_tensor(2, shape, 0.1);
    
    ListTensor<float> list1 = *mat1;
    ListTensor<float> list2 = *mat2;
    
    BoundedPosition left_batch({});
    BoundedPosition left_contr({1});
    BoundedPosition left_free({0});
    
    BoundedPosition right_batch({});
    BoundedPosition right_contr({0});
    BoundedPosition right_free({1});
    
    // Run Sequential
    ListTensor<float> res_seq = list1.multiply_3d<float>(
        list2,
        left_batch, left_contr, left_free,
        right_batch, right_contr, right_free
    );
    
    // Run Parallel
    ListTensor<float> res_par = list1.multiply_3d_parallel<float>(
        list2,
        left_batch, left_contr, left_free,
        right_batch, right_contr, right_free
    );
    
    FastccTensor<float> t_seq = res_seq.to_tensor();
    t_seq._infer_dimensionality();
    t_seq._infer_shape();
    FastccTensor<float> t_par = res_par.to_tensor();
    t_par._infer_dimensionality();
    t_par._infer_shape();
    
    t_seq.sort_nnz();
    t_par.sort_nnz();
    
    EXPECT_EQ(t_seq.get_nonzeros().size(), t_par.get_nonzeros().size());
    
    // Compare contents
    // Note: Floating point addition order might differ, so use near equality if needed.
    // But for integer inputs (1.0), it should be exact.
    // Wait, create_random_tensor puts 1.0s? No, it puts NNZ with default value?
    // FastccTensor constructor from coords puts 0? No, let's check.
    // In tests.cc: small_matrix1 = new FastccTensor<float>(positions.begin(), positions.end());
    // This constructor uses default value for float?
    // Let's check FastccTensor constructor in contract.hpp
    
    // It seems FastccTensor(It begin, It end) uses 1.0 or something?
    // Line 72 in contract.hpp (summarized) says "Make a tensor with just ones at given positions".
    // So yes, values are 1.0.
    
    EXPECT_EQ(t_seq, t_par);
    
    delete mat1;
    delete mat2;
}

TEST_F(ParallelMultiplyTest, BatchContraction_Parallel) {
    // A(b, i, k) * B(b, k, j) = C(b, i, j)
    // Batch: b (dim 0)
    // Contract: k (dim 2 for A, dim 1 for B)
    // Free: i (dim 1 for A), j (dim 2 for B)
    
    int shapeA[] = {5, 10, 10};
    int shapeB[] = {5, 10, 10};
    
    FastccTensor<float>* matA = create_random_tensor(3, shapeA, 0.2);
    FastccTensor<float>* matB = create_random_tensor(3, shapeB, 0.2);
    
    ListTensor<float> listA = *matA;
    ListTensor<float> listB = *matB;
    
    BoundedPosition left_batch({0});
    BoundedPosition left_contr({2});
    BoundedPosition left_free({1});
    
    BoundedPosition right_batch({0});
    BoundedPosition right_contr({1});
    BoundedPosition right_free({2});
    
    ListTensor<float> res_seq = listA.multiply_3d<float>(
        listB,
        left_batch, left_contr, left_free,
        right_batch, right_contr, right_free
    );
    
    ListTensor<float> res_par = listA.multiply_3d_parallel<float>(
        listB,
        left_batch, left_contr, left_free,
        right_batch, right_contr, right_free
    );
    
    FastccTensor<float> t_seq = res_seq.to_tensor();
    t_seq._infer_dimensionality();
    t_seq._infer_shape();
    FastccTensor<float> t_par = res_par.to_tensor();
    t_par._infer_dimensionality();
    t_par._infer_shape();
    
    t_seq.sort_nnz();
    t_par.sort_nnz();
    
    EXPECT_EQ(t_seq, t_par);
    
    delete matA;
    delete matB;
}

TEST_F(ParallelMultiplyTest, ComplexContraction_Parallel) {
    // A(b1, b2, i, k1, k2) * B(b1, b2, k2, k1, j) = C(b1, b2, i, j)
    // Batch: b1, b2 (0, 1)
    // Contract: k1, k2 (3, 4 for A; 3, 2 for B - wait order matters?)
    // multiply_3d expects contract dims to match in size/domain.
    // A: 0,1,2,3,4. B: 0,1,2,3,4.
    // Batch: {0, 1}
    // Contract: A{3, 4}, B{3, 2} -> This implies A_3 matches B_3, A_4 matches B_2?
    // The implementation gathers coordinates.
    // If we pass {3, 4} and {3, 2}, it gathers those dims.
    // It then linearizes them.
    // So (A_3, A_4) must match (B_3, B_2) in linearized space.
    // So A_3 size == B_3 size, A_4 size == B_2 size.
    
    int shapeA[] = {2, 2, 5, 4, 3}; // b1, b2, i, k1, k2
    int shapeB[] = {2, 2, 3, 4, 6}; // b1, b2, k2, k1, j
    // Wait, if A contract is {3, 4} -> (k1, k2) -> (4, 3)
    // B contract is {3, 2} -> (k1, k2) -> (4, 3)
    // So B dim 3 is k1 (size 4), B dim 2 is k2 (size 3).
    // Correct.
    
    FastccTensor<float>* matA = create_random_tensor(5, shapeA, 0.1);
    FastccTensor<float>* matB = create_random_tensor(5, shapeB, 0.1);
    
    ListTensor<float> listA = *matA;
    ListTensor<float> listB = *matB;
    
    BoundedPosition left_batch({0, 1});
    BoundedPosition left_contr({3, 4});
    BoundedPosition left_free({2});
    
    BoundedPosition right_batch({0, 1});
    BoundedPosition right_contr({3, 2});
    BoundedPosition right_free({4});
    
    ListTensor<float> res_seq = listA.multiply_3d<float>(
        listB,
        left_batch, left_contr, left_free,
        right_batch, right_contr, right_free
    );
    
    ListTensor<float> res_par = listA.multiply_3d_parallel<float>(
        listB,
        left_batch, left_contr, left_free,
        right_batch, right_contr, right_free
    );
    
    FastccTensor<float> t_seq = res_seq.to_tensor();
    t_seq._infer_dimensionality();
    t_seq._infer_shape();
    FastccTensor<float> t_par = res_par.to_tensor();
    t_par._infer_dimensionality();
    t_par._infer_shape();
    
    t_seq.sort_nnz();
    t_par.sort_nnz();
    
    EXPECT_EQ(t_seq, t_par);
    
    delete matA;
    delete matB;
}

TEST_F(ParallelMultiplyTest, OuterProduct_Parallel) {
    // A(i) * B(j) = C(i, j)
    // No contraction, no batch.
    
    std::vector<CoOrdinate> pos1 = { CoOrdinate(std::vector<int>({0})), CoOrdinate(std::vector<int>({1})) };
    std::vector<CoOrdinate> pos2 = { CoOrdinate(std::vector<int>({0})), CoOrdinate(std::vector<int>({1})) };
    
    FastccTensor<float> vec1(pos1.begin(), pos1.end());
    vec1._infer_dimensionality();
    vec1._infer_shape();
    FastccTensor<float> vec2(pos2.begin(), pos2.end());
    vec2._infer_dimensionality();
    vec2._infer_shape();
    
    ListTensor<float> list1 = vec1;
    ListTensor<float> list2 = vec2;
    
    BoundedPosition left_batch({});
    BoundedPosition left_contr({});
    BoundedPosition left_free({0});
    
    BoundedPosition right_batch({});
    BoundedPosition right_contr({});
    BoundedPosition right_free({0});
    
    ListTensor<float> res_par = list1.multiply_3d_parallel<float>(
        list2,
        left_batch, left_contr, left_free,
        right_batch, right_contr, right_free
    );
    
    // Result should be 2x2 matrix of 1s.
    EXPECT_EQ(res_par.compute_nnz_count(), 4);
    
    FastccTensor<float> t_par = res_par.to_tensor();
    t_par._infer_dimensionality();
    t_par._infer_shape();
    
    // Check values
    for(auto& nnz : t_par.get_nonzeros()) {
        EXPECT_FLOAT_EQ(nnz.get_data(), 1.0f);
    }
}

TEST_F(ParallelMultiplyTest, TileIndexedMultiply_Parallel) {
    int shape[] = {100, 100};
    FastccTensor<float>* mat1 = create_random_tensor(2, shape, 0.1);
    FastccTensor<float>* mat2 = create_random_tensor(2, shape, 0.1);
    
    CoOrdinate left_contr({1});
    CoOrdinate right_contr({0});
    
    TileIndexedTensor<float> tile1(*mat1, left_contr, 256);
    TileIndexedTensor<float> tile2(*mat2, right_contr, 256);
    
    // Run Sequential
    ListTensor<float> res_seq = tile1.fastcc_multiply<float>(tile2);
    
    // Run Parallel
    ListTensor<float> res_par = tile1.fastcc_multiply_parallel<float>(tile2);
    
    FastccTensor<float> t_seq = res_seq.to_tensor();
    t_seq._infer_dimensionality();
    t_seq._infer_shape();
    FastccTensor<float> t_par = res_par.to_tensor();
    t_par._infer_dimensionality();
    t_par._infer_shape();
    
    t_seq.sort_nnz();
    t_par.sort_nnz();
    
    EXPECT_EQ(t_seq, t_par);
    
    delete mat1;
    delete mat2;
}

TEST_F(ParallelMultiplyTest, GroupedTensorMAC_Parallel) {
    int shape[] = {10, 10, 10};
    FastccTensor<float>* mat1 = create_random_tensor(3, shape, 0.1);
    FastccTensor<float>* mat2 = create_random_tensor(3, shape, 0.1);
    
    CoOrdinate left_contr({1});
    CoOrdinate right_contr({1});
    
    TileIndexedTensor<float> tile_left(*mat1, left_contr, 16);
    TileIndexedTensor<float> tile_right(*mat2, right_contr, 16);
    
    BoundedCoordinate sample_left = mat1->get_nonzeros().front().get_coords().remove(left_contr).get_bounded();
    BoundedCoordinate sample_right = mat2->get_nonzeros().front().get_coords().remove(right_contr).get_bounded();
    
    GroupedTensor<TileIndexedTensor<float>> grouped_res_seq(4, BoundedPosition({0}));
    std::vector<int> res_shape = {10, 10, 10, 10};
    grouped_res_seq.set_shape(res_shape);
    
    grouped_res_seq.fastcc_mac<float>(tile_left, tile_right, sample_left, sample_right, 16, BoundedPosition({0}), BoundedPosition({1}));
    
    GroupedTensor<TileIndexedTensor<float>> grouped_res_par(4, BoundedPosition({0}));
    grouped_res_par.set_shape(res_shape);
    
    grouped_res_par.fastcc_mac_parallel<float>(tile_left, tile_right, sample_left, sample_right, 16, BoundedPosition({0}), BoundedPosition({1}));
    
    ListTensor<float> list_seq = ListTensor<float>(grouped_res_seq);
    ListTensor<float> list_par = ListTensor<float>(grouped_res_par);
    
    FastccTensor<float> t_seq = list_seq.to_tensor();
    t_seq._infer_dimensionality();
    t_seq._infer_shape();
    t_seq.sort_nnz();
    
    FastccTensor<float> t_par = list_par.to_tensor();
    t_par._infer_dimensionality();
    t_par._infer_shape();
    t_par.sort_nnz();
    
    EXPECT_EQ(t_seq, t_par);
    
    delete mat1;
    delete mat2;
}

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
