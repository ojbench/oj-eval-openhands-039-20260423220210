

#include "CSRMatrix.hpp"
#include <iostream>

using namespace sjtu;

int main() {
    try {
        // Test basic constructor
        CSRMatrix<int> mat(3, 4);
        std::cout << "Empty matrix: " << mat.getRowSize() << "x" << mat.getColSize() 
                  << ", nonzeros: " << mat.getNonZeroCount() << std::endl;
        
        // Test set and get operations
        mat.set(0, 1, 5);
        mat.set(1, 2, 10);
        mat.set(2, 3, 15);
        
        std::cout << "After setting elements:" << std::endl;
        std::cout << "mat(0,1) = " << mat.get(0, 1) << std::endl;
        std::cout << "mat(1,2) = " << mat.get(1, 2) << std::endl;
        std::cout << "mat(2,3) = " << mat.get(2, 3) << std::endl;
        std::cout << "mat(0,0) = " << mat.get(0, 0) << " (should be 0)" << std::endl;
        
        // Test dense matrix constructor
        std::vector<std::vector<int>> dense = {
            {1, 0, 3},
            {0, 2, 0},
            {4, 0, 5}
        };
        CSRMatrix<int> mat2(3, 3, dense);
        std::cout << "\nDense matrix constructor:" << std::endl;
        std::cout << "Nonzeros: " << mat2.getNonZeroCount() << std::endl;
        
        // Test getMatrix
        auto dense_result = mat2.getMatrix();
        std::cout << "Converted back to dense:" << std::endl;
        for (size_t i = 0; i < dense_result.size(); ++i) {
            for (size_t j = 0; j < dense_result[i].size(); ++j) {
                std::cout << dense_result[i][j] << " ";
            }
            std::cout << std::endl;
        }
        
        // Test matrix-vector multiplication
        std::vector<int> vec = {1, 2, 3};
        auto result = mat2 * vec;
        std::cout << "\nMatrix-vector multiplication:" << std::endl;
        for (size_t i = 0; i < result.size(); ++i) {
            std::cout << result[i] << " ";
        }
        std::cout << std::endl;
        
        // Test row slicing
        auto slice = mat2.getRowSlice(1, 3);
        std::cout << "\nRow slice (rows 1-2):" << std::endl;
        std::cout << "Slice dimensions: " << slice.getRowSize() << "x" << slice.getColSize() << std::endl;
        std::cout << "Slice nonzeros: " << slice.getNonZeroCount() << std::endl;
        
        std::cout << "All tests passed!" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}

