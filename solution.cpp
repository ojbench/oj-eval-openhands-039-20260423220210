

#include <vector>
#include <exception>
#include <iostream>

namespace sjtu {

class size_mismatch : public std::exception {
public:
    const char *what() const noexcept override {
        return "Size mismatch";
    }
};

class invalid_index : public std::exception {
public:
    const char *what() const noexcept override {
        return "Index out of range";
    }
};

template <typename T>
class CSRMatrix {

private:
    size_t rows;
    size_t cols;
    std::vector<size_t> indptr;
    std::vector<size_t> indices;
    std::vector<T> data;
    
public:
    // Assignment operators are deleted
    CSRMatrix &operator=(const CSRMatrix &other) = delete;
    CSRMatrix &operator=(CSRMatrix &&other) = delete;

    // Constructor for empty matrix with dimensions
    CSRMatrix(size_t n, size_t m) : rows(n), cols(m) {
        indptr.resize(n + 1, 0);
    }

    // Constructor with pre-built CSR components
    CSRMatrix(size_t n, size_t m, size_t count,
        const std::vector<size_t> &indptr, 
        const std::vector<size_t> &indices,
        const std::vector<T> &data) : rows(n), cols(m), indptr(indptr), indices(indices), data(data) {
        
        if (indptr.size() != n + 1) {
            throw size_mismatch();
        }
        if (indices.size() != count || data.size() != count) {
            throw size_mismatch();
        }
        if (indptr[n] != count) {
            throw size_mismatch();
        }
    }

    // Copy constructor
    CSRMatrix(const CSRMatrix &other) = default;

    // Move constructor
    CSRMatrix(CSRMatrix &&other) = default;

    // Constructor from dense matrix format
    CSRMatrix(size_t n, size_t m, const std::vector<std::vector<T>> &dense_data) : rows(n), cols(m) {
        indptr.resize(n + 1, 0);
        
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < m; ++j) {
                if (dense_data[i][j] != T()) {
                    indptr[i + 1]++;
                }
            }
        }
        
        for (size_t i = 1; i <= n; ++i) {
            indptr[i] += indptr[i - 1];
        }
        
        size_t total_nonzeros = indptr[n];
        indices.resize(total_nonzeros);
        data.resize(total_nonzeros);
        
        std::vector<size_t> current_pos(n, 0);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < m; ++j) {
                if (dense_data[i][j] != T()) {
                    size_t pos = indptr[i] + current_pos[i];
                    indices[pos] = j;
                    data[pos] = dense_data[i][j];
                    current_pos[i]++;
                }
            }
        }
    }

    // Destructor
    ~CSRMatrix() = default;

    // Get dimensions and non-zero count
    size_t getRowSize() const {
        return rows;
    }

    size_t getColSize() const {
        return cols;
    }

    size_t getNonZeroCount() const {
        return data.size();
    }

    // Element access
    T get(size_t i, size_t j) const {
        if (i >= rows || j >= cols) {
            throw invalid_index();
        }
        
        size_t start = indptr[i];
        size_t end = indptr[i + 1];
        
        for (size_t k = start; k < end; ++k) {
            if (indices[k] == j) {
                return data[k];
            }
        }
        
        return T();
    }

    void set(size_t i, size_t j, const T &value) {
        if (i >= rows || j >= cols) {
            throw invalid_index();
        }
        
        size_t start = indptr[i];
        size_t end = indptr[i + 1];
        
        for (size_t k = start; k < end; ++k) {
            if (indices[k] == j) {
                data[k] = value;
                return;
            }
        }
        
        size_t insert_pos = start;
        while (insert_pos < end && indices[insert_pos] < j) {
            insert_pos++;
        }
        
        indices.insert(indices.begin() + insert_pos, j);
        data.insert(data.begin() + insert_pos, value);
        
        for (size_t r = i + 1; r <= rows; ++r) {
            indptr[r]++;
        }
    }

    // Access CSR components
    const std::vector<size_t> &getIndptr() const {
        return indptr;
    }

    const std::vector<size_t> &getIndices() const {
        return indices;
    }

    const std::vector<T> &getData() const {
        return data;
    }

    // Convert to dense matrix format
    std::vector<std::vector<T>> getMatrix() const {
        std::vector<std::vector<T>> result(rows, std::vector<T>(cols, T()));
        
        for (size_t i = 0; i < rows; ++i) {
            size_t start = indptr[i];
            size_t end = indptr[i + 1];
            
            for (size_t k = start; k < end; ++k) {
                size_t j = indices[k];
                result[i][j] = data[k];
            }
        }
        
        return result;
    }

    // Matrix-vector multiplication
    std::vector<T> operator*(const std::vector<T> &vec) const {
        if (vec.size() != cols) {
            throw size_mismatch();
        }
        
        std::vector<T> result(rows, T());
        
        for (size_t i = 0; i < rows; ++i) {
            size_t start = indptr[i];
            size_t end = indptr[i + 1];
            
            for (size_t k = start; k < end; ++k) {
                size_t j = indices[k];
                result[i] += data[k] * vec[j];
            }
        }
        
        return result;
    }

    // Row slicing
    CSRMatrix getRowSlice(size_t l, size_t r) const {
        if (l > r || r > rows) {
            throw invalid_index();
        }
        
        size_t new_rows = r - l;
        CSRMatrix result(new_rows, cols);
        
        result.indptr.resize(new_rows + 1);
        for (size_t i = 0; i <= new_rows; ++i) {
            result.indptr[i] = indptr[l + i] - indptr[l];
        }
        
        size_t start_idx = indptr[l];
        size_t end_idx = indptr[r];
        result.indices.assign(indices.begin() + start_idx, indices.begin() + end_idx);
        result.data.assign(data.begin() + start_idx, data.begin() + end_idx);
        
        return result;
    }
};

// Explicit template instantiations
template class CSRMatrix<int>;
template class CSRMatrix<double>;
template class CSRMatrix<float>;

}

