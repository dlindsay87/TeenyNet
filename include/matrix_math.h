#ifndef __MATRIX_MATH_H__
#define __MATRIX_MATH_H__

#include <stdio.h>
#include <stdlib.h>

#include <immintrin.h>

/**
 * @brief Dot product of two arrays
 *
 * @param v1 Array of size n
 * @param v2 Array of size n
 *
 * @return Dot product of v1 and v2, float
 */
float dot_product(float *v1, float *v2, size_t n);

/**
 * @brief Cross multiplies two 2D matrices
 *
 * @param m1 Matrirx of size m x p, flattened
 * @param m2 Matrix of size p x n, flattened
 * @param bias Bias Vector of size n, optional
 * @param result Resulting matrix of m x n, flat
 *
 * @param tpose1 Bool if m1 will be transposed or not, result will be p x n
 * @param tpose2 Bool if m2 will be transposed or not, result will be m x p
 */
void cross_product(float *restrict m1, float *restrict m2, float *restrict bias,
		   float *restrict result, size_t m, size_t p, size_t n,
		   int tpose1, int tpose2);

/**
 * @brief Cross multiplies two 2D matrices, using avx2, fma
 * @note I don't really know how or why this works; I'm not sure if it's faster
 *
 * @param m1 Matrirx of size m x p, flattened
 * @param m2 Matrix of size p x n, flattened
 * @param bias Bias Vector of size n, optional
 * @param result Resulting matrix of m x n, flat
 *
 * @param tpose1 Bool if m1 will be transposed or not, result will be p x n
 * @param tpose2 Bool if m2 will be transposed or not, result will be m x p
 */
void cross_product_avx2(float *restrict m1, float *restrict m2,
			float *restrict bias, float *restrict result, size_t m,
			size_t p, size_t n, int tpose1, int tpose2);

/**
 * @brief Transposes a 2D matrices
 *
 * @param mat Matrirx of size m x n, flattened
 * @param tpose Resulting matrix of n x m, flat
 */
void transpose(float *mat, float *tpose, size_t m, size_t n);

/**
 * @brief Print a 2D matrices, column major
 *
 * @param mat Matrirx of size m x n, flattened
 */
void print_matrix(float *mat, size_t m, size_t n);

#endif
