#include "matrix_math.h"

float dot_product(float *v1, float *v2, size_t n)
{
	float dot = 0.0f;
	for (size_t i = 0; i < n; ++i) {
		dot += v1[i] * v2[i];
	}
	return dot;
}

void cross_product(float *restrict m1, float *restrict m2, float *restrict bias,
		   float *restrict result, size_t m, size_t p, size_t n,
		   int tpose1, int tpose2)
{
	// across result columns m
	for (size_t i = 0; i < m; ++i) {
		// across result rows n
		for (size_t j = 0; j < n; ++j) {
			// init result cell, with bias if possible
			result[i * n + j] = (!bias) ? 0.0f : bias[j];
			// across m1 col and m2 rows (inner dim p)
			for (size_t k = 0; k < p; ++k) {
				float m1v =
				    (!tpose1) ? m1[i * p + k] : m1[k * m + i];

				float m2v =
				    (!tpose2) ? m2[k * n + j] : m2[j * p + k];
				// printf("%3.2f x %3.2f\n", m1v, m2v);
				result[i * n + j] += m1v * m2v;
			}
		}
	}
}

void cross_product_avx2(float *restrict m1, float *restrict m2,
			float *restrict bias, float *restrict result, size_t m,
			size_t p, size_t n, int tpose1, int tpose2)
{
	size_t jvec = n / 8 * 8;

	for (size_t i = 0; i < m; ++i) {
		for (size_t j = 0; j < jvec; j += 8) {
			__m256 acc = (bias) ? _mm256_loadu_ps(bias + j)
					    : _mm256_setzero_ps();
			for (size_t k = 0; k < p; ++k) {
				float a =
				    (!tpose1) ? m1[i * p + k] : m1[k * m + i];

				__m256 avec = _mm256_set1_ps(a);
				const float *bptr = (!tpose2)
							? (m2 + k * n + j)
							: (m2 + j * p + k);

				__m256 bvec = _mm256_loadu_ps(bptr);
				acc = _mm256_fmadd_ps(avec, bvec, acc);
			}
			_mm256_storeu_ps(result + i * n + j, acc);
		}
		for (size_t j = jvec; j < n; ++j) {
			float acc = (bias ? bias[j] : 0.0f);
			for (size_t k = 0; k < p; ++k) {
				float a =
				    (!tpose1) ? m1[i * p + k] : m1[k * m + i];
				float b =
				    (!tpose2) ? m2[k * n + j] : m2[j * p + k];
				acc += a * b;
			}
			result[i * n + j] = acc;
		}
	}
}

void transpose(float *mat, float *tpose, size_t m, size_t n)
{
	for (size_t i = 0; i < m; ++i) {
		for (size_t j = 0; j < n; ++j) {
			tpose[j * m + i] = mat[i * n + j];
		}
	}
}

void print_matrix(float *mat, size_t m, size_t n)
{
	// traverse rows
	for (size_t j = 0; j < n; ++j) {
		// traverse columns
		for (size_t i = 0; i < m; ++i) {
			printf("%3.2f ", mat[i * n + j]);
		}
		printf("\n");
	}
}