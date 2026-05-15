#ifndef __DATA_GEN_H__
#define __DATA_GEN_H__

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "pcg_basic.h"

static inline void print_set(float *X, float *y, size_t n, size_t m)
{
	// traverse rows (samples)
	for (size_t s = 0; s < n; s++) {
		// traverse columns (features)
		for (size_t f = 0; f < m; f++) {
			printf("%2.0f ", X[m * s + f]);
		}
		printf("%10.0f\n", y[s]);
	}
}

/**
 * @brief Creates set of integers in base representation
 *
 * @param n_samples number of samples
 * @param base representation base
 * @param m_features number of base representation digits
 * @param mod modulo, defines y target values (1 equates regression)
 * @param X float array, size [m_features * n_samples]
 * @param y float array, size [n_samples]
 *
 * @return
 */
void create_br_set(size_t n_samples, uint32_t base, uint8_t m_features,
		   uint32_t mod, float *X, float *y, pcg32_random_t *rng);

/**
 * @brief Creates set of booleans to xor
 *
 * @param n_samples number of samples
 * @param m_features number of booleans to xor
 * @param X float array, size [m_features * n_samples]
 * @param y float array, size [n_samples]
 *
 * @return
 */
void create_xor_set(size_t n_samples, size_t m_features, float *X, float *y,
		    pcg32_random_t *rng);

#endif
