#ifndef __DATA_GEN_H__
#define __DATA_GEN_H__

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "pcg_basic.h"

void print_set(int *X, int *y, size_t n, size_t m)
{
	// traverse rows (samples)
	for (size_t s = 0; s < n; ++s) {
		// traverse columns (features)
		for (size_t f = 0; f < m; ++f) {
			printf("%d ", X[m * s + f]);
		}
		printf("%d", y[s]);
		printf("\n");
	}
}

/**
 * @brief Creates set of integers in base representation
 *
 * @param n_samples number of samples
 * @param m_features number of base representation digits
 * @param base representation base
 * @param mod modulo, defines y target values (1 equates regression)
 *
 * @return
 */
void create_br_set(size_t n_samples, size_t m_features, size_t base, size_t mod)
{

	// initializes random number generator
	pcg32_random_t rng;
	pcg32_srandom_r(&rng, time(NULL) ^ (intptr_t)&printf, (intptr_t)&rng);

	// defines bound, the max integer number of features allows
	uint32_t bound = (uint32_t)pow(base, m_features);

	int X[m_features * n_samples];
	int y[n_samples];

	for (size_t s = 0; s < n_samples; ++s) {

		// generates r_int, a random int within that boundary
		uint32_t r_int = pcg32_boundedrand_r(&rng, bound);

		for (size_t d = 0; d < m_features; ++d) {
			X[s * m_features + d] =
			    (r_int / (uint32_t)pow(base, d)) % base;
		}

		if (mod > 1)
			y[s] = (r_int % mod == 0);
		else
			y[s] = r_int;
	}
	print_set(X, y, n_samples, m_features);
}

void create_xor_set(float *X, float *y, size_t n, size_t features)
{
	pcg32_random_t rng;
	pcg32_srandom_r(&rng, time(NULL) ^ (intptr_t)&printf, (intptr_t)&rng);

	for (size_t i = 0; i < n; ++i) {

		int vals[features];

		for (size_t f = 0; f < features; ++f) {
			int v = pcg32_random_r(&rng) % 2 == 0;
			X[features * i + f] = (float)v;
			vals[f] = v;
		}

		if (!y)
			continue;

		int h = vals[0];
		for (size_t f = 1; f < features; ++f) {
			h ^= vals[f];
		}

		y[i] = (float)h;
	}
}

#endif
