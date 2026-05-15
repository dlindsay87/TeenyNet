#ifndef __DATA_GEN_H__
#define __DATA_GEN_H__

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "pcg_basic.h"

void print_set(float *X, float *y, size_t n, size_t m)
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

uint32_t ui_power(uint64_t base, uint8_t exp)
{
	uint64_t result = 1;

	for (;;) {
		// if exp is odd
		if (exp & 1)
			// multiply result by base
			result *= base;
		// divide exp by half
		exp >>= 1;
		// if exp is zero, break
		if (!exp)
			return result;
		// square the base
		base *= base;
	}
}

float calc_targ_from_digits(float *X, uint32_t base, uint8_t m_features,
			    pcg32_random_t *rng, size_t ptr)
{
	// "random digit calcs target" approach
	uint32_t target = 0;
	for (size_t d = 0; d < m_features; d++) {
		uint32_t r_digit = pcg32_boundedrand_r(rng, base);
		X[--ptr] = r_digit;
		target += r_digit * ui_power(base, d);
	}

	return target;
}

float calc_digits_from_targ(float *X, uint32_t base, uint8_t m_features,
			    pcg32_random_t *rng, uint32_t bound, size_t ptr)
{
	// "random target calcs digits" approach
	uint32_t target = pcg32_boundedrand_r(rng, bound);

	for (size_t d = 0; d < m_features; d++) {
		X[--ptr] = (target / ui_power(base, d)) % base;
	}

	return target;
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
		   uint32_t mod, float *X, float *y, pcg32_random_t *rng)
{
	uint8_t max_power = log(UINT32_MAX) / log(base + 10e-6);

	if (!m_features || !base || max_power < 1) {
		printf("No set to make, invalid base or features.\n");
		return;
	}

	if (m_features > max_power) {
		printf("Features (%d) exceed max digits (%d) for base %u. "
		       "Trimming features...\n",
		       m_features, max_power, base);
		m_features = max_power;
	}

	// defines bound, the max integer number of features allows
	uint32_t bound = ui_power(base, m_features);
	printf("Upper bound is %u\n", bound);

	for (size_t s = 0; s < n_samples; s++) {

		size_t ptr = s * m_features + m_features;
		// uint32_t target = calc_digits_from_targ(X, base, m_features,
		//					rng, bound, ptr);

		uint32_t target =
		    calc_targ_from_digits(X, base, m_features, rng, ptr);

		y[s] = (mod > 1) ? target % mod == 0 : target;
	}
	// print_set(X, y, n_samples, m_features);
}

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
		    pcg32_random_t *rng)
{

	for (size_t s = 0; s < n_samples; s++) {

		uint8_t target;

		for (size_t f = 0; f < m_features; ++f) {
			uint8_t v = pcg32_random_r(rng) % 2 == 0;
			X[m_features * s + f] = v;
			if (f > 0)
				target ^= v;
			else
				target = v;
		}

		y[s] = target;
	}
	// print_set(X, y, n_samples, m_features);
}

#endif
