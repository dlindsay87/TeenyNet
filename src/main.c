#include "data_gen.h"

int main(int argc, char *argv[])
{
	if (argc == 1)
		create_br_set(4, 2, 2, 1);
	else
		create_br_set(atoi(argv[1]), atoi(argv[2]), atoi(argv[3]),
			      atoi(argv[4]));
}

/*#include "mlp_trainer.h"



static void create_br_set(float *X, float *y, size_t mod, size_t n,
			  size_t features);

static void create_xor_set(float *X, float *y, size_t n, size_t features);

#define N_SAMPLES 2000
#define N_FEATURES 16

int main(int argc, char **argv)
{
	MLP perp;
	init_mlp(&perp, N_FEATURES, 32, 1);

	// creating training data

	float X[N_FEATURES * N_SAMPLES];
	float y[N_SAMPLES];

	create_br_set(X, y, 3, N_SAMPLES, N_FEATURES);

	// creating test set

	float x_t[N_FEATURES * 4];
	float h[4], y_t[4];

	create_br_set(x_t, y_t, 3, 4, N_FEATURES);

	// testing untrained

	predict(&perp, x_t, h, 4);
	printf("test set:\n");
	print_matrix(x_t, 4, N_FEATURES);
	printf("prediction:\n");
	print_matrix(h, 4, 1);
	printf("actual:\n");
	print_matrix(y_t, 4, 1);

	// training

	train(&perp, X, y, N_SAMPLES, 100, 2.0f);

	// testing trained

	predict(&perp, x_t, h, 4);
	printf("test set:\n");
	print_matrix(x_t, 4, N_FEATURES);
	printf("prediction:\n");
	print_matrix(h, 4, 1);
	printf("actual:\n");
	print_matrix(y_t, 4, 1);

	free_mlp(&perp);

	return 0;
}

static void create_br_set(float *X, float *y, size_t mod, size_t n,
			  size_t features)
{
	pcg32_random_t rng;
	pcg32_srandom_r(&rng, time(NULL) ^ (intptr_t)&printf, (intptr_t)&rng);

	for (size_t i = 0; i < n; ++i) {

		uint32_t bound = (uint32_t)pow(2, features) - 1;
		uint32_t v = pcg32_boundedrand_r(&rng, bound);

		for (size_t f = 0; f < features; ++f) {
			X[features * i + f] = (float)((v >> f) & 1);
		}

		if (!y)
			continue;

		y[i] = (float)(v % mod == 0);
	}
}

static void create_xor_set(float *X, float *y, size_t n, size_t features)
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
}*/