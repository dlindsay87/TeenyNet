#include "data_gen.h"
#include "metrics.h"

#include "newlp.h"

#define N_SAMPLES 500
#define BASE 2
#define MOD 7

#define M_FEATURES 8
#define N_BATCH 50
#define N_LAYERS 1
#define N_OUTPUT 1

#define N_t_SAMPLES 12

int main(int argc, char **argv)
{
	pcg32_random_t rng;
	pcg32_srandom_r(&rng, time(NULL) ^ (intptr_t)&printf, (intptr_t)&rng);

	size_t layers[N_LAYERS] = {16};

	MLP perp;
	init_mlp(&perp, M_FEATURES, N_OUTPUT, layers, N_LAYERS);

	// print_network(perp);

	// creating training data
	float X_tr[M_FEATURES * N_SAMPLES];
	float y_tr[N_SAMPLES];
	create_br_set(N_SAMPLES, BASE, M_FEATURES, MOD, X_tr, y_tr, &rng);
	// create_xor_set(N_SAMPLES, M_FEATURES, X_tr, y_tr, &rng);
	// print_set(X_tr, y_tr, N_t_SAMPLES, M_FEATURES);

	// creating test set
	float X_tst[M_FEATURES * N_t_SAMPLES];
	float y_tst[N_t_SAMPLES], h_tst[N_t_SAMPLES];
	create_br_set(N_t_SAMPLES, BASE, M_FEATURES, MOD, X_tst, y_tst, &rng);
	// create_xor_set(N_t_SAMPLES, M_FEATURES, X_tst, y_tst, &rng);
	// print_set(X_tst, y_tst, N_t_SAMPLES, M_FEATURES);

	// testing untrained
	predict(&perp, X_tst, h_tst, N_t_SAMPLES);
	print_set(X_tst, h_tst, N_t_SAMPLES, M_FEATURES);
	score_board(y_tst, h_tst, N_t_SAMPLES);

	train(&perp, X_tr, y_tr, 500, 0.2, N_BATCH, N_SAMPLES);

	predict(&perp, X_tst, h_tst, N_t_SAMPLES);
	// print_set(X_tst, h_tst, N_t_SAMPLES, M_FEATURES);
	score_board(y_tst, h_tst, N_t_SAMPLES);

	free_mlp(&perp);

	return 0;
}