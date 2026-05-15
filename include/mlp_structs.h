#ifndef __MLP_STRUCTS_H__
#define __MLP_STRUCTS_H__

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "pcg_basic.h"

#include "mlp_functions.h"

typedef struct {
	float **activations;
	float **z;
	float **delta;
} TrainingCache;

typedef struct Layer {
	size_t n_inputs;
	size_t n_outputs;

	float *weights; // size n_outputs x n_inputs
	float *biases;	// size n_outputs x 1

} Layer;

// MLP STUFF
typedef struct MultiLayerPerceptron {
	pcg32_random_t rng;

	size_t n_layers;
	Layer *layers;

	size_t n_inputs, n_outputs;

	size_t max_neurons;

	float (*loss_fn)(float, float);
	float (*loss_grad_fn)(float, float);

	float (*h_acti_fn)(float);
	float (*h_grad_fn)(float);

	float (*out_acti_fn)(float);
	float (*out_grad_fn)(float);

} MLP;

Layer init_layer(size_t n_inputs, size_t n_outputs, pcg32_random_t *rng);

void init_mlp(MLP *mlp, size_t n_inputs, size_t n_outputs, size_t *layers,
	      size_t n_layers);
void free_mlp(MLP *mlp);

void init_cache(TrainingCache *cache, MLP *mlp, size_t batch_size);
void free_cache(TrainingCache *cache, size_t n_layers);

void print_network(const MLP mlp);

#endif
