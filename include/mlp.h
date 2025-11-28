#ifndef __MLP_H__
#define __MLP_H__

#include <stdio.h>
#include <time.h>

#include "pcg_basic.h"

#include "mlp_functions.h"

typedef struct MultiLayerPerceptron {
	size_t num_inputs;
	size_t num_neurons;
	size_t num_outputs;

	float *in_weights;  // size num_inputs x num_neurons
	float *out_weights; // size num_neurons x num_outputs

	float *in_bias;	 // size num_neurons
	float *out_bias; // size num_outputs

	float (*activation_fn)(float);
	float (*gradient_fn)(float);

	float (*threshold_fn)(float, float);

	float (*cost_fn)(float, float);

} MLP;

void init_mlp(MLP *perp, size_t i, size_t n, size_t o);

void free_mlp(MLP *perp);

#endif
