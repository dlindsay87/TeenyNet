#include "mlp_structs.h"

static void gen_weights(float *W, float n, float x_lim, pcg32_random_t *pcg_r)
{
	for (size_t r = 0; r < n; ++r) {
		float scale = (float)pcg32_random_r(pcg_r) / UINT32_MAX;
		W[r] = scale * 2.0f * x_lim - x_lim;
	}
}

Layer init_layer(size_t n_inputs, size_t n_outputs, pcg32_random_t *rng)
{
	float x_lim = sqrtf(6.0f / (n_inputs + n_outputs));

	float *weights = calloc(n_inputs * n_outputs, sizeof(float));
	gen_weights(weights, n_inputs * n_outputs, x_lim, rng);

	float *biases = calloc(n_outputs, sizeof(float));
	gen_weights(biases, n_outputs, x_lim, rng);

	return (Layer){
	    .n_inputs = n_inputs,
	    .n_outputs = n_outputs,
	    .weights = weights,
	    .biases = biases,
	};
}

void init_mlp(MLP *mlp, size_t n_inputs, size_t n_outputs, size_t *layers,
	      size_t n_layers)
{
	pcg32_srandom_r(&mlp->rng, time(NULL) ^ (intptr_t)&printf,
			(intptr_t)&mlp->rng);

	mlp->n_layers = n_layers + 1;
	mlp->layers = calloc(mlp->n_layers, sizeof(Layer));

	size_t l_out, l_in, max_neurons = 0;
	for (size_t l = 0; l <= n_layers; l++) {
		l_in = (l == 0) ? n_inputs : layers[l - 1];
		l_out = (l == n_layers) ? n_outputs : layers[l];
		mlp->layers[l] = init_layer(l_in, l_out, &mlp->rng);
		if (l_in > max_neurons || l_out > max_neurons)
			max_neurons = (l_in > l_out) ? l_in : l_out;
	}

	mlp->n_inputs = n_inputs;
	mlp->n_outputs = n_outputs;
	mlp->max_neurons = max_neurons;

	mlp->loss_fn = binary_cross_entropy;
	mlp->loss_grad_fn = bce_delta;

	mlp->h_acti_fn = relu;
	mlp->h_grad_fn = relu_delta;

	mlp->out_acti_fn = sigmoid;
	mlp->out_grad_fn = sigmoid_delta;
}

void free_mlp(MLP *mlp)
{
	for (size_t l = 0; l < mlp->n_layers; l++) {
		Layer *layer = &mlp->layers[l];
		free(layer->weights);
		free(layer->biases);
	}
	free(mlp->layers);
}

void init_cache(TrainingCache *cache, MLP *mlp, size_t batch_size)
{
	cache->activations =
	    (float **)malloc((mlp->n_layers + 1) * sizeof(float *));
	cache->z = (float **)malloc(mlp->n_layers * sizeof(float *));
	cache->delta = (float **)malloc(mlp->n_layers * sizeof(float *));

	cache->activations[0] = NULL;

	for (size_t l = 0; l < mlp->n_layers; l++) {
		cache->activations[l + 1] = (float *)malloc(
		    sizeof(float) * batch_size * mlp->layers[l].n_outputs);
		cache->z[l] = (float *)malloc(sizeof(float) * batch_size *
					      mlp->layers[l].n_outputs);
		cache->delta[l] = (float *)malloc(sizeof(float) * batch_size *
						  mlp->layers[l].n_outputs);
	}
}

void free_cache(TrainingCache *cache, size_t n_layers)
{
	for (size_t l = 0; l < n_layers; l++) {
		free(cache->activations[l + 1]);
		free(cache->z[l]);
		free(cache->delta[l]);
	}

	free(cache->activations);
	free(cache->z);
	free(cache->delta);
}

void print_network(const MLP mlp)
{
	for (size_t l = 0; l < mlp.n_layers; l++) {
		const Layer layer = mlp.layers[l];
		for (size_t o = 0; o < layer.n_outputs; o++) {
			for (size_t i = 0; i < layer.n_inputs; i++) {
				printf("%4.2f ",
				       layer.weights[o * layer.n_inputs + i]);
			}
			printf("(%4.2f),\t", layer.biases[o]);
		}
		printf("\n");
		for (size_t o = 0; o < layer.n_outputs; o++) {
			printf("\t%ld\t", o);
		}
		printf("\n");
	}
}
