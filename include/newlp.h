#ifndef __NEWLP_H__
#define __NEWLP_H__

#include <stdio.h>
#include <string.h>
#include <time.h>

#include "pcg_basic.h"

#include "newlp_functions.h"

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

void print_network(const MLP perp)
{
	for (size_t l = 0; l < perp.n_layers; l++) {
		const Layer layer = perp.layers[l];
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

static void gen_weights(float *W, float n, float x_lim, pcg32_random_t *pcg_r)
{
	for (size_t r = 0; r < n; ++r) {
		float scale = (float)pcg32_random_r(pcg_r) / UINT32_MAX;
		W[r] = scale * 2.0f * x_lim - x_lim;
	}
}

static Layer init_layer(size_t n_inputs, size_t n_outputs, pcg32_random_t *rng)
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

void init_mlp(MLP *perp, size_t n_inputs, size_t n_outputs, size_t *layers,
	      size_t n_layers)
{
	pcg32_srandom_r(&perp->rng, time(NULL) ^ (intptr_t)&printf,
			(intptr_t)&perp->rng);

	perp->n_layers = n_layers + 1;
	perp->layers = calloc(perp->n_layers, sizeof(Layer));

	size_t l_out, l_in, max_neurons = 0;
	for (size_t l = 0; l <= n_layers; l++) {
		l_in = (l == 0) ? n_inputs : layers[l - 1];
		l_out = (l == n_layers) ? n_outputs : layers[l];
		perp->layers[l] = init_layer(l_in, l_out, &perp->rng);
		if (l_in > max_neurons || l_out > max_neurons)
			max_neurons = (l_in > l_out) ? l_in : l_out;
	}

	perp->n_inputs = n_inputs;
	perp->n_outputs = n_outputs;
	perp->max_neurons = max_neurons;

	perp->loss_fn = binary_cross_entropy;
	perp->loss_grad_fn = bce_delta;

	perp->h_acti_fn = relu;
	perp->h_grad_fn = relu_delta;

	perp->out_acti_fn = sigmoid;
	perp->out_grad_fn = sigmoid_delta;
}

void shuffle_data(MLP *perp, float *X, float *y, float *temp_X, float *temp_y,
		  size_t n_samples)
{
	for (size_t s_idx = 0; s_idx < n_samples; s_idx++) {
		size_t r_idx = pcg32_random_r(&perp->rng) % (s_idx + 1);

		float *x_at_s = &X[s_idx * perp->n_inputs];
		float *x_at_r = &X[r_idx * perp->n_inputs];

		memcpy(temp_X, x_at_s, perp->n_inputs * sizeof(float));
		memcpy(x_at_s, x_at_r, perp->n_inputs * sizeof(float));
		memcpy(x_at_r, temp_X, perp->n_inputs * sizeof(float));

		float *y_at_s = &y[s_idx * perp->n_outputs];
		float *y_at_r = &y[r_idx * perp->n_outputs];

		memcpy(temp_y, y_at_s, perp->n_outputs * sizeof(float));
		memcpy(y_at_s, y_at_r, perp->n_outputs * sizeof(float));
		memcpy(y_at_r, temp_y, perp->n_outputs * sizeof(float));
	}
}

void forward_prop(MLP *perp, float *X, TrainingCache *cache, size_t n_samples)
{
	float *input_buffer = X;
	cache->activations[0] = X; // "workspace"

	for (size_t l = 0; l < perp->n_layers; l++) {
		Layer *layer = &perp->layers[l];

		for (size_t s = 0; s < n_samples; s++) {

			for (size_t o = 0; o < layer->n_outputs; o++) {

				float sum = layer->biases[o];

				for (size_t i = 0; i < layer->n_inputs; i++) {
					sum +=
					    layer->weights[o * layer->n_inputs +
							   i] *
					    input_buffer[s * layer->n_inputs +
							 i];
				}
				float activation = (l < perp->n_layers - 1)
						       ? perp->h_acti_fn(sum)
						       : perp->out_acti_fn(sum);

				size_t idx = s * layer->n_outputs + o;

				cache->activations[l + 1][idx] = activation;
				cache->z[l][idx] = sum;
			}
		}
		input_buffer = cache->activations[l + 1];
	}
}

float calc_output_delta(MLP *perp, float *y, TrainingCache *cache,
			size_t n_samples)
{
	size_t n_layers = perp->n_layers;
	size_t n_outputs = perp->n_outputs;

	float loss = 0.0f;
	for (size_t s = 0; s < n_samples; s++) {
		for (size_t o = 0; o < n_outputs; o++) {
			size_t idx = s * n_outputs + o;

			float h_pred = cache->activations[n_layers][idx];
			float y_targ = y[idx];

			loss += perp->loss_fn(y_targ, h_pred);
			//  bce: -y * logf(h) - (1 - y) * logf(1
			//  - h);

			// float dloss = perp->loss_grad_fn(
			//     y_targ, h_pred); // grad_l_wrt_a
			//  bce_delta: (h - y) / (h * (1 - h));

			// float dact = perp->out_grad_fn(
			//     h_pred); // grad_a_wrt_z
			//  sigma_d: return h * (1.0f - h);

			// simplification of bce loss,
			// derivative and sigmoid derivative
			// bec_delta * sigmoid_delta

			cache->delta[n_layers - 1][idx] = h_pred - y_targ;
		}
	}
	return loss;
}

void stochiastic_gradient_descent(MLP *perp, TrainingCache *cache,
				  size_t n_samples, float lr)
{
	for (size_t l = 0; l < perp->n_layers; l++) {
		Layer *layer = &perp->layers[l];
		float *a_prev = cache->activations[l];
		float *delta = cache->delta[l];

		for (size_t o = 0; o < layer->n_outputs; o++) {
			float bias_grad = 0.0f;

			for (size_t i = 0; i < layer->n_inputs; i++) {
				float weight_grad = 0.0f;

				for (size_t s = 0; s < n_samples; ++s) {
					float d =
					    delta[s * layer->n_outputs + o];

					float a =
					    a_prev[s * layer->n_inputs + i];

					weight_grad += d * a;
				}

				weight_grad /= n_samples;

				layer->weights[o * layer->n_inputs + i] -=
				    lr * weight_grad;
			}

			for (size_t s = 0; s < n_samples; s++) {
				bias_grad += delta[s * layer->n_outputs + o];
			}

			bias_grad /= n_samples;

			layer->biases[o] -= lr * bias_grad;
		}
	}
}

void back_prop(MLP *perp, TrainingCache *cache, size_t n_samples)
{

	size_t L = perp->n_layers;

	for (size_t l = L - 1; l-- > 0;) {
		Layer *layer = &perp->layers[l];
		Layer *next = &perp->layers[l + 1];

		for (size_t s = 0; s < n_samples; ++s) {
			for (size_t i = 0; i < layer->n_outputs; ++i) {
				float sum = 0.0f;

				for (size_t o = 0; o < next->n_outputs; ++o) {
					sum +=
					    next->weights[o * next->n_inputs +
							  i] *
					    cache->delta[l + 1]
							[s * next->n_outputs +
							 o];
				}

				float activation =
				    cache
					->activations[l + 1]
						     [s * layer->n_outputs + i];

				cache->delta[l][s * layer->n_outputs + i] =
				    sum * perp->h_grad_fn(activation);
			}
		}
	}
}

void init_cache(TrainingCache *cache, MLP *perp, size_t batch_size)
{
	cache->activations =
	    (float **)malloc((perp->n_layers + 1) * sizeof(float *));
	cache->z = (float **)malloc(perp->n_layers * sizeof(float *));
	cache->delta = (float **)malloc(perp->n_layers * sizeof(float *));

	cache->activations[0] = NULL;

	for (size_t l = 0; l < perp->n_layers; l++) {
		cache->activations[l + 1] = (float *)malloc(
		    sizeof(float) * batch_size * perp->layers[l].n_outputs);
		cache->z[l] = (float *)malloc(sizeof(float) * batch_size *
					      perp->layers[l].n_outputs);
		cache->delta[l] = (float *)malloc(sizeof(float) * batch_size *
						  perp->layers[l].n_outputs);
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

void train(MLP *perp, float *X, float *y, size_t iters, float lr,
	   size_t batch_size, size_t n_samples)
{
	clock_t train_start = clock();

	printf("************************"
	       "\n\tTRAINING\n"
	       "************************\n");

	TrainingCache cache;
	init_cache(&cache, perp, batch_size);

	float clock_iter = 0.0f, clock_batch = 0.0f;
	float clock_fwd = 0.0f, clock_bk = 0.0f, clock_sgd = 0.0f;

	float *temp_X = malloc(perp->n_inputs * sizeof(float));
	float *temp_y = malloc(perp->n_outputs * sizeof(float));

	for (size_t i = 0; i <= iters; i++) {
		clock_t iter_start = clock();

		float error = 0.0f;
		shuffle_data(perp, X, y, temp_X, temp_y, n_samples);
		for (size_t s = 0; s < n_samples; s += batch_size) {
			clock_t batch_start = clock();

			size_t n_current_batch = (batch_size < n_samples - s)
						     ? batch_size
						     : n_samples - s;
			clock_t fwd_start = clock();
			forward_prop(perp, X, &cache, n_current_batch);

			clock_fwd +=
			    ((float)(clock() - fwd_start) * n_current_batch /
			     (n_samples * CLOCKS_PER_SEC));

			error +=
			    calc_output_delta(perp, y, &cache, n_current_batch);

			clock_t bk_start = clock();
			back_prop(perp, &cache, n_current_batch);
			clock_bk +=
			    ((float)(clock() - bk_start) * n_current_batch /
			     (n_samples * CLOCKS_PER_SEC));

			clock_t sgd_start = clock();
			stochiastic_gradient_descent(perp, &cache,
						     n_current_batch, lr);
			clock_sgd +=
			    ((float)(clock() - sgd_start) * n_current_batch /
			     (n_samples * CLOCKS_PER_SEC));
			//
			clock_batch +=
			    ((float)(clock() - batch_start) * n_current_batch /
			     (n_samples * CLOCKS_PER_SEC));
		}
		if (i % 100 == 0)
			printf("Error: %5.3f\n", error / n_samples);
		clock_iter += ((float)(clock() - iter_start) / CLOCKS_PER_SEC);
	}

	free(temp_X);
	free(temp_y);

	clock_iter /= iters;
	clock_batch /= iters;
	clock_fwd /= iters;
	clock_bk /= iters;
	clock_sgd /= iters;

	free_cache(&cache, perp->n_layers);

	printf("**************************"
	       "\n\tFINISHED\n"
	       "**************************\n"
	       "Total time\t: %7.3fs\n"
	       "Ave per iter\t: %7.3fs\n"
	       "Ave per batch\t: %7.3fs\n"
	       "Ave forward\t: %7.3fs\n"
	       "Ave backward\t: %7.3fs\n"
	       "Ave grad desc.\t: %7.3fs\n",
	       (float)(clock() - train_start) / CLOCKS_PER_SEC, clock_iter,
	       clock_batch, clock_fwd, clock_bk, clock_sgd);
}

void predict(MLP *perp, float *X, float *h_pred, size_t n_samples)
{
	float *input_buffer = X;
	float *workspace_buffer =
	    malloc(n_samples * perp->max_neurons * sizeof(float));

	for (size_t l = 0; l < perp->n_layers; l++) {
		Layer *layer = &perp->layers[l];

		for (size_t s = 0; s < n_samples; s++) {

			for (size_t o = 0; o < layer->n_outputs; o++) {

				float sum = layer->biases[o];

				for (size_t i = 0; i < layer->n_inputs; i++) {
					sum +=
					    layer->weights[o * layer->n_inputs +
							   i] *
					    input_buffer[s * layer->n_inputs +
							 i];
				}
				float activation = (l < perp->n_layers - 1)
						       ? perp->h_acti_fn(sum)
						       : perp->out_acti_fn(sum);

				size_t idx = s * layer->n_outputs + o;

				if (l == perp->n_layers - 1)
					workspace_buffer[idx] =
					    (activation > 0.5f);
				else
					workspace_buffer[idx] = activation;
			}
		}
		input_buffer = workspace_buffer;
	}
	memcpy(h_pred, input_buffer,
	       n_samples * perp->n_outputs * sizeof(float));
	free(workspace_buffer);
}

void free_mlp(MLP *perp)
{
	for (size_t l = 0; l < perp->n_layers; l++) {
		Layer *layer = &perp->layers[l];
		free(layer->weights);
		free(layer->biases);
	}
	free(perp->layers);
}

#endif
