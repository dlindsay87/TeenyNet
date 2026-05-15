#include "mlp_train.h"

static void shuffle_data(MLP *mlp, float *X, float *y, float *temp_X,
			 float *temp_y, size_t n_samples)
{
	for (size_t s_idx = 0; s_idx < n_samples; s_idx++) {
		size_t r_idx = pcg32_random_r(&mlp->rng) % (s_idx + 1);

		float *x_at_s = &X[s_idx * mlp->n_inputs];
		float *x_at_r = &X[r_idx * mlp->n_inputs];

		memcpy(temp_X, x_at_s, mlp->n_inputs * sizeof(float));
		memcpy(x_at_s, x_at_r, mlp->n_inputs * sizeof(float));
		memcpy(x_at_r, temp_X, mlp->n_inputs * sizeof(float));

		float *y_at_s = &y[s_idx * mlp->n_outputs];
		float *y_at_r = &y[r_idx * mlp->n_outputs];

		memcpy(temp_y, y_at_s, mlp->n_outputs * sizeof(float));
		memcpy(y_at_s, y_at_r, mlp->n_outputs * sizeof(float));
		memcpy(y_at_r, temp_y, mlp->n_outputs * sizeof(float));
	}
}

static void layer_forward(Layer *layer, float *input, float *output,
			  float *z_cache, size_t n_samples,
			  float (*acti_fn)(float), float (*out_fn)(float))
{
	for (size_t s = 0; s < n_samples; s++) {

		for (size_t o = 0; o < layer->n_outputs; o++) {

			float sum = layer->biases[o];

			for (size_t i = 0; i < layer->n_inputs; i++) {

				sum += layer->weights[o * layer->n_inputs + i] *
				       input[s * layer->n_inputs + i];
			}

			if (z_cache)
				z_cache[s * layer->n_outputs + o] = sum;

			float a = acti_fn(sum);

			if (out_fn)
				a = out_fn(a);

			output[s * layer->n_outputs + o] = a;
		}
	}
}

void predict(MLP *mlp, float *X, float *h_pred, size_t n_samples)
{
	float *buf1 = malloc(n_samples * mlp->max_neurons * sizeof(float));
	float *buf2 = malloc(n_samples * mlp->max_neurons * sizeof(float));

	float *input = X;
	float *output = buf1;

	for (size_t l = 0; l < mlp->n_layers; l++) {
		Layer *layer = &mlp->layers[l];

		float (*a_fn)(float) =
		    (l < mlp->n_layers - 1) ? mlp->h_acti_fn : mlp->out_acti_fn;
		float (*out_fn)(float) =
		    (l < mlp->n_layers - 1) ? identity : threshold;

		layer_forward(layer, input, output, NULL, n_samples, a_fn,
			      out_fn);

		input = output;
		output = (output == buf1) ? buf2 : buf1;
	}
	memcpy(h_pred, input, n_samples * mlp->n_outputs * sizeof(float));
	free(buf1);
	free(buf2);
}

static void forward_prop(MLP *mlp, float *X, TrainingCache *cache,
			 size_t n_samples)
{
	float *input = X;
	cache->activations[0] = X; // "workspace"

	for (size_t l = 0; l < mlp->n_layers; l++) {
		Layer *layer = &mlp->layers[l];

		float (*fn)(float) =
		    (l < mlp->n_layers - 1) ? mlp->h_acti_fn : mlp->out_acti_fn;

		layer_forward(layer, input, cache->activations[l + 1],
			      cache->z[l], n_samples, fn, NULL);

		input = cache->activations[l + 1];
	}
}

static float calc_output_delta(MLP *mlp, float *y, TrainingCache *cache,
			       size_t n_samples)
{
	size_t n_layers = mlp->n_layers;
	size_t n_outputs = mlp->n_outputs;

	float loss = 0.0f;
	for (size_t s = 0; s < n_samples; s++) {
		for (size_t o = 0; o < n_outputs; o++) {
			size_t idx = s * n_outputs + o;

			float h_pred = cache->activations[n_layers][idx];
			float y_targ = y[idx];

			loss += mlp->loss_fn(y_targ, h_pred);
			// bce: -y*logf(h) - (1-y)*logf(1-h);

			// float dloss = loss_grad_fn : grad_l_wrt_a
			// bce_delta: (h - y) / (h * (1 - h));

			// float dact = out_grad_fn : grad_a_wrt_z
			// sigma_d: return h * (1.0f - h);

			// simplification of bce loss,
			// derivative and sigmoid derivative
			// bec_delta * sigmoid_delta

			cache->delta[n_layers - 1][idx] = h_pred - y_targ;
		}
	}
	return loss;
}

static void back_prop(MLP *mlp, TrainingCache *cache, size_t n_samples)
{

	size_t L = mlp->n_layers;

	for (size_t l = L - 1; l-- > 0;) {
		Layer *layer = &mlp->layers[l];
		Layer *next = &mlp->layers[l + 1];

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
				    sum * mlp->h_grad_fn(activation);
			}
		}
	}
}

static void stochiastic_gradient_descent(MLP *mlp, TrainingCache *cache,
					 size_t n_samples, float lr)
{
	for (size_t l = 0; l < mlp->n_layers; l++) {
		Layer *layer = &mlp->layers[l];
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

static float t_elapsed(clock_t p_time)
{
	return (float)(clock() - p_time) / CLOCKS_PER_SEC;
}

void train(MLP *mlp, float *X, float *y, size_t iters, float lr,
	   size_t batch_size, size_t n_samples)
{
	clock_t train_start = clock();

	printf("************************"
	       "\n\tTRAINING\n"
	       "************************\n");

	TrainingCache cache;
	init_cache(&cache, mlp, batch_size);

	float clock_iter = 0.0f, clock_batch = 0.0f;
	float clock_fwd = 0.0f, clock_bk = 0.0f, clock_sgd = 0.0f;

	float *temp_X = malloc(mlp->n_inputs * sizeof(float));
	float *temp_y = malloc(mlp->n_outputs * sizeof(float));

	for (size_t i = 0; i <= iters; i++) {
		clock_t iter_start = clock();

		float error = 0.0f;
		shuffle_data(mlp, X, y, temp_X, temp_y, n_samples);

		for (size_t s = 0; s < n_samples; s += batch_size) {
			clock_t batch_start = clock();

			size_t n_current_batch = (batch_size < n_samples - s)
						     ? batch_size
						     : n_samples - s;

			float batch_fraction =
			    (float)n_current_batch / n_samples;

			// forward pass
			clock_t fwd_start = clock();
			forward_prop(mlp, X, &cache, n_current_batch);
			clock_fwd += t_elapsed(fwd_start) * batch_fraction;

			error +=
			    calc_output_delta(mlp, y, &cache, n_current_batch);

			// backward pass
			clock_t bk_start = clock();
			back_prop(mlp, &cache, n_current_batch);
			clock_bk += t_elapsed(bk_start) * batch_fraction;

			clock_t sgd_start = clock();
			stochiastic_gradient_descent(mlp, &cache,
						     n_current_batch, lr);
			clock_sgd += t_elapsed(sgd_start) * batch_fraction;

			clock_batch += t_elapsed(batch_start) * batch_fraction;
		}
		if (i % 100 == 0)
			printf("Error: %5.3f\n", error / n_samples);
		clock_iter += ((float)(clock() - iter_start) / CLOCKS_PER_SEC);
	}

	clock_iter /= iters;
	clock_batch /= iters;
	clock_fwd /= iters;
	clock_bk /= iters;
	clock_sgd /= iters;

	free(temp_X);
	free(temp_y);
	free_cache(&cache, mlp->n_layers);

	printf("**************************"
	       "\n\tFINISHED\n"
	       "**************************\n"
	       "Total time\t: %7.3fs\n"
	       "Ave per iter\t: %7.3fs\n"
	       "Ave per batch\t: %7.3fs\n"
	       "Ave forward\t: %7.3fs\n"
	       "Ave backward\t: %7.3fs\n"
	       "Ave grad desc.\t: %7.3fs\n",
	       t_elapsed(train_start), clock_iter, clock_batch, clock_fwd,
	       clock_bk, clock_sgd);
}
