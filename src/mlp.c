#include "mlp.h"

static void gen_weights(float *W, float n, float x_lim, pcg32_random_t *pcg_r)
{
	for (size_t r = 0; r < n; ++r) {
		float scale = (float)pcg32_random_r(pcg_r) / (float)UINT32_MAX;
		W[r] = scale * 2.0f * x_lim - x_lim;
	}
}

void init_mlp(MLP *perp, size_t i, size_t n, size_t o)
{
	perp->num_inputs = i;
	perp->num_neurons = n;
	perp->num_outputs = o;

	perp->in_weights = calloc(i * n, sizeof(float));
	perp->out_weights = calloc(n * o, sizeof(float));

	perp->in_bias = calloc(n, sizeof(float));
	perp->out_bias = calloc(o, sizeof(float));

	pcg32_random_t rng;
	pcg32_srandom_r(&rng, time(NULL) ^ (intptr_t)&printf, (intptr_t)&rng);

	float x_lim = sqrtf(6.0f / (i + o));

	gen_weights(perp->in_weights, i * n, x_lim, &rng);
	gen_weights(perp->out_weights, n * o, x_lim, &rng);

	perp->activation_fn = sigmoid;
	perp->gradient_fn = sigmoid_delta;
	perp->threshold_fn = simple_threshold;
	perp->cost_fn = mse;
}

void free_mlp(MLP *perp)
{
	free(perp->in_weights);
	free(perp->out_weights);
	free(perp->in_bias);
	free(perp->out_bias);
}