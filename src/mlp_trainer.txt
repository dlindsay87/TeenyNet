#include "mlp_trainer.h"

void predict(MLP *perp, float *X, float *h, size_t samples)
{
	size_t sn = samples * perp->num_neurons;
	size_t so = samples * perp->num_outputs;

	float Z1[sn];
	float S1[sn];

	float Z2[so];
	float S2[so];

	cross_product_avx2(X, perp->in_weights, perp->in_bias, Z1, samples,
			   perp->num_inputs, perp->num_neurons, 0, 0);

	activation_fn(Z1, S1, sn, perp->activation_fn);

	cross_product_avx2(S1, perp->out_weights, perp->out_bias, Z2, samples,
			   perp->num_neurons, perp->num_outputs, 0, 0);

	activation_fn(Z2, S2, so, perp->activation_fn);

	threshold_fn(S2, h, so, 0.5f, perp->threshold_fn);
}

static MLP_Space alloc_workspace(const MLP *p, size_t samples)
{
	MLP_Space w = {0};

	w.sn = samples * p->num_neurons;
	w.so = samples * p->num_outputs;

	w.no = p->num_neurons * p->num_outputs;
	w.in = p->num_inputs * p->num_neurons;

	size_t total = w.sn + w.sn + // Z1, S1
		       w.so + w.so + // Z2, S2
		       w.sn +	     // d1
		       w.so +	     // d2
		       w.in +	     // Wi_g
		       w.no +	     // Wo_g
		       w.sn;	     // c_d2_wo

	float *buf;
	posix_memalign((void **)&buf, 64, total * sizeof(float));

	w.buffer = buf;

	// slice into arrays
	float *pbuf = buf;

	w.Z1 = pbuf;
	pbuf += w.sn;
	w.S1 = pbuf;
	pbuf += w.sn;
	w.Z2 = pbuf;
	pbuf += w.so;
	w.S2 = pbuf;
	pbuf += w.so;
	w.d1 = pbuf;
	pbuf += w.sn;
	w.d2 = pbuf;
	pbuf += w.so;
	w.Wi_g = pbuf;
	pbuf += w.in;
	w.Wo_g = pbuf;
	pbuf += w.no;
	w.c_d2_wo = pbuf;
	pbuf += w.sn;

	return w;
}

static void dealloc_workspace(MLP_Space *w)
{
	free(w->buffer);
	w->buffer = NULL;
}

void train(MLP *perp, float *X, float *y, size_t samples, size_t iters,
	   float lr)
{
	MLP_Space w = alloc_workspace(perp, samples);

	float *restrict Z1 = w.Z1;
	float *restrict S1 = w.S1;
	float *restrict Z2 = w.Z2;
	float *restrict S2 = w.S2;
	float *restrict d1 = w.d1;
	float *restrict d2 = w.d2;
	float *restrict Wi_g = w.Wi_g;
	float *restrict Wo_g = w.Wo_g;
	float *restrict c_d2_wo = w.c_d2_wo;

	float *restrict W_in = perp->in_weights;
	float *restrict b_in = perp->in_bias;
	float *restrict W_out = perp->out_weights;
	float *restrict b_out = perp->out_bias;

	// float errors[iters];

	// effective lr
	lr /= samples;

	for (size_t it = 0; it < iters; ++it) {

		// Predict output

		cross_product_avx2(X, W_in, b_in, Z1, samples, perp->num_inputs,
				   perp->num_neurons, 0, 0);

		activation_fn(Z1, S1, w.sn, perp->activation_fn);

		cross_product_avx2(S1, W_out, b_out, Z2, samples,
				   perp->num_neurons, perp->num_outputs, 0, 0);

		activation_fn(Z2, S2, w.so, perp->activation_fn);

		float error = cost_fn(S2, y, w.so, perp->cost_fn);
		if (it % 100 == 0 || it + 1 == iters)
			printf("%zu: %7.6f\n", it, error);
		// errors[it] = error;

		// Update output weights

		gradient_fn(S2, d2, w.so, perp->gradient_fn);

		for (size_t o = 0; o < w.so; ++o) {
			d2[o] *= S2[o] - y[o];
		}

		cross_product_avx2(S1, d2, NULL, Wo_g, perp->num_neurons,
				   samples, perp->num_outputs, 1, 0);

		for (size_t o = 0; o < w.no; ++o) {
			W_out[o] -= Wo_g[o] * lr;
		}

		// Update output bias

		for (size_t o = 0; o < perp->num_outputs; ++o) {
			float row_sum = 0.0f;
			for (size_t s = 0; s < samples; ++s)
				row_sum += d2[s * perp->num_outputs + o];
			b_out[o] -= row_sum * lr;
		}

		// Update input weights

		gradient_fn(S1, d1, w.sn, perp->gradient_fn);

		cross_product_avx2(d2, W_out, NULL, c_d2_wo, samples,
				   perp->num_outputs, perp->num_neurons, 0, 1);

		for (size_t i = 0; i < w.sn; ++i) {
			d1[i] *= c_d2_wo[i];
		}

		cross_product_avx2(X, d1, NULL, Wi_g, perp->num_inputs, samples,
				   perp->num_neurons, 1, 0);

		for (size_t i = 0; i < w.in; ++i) {
			W_in[i] -= Wi_g[i] * lr;
		}

		// Update input bias

		for (size_t n = 0; n < perp->num_neurons; ++n) {
			float row_sum = 0.0f;
			for (size_t s = 0; s < samples; ++s)
				row_sum += d1[s * perp->num_neurons + n];
			b_in[n] -= row_sum * lr;
		}
	}

	dealloc_workspace(&w);
}
