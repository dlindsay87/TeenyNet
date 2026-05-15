#ifndef __MLP_FN_H__
#define __MLP_FN_H__

#include <math.h>
#include <stdlib.h>

// loss functions
static inline float mean_square_error(float y, float h)
{
	return powf((y - h), 2);
}

static inline float binary_cross_entropy(float y, float h)
{
	return -y * logf(h) - (1 - y) * logf(1 - h);
}

static inline float bce_delta(float y, float h)
{
	return (h - y) / (h * (1 - h));
}

// activation functions
static inline float relu(float z) { return (z < 0) ? 0 : z; }

static inline float sigmoid(float z) { return 1.0f / (1.0f + expf(-z)); }

static inline float hyper_tanh(float z)
{
	return (expf(z) - expf(-z)) / (expf(z) + expf(-z));
}

// gradient functions
static inline float relu_delta(float a) { return (a <= 0) ? 0 : 1; }

static inline float sigmoid_delta(float a) { return a * (1.0f - a); }

static inline float hyper_tanh_delta(float a) { return 1 - powf(a, 2); }

// output functions
static inline float identity(float a) { return a; }

static inline float threshold(float a) { return a > 0.5f; }

/*
float loss_fn(const float *y_targs, const float *h_preds, size_t n_samples,
	      float (*lo_fn)(float, float))
{
	float err = 0.0f;
	for (size_t s = 0; s < n_samples; s++) {
		err += lo_fn(y_targs[s], h_preds[s]);
	}
	return err / n_samples;
}
void activation_fn(const float *inputs, float *outputs, size_t n_samples,
		   float (*act_fn)(float))
{
	for (size_t s = 0; s < n_samples; s++) {
		outputs[s] = act_fn(inputs[s]);
	}
}
void gradient_fn(const float *activations, float *gradients, size_t n_samples,
		 float (*grad_fn)(float))
{
	for (size_t s = 0; s < n_samples; s++) {
		gradients[s] = grad_fn(activations[s]);
	}
}
void output_fn(const float *activations, float *outputs, size_t n_samples,
	       float (*out_fn)(float))
{
	for (size_t s = 0; s < n_samples; s++) {
		outputs[s] = out_fn(activations[s]);
	}
}*/

#endif
