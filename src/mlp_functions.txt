#include "mlp_functions.h"

float sigmoid(float z) { return 1.0f / (1.0f + expf(-z)); }
float sigmoid_delta(float a) { return a * (1.0f - a); }

float simple_threshold(float a, float th) { return a > th; }
float identity(float a, float th) { return a; }

float mse(float y_h, float y) { return powf((y - y_h), 2.0f) * 0.5f; }

void activation_fn(float *restrict z, float *restrict a, size_t s,
		   float (*fn)(float))
{
	for (size_t i = 0; i < s; ++i) {
		a[i] = fn(z[i]);
	}
}

void gradient_fn(float *restrict a, float *restrict d, size_t s,
		 float (*fn)(float))
{
	for (size_t i = 0; i < s; ++i) {
		d[i] = fn(a[i]);
	}
}

void threshold_fn(float *restrict a, float *restrict h, size_t s, float th,
		  float (*fn)(float, float))
{
	for (size_t i = 0; i < s; ++i) {
		h[i] = fn(a[i], th);
	}
}

float cost_fn(float *restrict h, float *restrict y, size_t s,
	      float (*fn)(float, float))
{
	float err = 0.0f;
	for (size_t i = 0; i < s; ++i) {
		err += fn(h[i], y[i]);
	}
	return err / s;
}