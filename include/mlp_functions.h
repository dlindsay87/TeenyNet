#ifndef __MLP_FUNC_H__
#define __MLP_FUNC_H__

#include <math.h>
#include <stdlib.h>

float sigmoid(float z);
float sigmoid_delta(float a);

float simple_threshold(float a, float th);
float identity(float a, float th);

float mse(float y_h, float y);

void activation_fn(float *restrict z, float *restrict a, size_t s,
		   float (*fn)(float));

void gradient_fn(float *restrict a, float *restrict d, size_t s,
		 float (*fn)(float));

void threshold_fn(float *restrict a, float *restrict h, size_t s, float th,
		  float (*fn)(float, float));

float cost_fn(float *restrict h, float *restrict y, size_t s,
	      float (*fn)(float, float));

#endif
