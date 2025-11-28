#ifndef __MLP_TRAINER_H__
#define __MLP_TRAINER_H__

#include "matrix_math.h"
#include "mlp.h"

typedef struct MLP_Space {
	size_t sn, so;
	size_t no, in;

	float *Z1, *S1, *Z2, *S2;
	float *d1, *d2;
	float *Wi_g, *Wo_g;
	float *c_d2_wo;

	float *buffer; // single contiguous allocation
} MLP_Space;

void predict(MLP *perp, float *X, float *h, size_t samples);

void train(MLP *perp, float *X, float *y, size_t samples, size_t iters,
	   float lr);

#endif
