#ifndef __MLP_TRAIN_H__
#define __MLP_TRAIN_H__

#include <string.h>

#include "mlp_structs.h"

// forward prop
void predict(MLP *mlp, float *X, float *h_pred, size_t n_samples);

// training
void train(MLP *mlp, float *X, float *y, size_t iters, float lr,
	   size_t batch_size, size_t n_samples);

// a metric

#endif
