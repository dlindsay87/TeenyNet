#ifndef __METRICS_H__
#define __METRICS_H__

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define EPS 1e-6f

float accuracy(const float *y_targ, const float *h_pred, size_t n_samples);

void precision(const float *y_targ, const float *h_pred, size_t n_samples);

void recall(const float *y_targ, const float *h_pred, size_t n_samples);

void specificity(const float *y_targ, const float *h_pred, size_t n_samples);

void score_board(const float *y_targ, const float *h_pred, size_t n_samples);

// need regression metrics

#endif
