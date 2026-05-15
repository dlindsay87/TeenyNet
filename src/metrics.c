#include "metrics.h"

// private helpers
static int equates(float a, float b) { return fabs(a - b) < EPS; }

static float s_acc(size_t correct_predictions, size_t n_samples)
{
	float acc_score = correct_predictions / (n_samples + EPS);
	printf("Accuracy:\t%7.3f%%\n", acc_score * 100);
	return acc_score;
}

static float s_prec(size_t true_positives, size_t false_positives)
{
	float prec_score =
	    true_positives / (true_positives + false_positives + EPS);
	printf("Precision:\t%7.3f%%\n", prec_score * 100);
	return prec_score;
}

static float s_rec(size_t true_positives, size_t false_negatives)
{
	float recall_score =
	    true_positives / (true_positives + false_negatives + EPS);
	printf("Recall:\t\t%7.3f%%\n", recall_score * 100);
	return recall_score;
}

static float s_spec(size_t true_negatives, size_t false_positives)
{
	float spec_score =
	    true_negatives / (true_negatives + false_positives + EPS);
	printf("Specificity:\t%7.3f%%\n", spec_score * 100);
	return spec_score;
}

static float f1_score(float precision, float recall)
{
	float f1 = 2 * precision * recall / (precision + recall + EPS);
	printf("F1 score:\t%8.4f\n", f1);
	return f1;
}

// accessible metrics
float accuracy(const float *y_targ, const float *h_pred, size_t n_samples)
{
	size_t correct_predictions = 0;
	for (size_t s = 0; s < n_samples; s++) {
		correct_predictions += equates(y_targ[s], h_pred[s]);
	}
	return s_acc(correct_predictions, n_samples);
}

void precision(const float *y_targ, const float *h_pred, size_t n_samples)
{
	size_t true_positives = 0;
	size_t false_positives = 0;
	for (size_t s = 0; s < n_samples; s++) {
		true_positives +=
		    equates(y_targ[s], 1) && equates(1, h_pred[s]);
		false_positives +=
		    equates(y_targ[s], 0) && equates(1, h_pred[s]);
	}
	s_prec(true_positives, false_positives);
}

void recall(const float *y_targ, const float *h_pred, size_t n_samples)
{
	size_t true_positives = 0;
	size_t false_negatives = 0;
	for (size_t s = 0; s < n_samples; s++) {
		true_positives +=
		    equates(y_targ[s], 1) && equates(1, h_pred[s]);
		false_negatives +=
		    equates(y_targ[s], 1) && equates(0, h_pred[s]);
	}
	s_rec(true_positives, false_negatives);
}

void specificity(const float *y_targ, const float *h_pred, size_t n_samples)
{
	size_t true_negatives = 0;
	size_t false_positives = 0;
	for (size_t s = 0; s < n_samples; s++) {
		true_negatives +=
		    equates(y_targ[s], 0) && equates(0, h_pred[s]);
		false_positives +=
		    equates(y_targ[s], 0) && equates(1, h_pred[s]);
	}
	s_spec(true_negatives, false_positives);
}

void score_board(const float *y_targ, const float *h_pred, size_t n_samples)
{
	size_t correct_predictions = 0;
	size_t true_positives = 0;
	size_t false_positives = 0;
	size_t true_negatives = 0;
	size_t false_negatives = 0;
	for (size_t s = 0; s < n_samples; s++) {
		correct_predictions += equates(y_targ[s], h_pred[s]);
		true_positives +=
		    equates(y_targ[s], 1) && equates(1, h_pred[s]);
		false_positives +=
		    equates(y_targ[s], 0) && equates(1, h_pred[s]);
		true_negatives +=
		    equates(y_targ[s], 0) && equates(0, h_pred[s]);
		false_negatives +=
		    equates(y_targ[s], 1) && equates(0, h_pred[s]);
	}

	printf("************************" //
	       "\n\tSCOREBOARD\n"	  //
	       "************************\n");

	s_acc(correct_predictions, n_samples);
	float prec = s_prec(true_positives, false_positives);
	float rec = s_rec(true_positives, false_negatives);
	s_spec(true_negatives, false_positives);
	f1_score(prec, rec);
}