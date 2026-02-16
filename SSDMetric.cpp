/*
  Nihal Sandadi
  10/12/2025

  Implementation of SSD distance metric
*/
#include "SSDMetric.h"
#include <stdexcept>

/*
  feat1 : first feature vector
  feat2 : second feature vector
  returns a sum of squared differences between vectors

  Computes sum of squared differences between two feature vectors
*/
double SSDMetric::compute(const std::vector<float>& feat1, const std::vector<float>& feat2) {
    if (feat1.size() != feat2.size()) {
        throw std::invalid_argument("Feature vectors must have same size for SSD");
    }

    double ssd = 0.0;
    for (size_t i = 0; i < feat1.size(); ++i) {
        double diff = feat1[i] - feat2[i];
        ssd += diff * diff;
    }

    return ssd;
}