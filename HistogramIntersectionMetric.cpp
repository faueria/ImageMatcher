/*
  Nihal Sandadi
  10/12/2025

  Implementation of histogram intersection distance metric
*/
#include "HistogramIntersectionMetric.h"
#include <algorithm>
#include <stdexcept>

/*
  feat1 : first histogram feature vector
  feat2 : second histogram feature vector
  returns a histogram intersection distance 0 to 1

  Computes histogram intersection distance between two feature vectors
*/
double HistogramIntersectionMetric::compute(const std::vector<float>& feat1, const std::vector<float>& feat2) {
    if (feat1.size() != feat2.size()) {
        throw std::invalid_argument("Feature vector size doesn't match");
    }

    return computeIntersection(feat1, feat2);
}

/*
  hist1 : first histogram
  hist2 : second histogram
  returns a histogram intersection distance

  Computes histogram intersection and converts to distance metric
*/
double HistogramIntersectionMetric::computeIntersection(const std::vector<float>& hist1, const std::vector<float>& hist2) const {
    double intersection = 0.0;

    for (size_t i = 0; i < hist1.size(); ++i) {
        intersection += std::min(hist1[i], hist2[i]);
    }

    return 1.0 - intersection;
}