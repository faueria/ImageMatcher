/*
  Nihal Sandadi
  10/12/2025

  Implementation of weighted histogram distance metric
*/
#include "WeightedHistogramMetric.h"
#include <algorithm>
#include <stdexcept>

/*
  feat1 : first multi-histogram feature vector
  feat2 : second multi-histogram feature vector
  returns a weighted distance between histograms

  Computes weighted combination of whole image and center region histogram distances
*/
double WeightedHistogramMetric::compute(const std::vector<float>& feat1, const std::vector<float>& feat2) {
    if (feat1.size() != feat2.size()) {
        throw std::invalid_argument("Feature vectors must have same size");
    }

    size_t halfSize = feat1.size() / 2;

    double wholeIntersection = 0.0;
    for (size_t i = 0; i < halfSize; ++i) {
        wholeIntersection += std::min(feat1[i], feat2[i]);
    }
    double wholeDistance = 1.0 - wholeIntersection;

    double centerIntersection = 0.0;
    for (size_t i = halfSize; i < feat1.size(); ++i) {
        centerIntersection += std::min(feat1[i], feat2[i]);
    }
    double centerDistance = 1.0 - centerIntersection;

    return (0.6 * wholeDistance) + (0.4 * centerDistance);
}