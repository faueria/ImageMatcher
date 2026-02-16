/*
  Nihal Sandadi
  10/12/2025

  Implementation of equal weighted distance metric
*/
#include "EqualWeightedMetric.h"
#include <algorithm>
#include <stdexcept>

/*
  feat1 : first feature vector
  feat2 : second feature vector
  returns the combined distance with equal weighting

  Combines color and texture histogram distances with equal weights
*/
double EqualWeightedMetric::compute(const std::vector<float>& feat1, const std::vector<float>& feat2) {
    if (feat1.size() != feat2.size()) {
        throw std::invalid_argument("Feature vectors must have same size");
    }

    size_t colorHistSize = 512;
    size_t textureHistSize = 16;

    if (feat1.size() != colorHistSize + textureHistSize) {
        throw std::invalid_argument("Unexpected feature vector size");
    }

    double colorIntersection = 0.0;
    for (size_t i = 0; i < colorHistSize; ++i) {
        colorIntersection += std::min(feat1[i], feat2[i]);
    }
    double colorDistance = 1.0 - colorIntersection;

    double textureIntersection = 0.0;
    for (size_t i = colorHistSize; i < feat1.size(); ++i) {
        textureIntersection += std::min(feat1[i], feat2[i]);
    }
    double textureDistance = 1.0 - textureIntersection;

    return 0.5 * colorDistance + 0.5 * textureDistance;
}