/*
  Nihal Sandadi
  10/12/2025

  Implementation of cosine distance metric
*/
#include "CosineDistanceMetric.h"
#include <cmath>
#include <stdexcept>

/*
  const std::vector<float>& feat1 : first feature vector
  const std::vector<float>& feat2 : second feature vector
  returns double : cosine distance between vectors (0 = identical, 1 = different)

  Computes cosine distance between two feature vectors
*/
double CosineDistanceMetric::compute(const std::vector<float>& feat1, const std::vector<float>& feat2) {
    if (feat1.size() != feat2.size()) {
        throw std::invalid_argument("Feature vectors must have same size for cosine distance");
    }

    double similarity = computeCosineSimilarity(feat1, feat2);
    return 1.0 - similarity;
}

/*
  const std::vector<float>& v1 : first vector
  const std::vector<float>& v2 : second vector
  returns double : cosine similarity between vectors

  Computes cosine similarity using dot product and vector norms
*/
double CosineDistanceMetric::computeCosineSimilarity(const std::vector<float>& v1, const std::vector<float>& v2) const {
    double dotProduct = 0.0;
    double norm1 = 0.0;
    double norm2 = 0.0;

    for (size_t i = 0; i < v1.size(); ++i) {
        dotProduct += v1[i] * v2[i];
        norm1 += v1[i] * v1[i];
        norm2 += v2[i] * v2[i];
    }

    if (norm1 == 0 || norm2 == 0) {
        return 0.0;
    }

    return dotProduct / (std::sqrt(norm1) * std::sqrt(norm2));
}