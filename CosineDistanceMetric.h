/*
  Nihal Sandadi
  10/12/2025

  Header for cosine distance metric
*/
#pragma once
#include "DistanceMetric.h"

/*
  Distance metric using cosine similarity for high-dimensional vectors
*/
class CosineDistanceMetric : public DistanceMetric {
public:
    double compute(const std::vector<float>& feat1, const std::vector<float>& feat2) override;
    std::string getName() const override { return "Cosine"; }

private:
    double computeCosineSimilarity(const std::vector<float>& v1, const std::vector<float>& v2) const;
};