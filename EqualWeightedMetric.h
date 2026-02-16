/*
  Nihal Sandadi
  10/12/2025

  Header for equal weighted distance metric
*/
#pragma once
#include "DistanceMetric.h"

/*
  Distance metric that equally weights color and texture features
*/
class EqualWeightedMetric : public DistanceMetric {
public:
    double compute(const std::vector<float>& feat1, const std::vector<float>& feat2) override;
    std::string getName() const override { return "EqualWeighted"; }
};