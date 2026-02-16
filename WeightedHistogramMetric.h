/*
  Nihal Sandadi
  10/12/2025

  Header for weighted histogram distance metric
*/
#pragma once
#include "DistanceMetric.h"

/*
  Distance metric with weighted combination of multiple histograms
*/
class WeightedHistogramMetric : public DistanceMetric {
public:
    double compute(const std::vector<float>& feat1, const std::vector<float>& feat2) override;
    std::string getName() const override { return "WeightedHistogram"; }
};