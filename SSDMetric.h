/*
  Nihal Sandadi
  10/12/2025

  Header for SSD distance metric
*/
#pragma once
#include "DistanceMetric.h"

/*
  Distance metric using sum of squared differences
*/
class SSDMetric : public DistanceMetric {
public:
    double compute(const std::vector<float>& feat1, const std::vector<float>& feat2) override;
    std::string getName() const override { return "SSD"; }
};