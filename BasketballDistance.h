/*
  Nihal Sandadi
  10/12/2025

  Header for basketball distance metric
*/
#pragma once
#include "DistanceMetric.h"

/*
  Custom distance metric for classic features + dnn
*/
class BasketballDistance : public DistanceMetric {
public:
    double compute(const std::vector<float>& feat1, const std::vector<float>& feat2) override;
    std::string getName() const override { return "Basketball"; }
};