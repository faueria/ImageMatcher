/*
  Nihal Sandadi
  10/12/2025

  Header for histogram intersection distance metric
*/
#pragma once
#include "DistanceMetric.h"
#include <vector>

/*
  Distance metric using histogram intersection for comparing histograms
*/
class HistogramIntersectionMetric : public DistanceMetric {
public:
    double compute(const std::vector<float>& feat1, const std::vector<float>& feat2) override;
    std::string getName() const override { return "HistogramIntersection"; }

private:
    double computeIntersection(const std::vector<float>& hist1, const std::vector<float>& hist2) const;
};