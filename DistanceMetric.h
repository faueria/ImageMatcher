/*
  Nihal Sandadi
  10/12/2025

  Header for distance metric interface
*/
#pragma once
#include <vector>
#include <string>

/*
  Base interface for all distance metrics
*/
class DistanceMetric {
public:
    virtual ~DistanceMetric() = default;
    virtual double compute(const std::vector<float>& feat1, const std::vector<float>& feat2) = 0;
    virtual std::string getName() const = 0;
};