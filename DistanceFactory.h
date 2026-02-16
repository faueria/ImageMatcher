/*
  Nihal Sandadi
  10/12/2025

  Header for distance metric factory
*/
#pragma once
#include "DistanceMetric.h"
#include "SSDMetric.h"
#include <memory>
#include <string>

/*
  Factory class for creating distance metric instances
*/
class DistanceFactory {
public:
    enum class Type {
        SSD,
        HISTOGRAM_INTERSECTION,
        WEIGHTED_HISTOGRAM,
        EQUAL_WEIGHTED,
        COSINE,
        BASKETBALL
    };

    static std::unique_ptr<DistanceMetric> create(Type type);
    static std::unique_ptr<DistanceMetric> create(const std::string& typeName);
};