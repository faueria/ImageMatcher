/*
  Nihal Sandadi
  10/12/2025

  Implementation of distance metric factory
*/
#include "HistogramIntersectionMetric.h"
#include "DistanceFactory.h"
#include <stdexcept>
#include "WeightedHistogramMetric.h"
#include "EqualWeightedMetric.h"
#include "CosineDistanceMetric.h"
#include "BananaCenterDistance.h"
#include "BasketballDistance.h"

/*
  type : enum value specifying distance metric type
  returns pointer to created distance metric

  Creates distance metric instance based on enum type
*/
std::unique_ptr<DistanceMetric> DistanceFactory::create(Type type) {
    switch (type) {
    case Type::SSD:
        return std::make_unique<SSDMetric>();
    case Type::HISTOGRAM_INTERSECTION:
        return std::make_unique<HistogramIntersectionMetric>();
    case Type::WEIGHTED_HISTOGRAM:
        return std::make_unique<WeightedHistogramMetric>();
    case Type::EQUAL_WEIGHTED:
        return std::make_unique<EqualWeightedMetric>();
    case Type::COSINE:
        return std::make_unique<CosineDistanceMetric>();
    case Type::BASKETBALL:
        return std::make_unique<BasketballDistance>();
    default:
        throw std::invalid_argument("Unknown distance metric");
    }
}

/*
  typeName : string name of distance metric
  returns a pointer to created distance metric

  Creates distance metric instance based on string name
*/
std::unique_ptr<DistanceMetric> DistanceFactory::create(const std::string& typeName) {
    if (typeName == "SSD") {
        return create(Type::SSD);
    }
    else if (typeName == "HistogramIntersection") {
        return create(Type::HISTOGRAM_INTERSECTION);
    }
    else if (typeName == "WeightedHistogram") {
        return create(Type::WEIGHTED_HISTOGRAM);
    }
    else if (typeName == "EqualWeighted") {
        return create(Type::EQUAL_WEIGHTED);
    }
    else if (typeName == "Cosine") {
        return create(Type::COSINE);
    }
    else if (typeName == "Basketball") {
        return create(Type::BASKETBALL);
    }
    else {
        throw std::invalid_argument("Unknown distance metric: " + typeName);
    }
}