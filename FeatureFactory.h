/*
  Nihal Sandadi
  10/12/2025

  Header for feature extractor factory
*/
#pragma once
#include "FeatureExtractor.h"
#include "CenterPatchExtractor.h"
#include <memory>
#include <string>

/*
  Factory class for creating feature extractor instances
*/
class FeatureFactory {
public:
    enum class Type {
        CENTER_PATCH,
        RGB_HISTOGRAM,
        RG_CHROMATICITY_HISTOGRAM,
        MULTI_HISTOGRAM,
        TEXTURE_COLOR_HISTOGRAM,
        RESNET_EMBEDDING,
        BASKETBALL
    };

    static std::unique_ptr<FeatureExtractor> create(Type type);
    static std::unique_ptr<FeatureExtractor> create(const std::string& typeName);
};