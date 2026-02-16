/*
  Nihal Sandadi
  10/12/2025

  Implementation of feature extractor factory
*/
#include "MultiHistogramExtractor.h"
#include "HistogramExtractor.h"
#include "CenterPatchExtractor.h"
#include "FeatureFactory.h"
#include "TextureColorHistogramExtractor.h"
#include "BananaCenterExtractor.h"
#include "ResNetEmbeddingExtractor.h"
#include "BasketballExtractor.h"

/*
  type : enum value specifying feature extractor type
  returns a pointer to created feature extractor

  Creates feature extractor instance based the enum type
*/
std::unique_ptr<FeatureExtractor> FeatureFactory::create(Type type) {
    switch (type) {
    case Type::CENTER_PATCH:
        return std::make_unique<CenterPatchExtractor>();
    case Type::RGB_HISTOGRAM:
        return std::make_unique<HistogramExtractor>(HistogramExtractor::ColorSpace::RGB, 8, true);
    case Type::RG_CHROMATICITY_HISTOGRAM:
        return std::make_unique<HistogramExtractor>(HistogramExtractor::ColorSpace::RG_CHROMATICITY, 16, true);
    case Type::MULTI_HISTOGRAM:
        return std::make_unique<MultiHistogramExtractor>(8);
    case Type::TEXTURE_COLOR_HISTOGRAM:
        return std::make_unique<TextureColorHistogramExtractor>(8, 16);
    case Type::RESNET_EMBEDDING:
        return std::make_unique<ResNetEmbeddingExtractor>(
            "C:\\Users\\Nihal Sandadi\\Desktop\\computer vision\\hw2\\ImageMatcher\\ImageMatcher\\ResNet18_olym.csv");
    case Type::BASKETBALL:
        return std::make_unique<BasketballExtractor>();
    default:
        throw std::invalid_argument("Unknown feature type");
    }
}

/*
  typeName : string name of feature extractor
  returns a pointer to created feature extractor

  Creates feature extractor instance based on the string name
*/
std::unique_ptr<FeatureExtractor> FeatureFactory::create(const std::string& typeName) {
    if (typeName == "CenterPatch") {
        return create(Type::CENTER_PATCH);
    }
    else if (typeName == "RGB_Histogram") {
        return create(Type::RGB_HISTOGRAM);
    }
    else if (typeName == "RG_Chromaticity_Histogram") {
        return create(Type::RG_CHROMATICITY_HISTOGRAM);
    }
    else if (typeName == "MultiHistogram") {
        return create(Type::MULTI_HISTOGRAM);
    }
    else if (typeName == "TextureColorHistogram") {
        return create(Type::TEXTURE_COLOR_HISTOGRAM);
    }
    else if (typeName == "ResNetEmbedding") {
        return create(Type::RESNET_EMBEDDING);
    }
    else if (typeName == "Basketball") {
        return create(Type::BASKETBALL);
    }
    else {
        throw std::invalid_argument("Unknown feature type: " + typeName);
    }
}