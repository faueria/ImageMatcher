#include "BananaCenterDistance.h"
#include <cmath>
#include <algorithm>

double BananaCenterDistance::compute(const std::vector<float>& feat1, const std::vector<float>& feat2) {
    if (feat1.size() != 546 || feat2.size() != 546) {
        return 1.0;
    }

    // Split features into components
    // ResNet: 0-511, Color: 512-543, Shape: 544, DensityPenalty: 545

    std::vector<float> resnet1(feat1.begin(), feat1.begin() + 512);
    std::vector<float> resnet2(feat2.begin(), feat2.begin() + 512);

    std::vector<float> color1(feat1.begin() + 512, feat1.begin() + 544);
    std::vector<float> color2(feat2.begin() + 512, feat2.begin() + 544);

    float shape1 = feat1[544];
    float shape2 = feat2[544];

    float densityPenalty1 = feat1[545];
    float densityPenalty2 = feat2[545];

    double colorDist = computeColorDistance(color1, color2);
    double shapeDist = computeShapeDistance(shape1, shape2);
    double resnetDist = computeResNetDistance(resnet1, resnet2);

    // NEW: Add density penalty to distance
    double densityPenalty = (densityPenalty1 + densityPenalty2) * 0.5;

    return 0.3 * colorDist + 0.4 * shapeDist + 0.2 * resnetDist + 0.1 * densityPenalty;
}

double BananaCenterDistance::computeColorDistance(const std::vector<float>& color1, const std::vector<float>& color2) const {
    // Histogram intersection for color similarity
    double intersection = 0.0;
    for (size_t i = 0; i < color1.size(); ++i) {
        intersection += std::min(color1[i], color2[i]);
    }
    return 1.0 - intersection; // Convert to distance
}

double BananaCenterDistance::computeShapeDistance(float shape1, float shape2) const {
    // Shape feature measures curvature (bananas have high curvature)
    // We want images with similar curvature levels to be close
    return std::abs(shape1 - shape2);
}

double BananaCenterDistance::computeResNetDistance(const std::vector<float>& resnet1, const std::vector<float>& resnet2) const {
    // Cosine distance for high-dimensional vectors
    double dotProduct = 0.0;
    double norm1 = 0.0;
    double norm2 = 0.0;

    for (size_t i = 0; i < resnet1.size(); ++i) {
        dotProduct += resnet1[i] * resnet2[i];
        norm1 += resnet1[i] * resnet1[i];
        norm2 += resnet2[i] * resnet2[i];
    }

    if (norm1 == 0 || norm2 == 0) return 1.0;

    double cosineSim = dotProduct / (std::sqrt(norm1) * std::sqrt(norm2));
    return 1.0 - cosineSim;
}