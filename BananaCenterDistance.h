#pragma once
#include "DistanceMetric.h"

class BananaCenterDistance : public DistanceMetric {
public:
    double compute(const std::vector<float>& feat1, const std::vector<float>& feat2) override;
    std::string getName() const override { return "BananaCenter"; }

private:
    double computeColorDistance(const std::vector<float>& color1, const std::vector<float>& color2) const;
    double computeShapeDistance(float shape1, float shape2) const;
    double computeResNetDistance(const std::vector<float>& resnet1, const std::vector<float>& resnet2) const;
};