#pragma once
#include "FeatureExtractor.h"
#include <opencv2/opencv.hpp>

class BananaCenterExtractor : public FeatureExtractor {
public:
    BananaCenterExtractor();

    std::vector<float> extract(const cv::Mat& image) override;
    std::string getName() const override { return "BananaCenter"; }
    size_t getFeatureSize() const override { return 546; }

    std::vector<float> computeBananaColorFeatures(const cv::Mat& image) const;
    std::vector<float> computeCenterShapeFeature(const cv::Mat& image) const;
    std::vector<float> getResNetEmbedding(const std::string& filename) const;
    cv::Mat extractCenterRegion(const cv::Mat& image) const;
    bool isYellowColor(const cv::Vec3b& pixel) const;
};