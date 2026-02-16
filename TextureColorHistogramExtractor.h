/*
  Nihal Sandadi
  10/12/2025

  Header for texture and color histogram extractor
*/
#pragma once
#include "FeatureExtractor.h"
#include <opencv2/opencv.hpp>

/*
  Extracts combined color and texture histogram features
*/
class TextureColorHistogramExtractor : public FeatureExtractor {
public:
    TextureColorHistogramExtractor(int colorBins = 8, int textureBins = 16);

    std::vector<float> extract(const cv::Mat& image) override;
    std::string getName() const override { return "TextureColorHistogram"; }
    size_t getFeatureSize() const override {
        return (colorBins * colorBins * colorBins) + textureBins;
    }

private:
    int colorBins;
    int textureBins;

    std::vector<float> computeColorHistogram(const cv::Mat& image) const;
    std::vector<float> computeTextureHistogram(const cv::Mat& image) const;
    void normalizeHistogram(std::vector<float>& histogram) const;
};