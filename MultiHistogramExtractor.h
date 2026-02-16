/*
  Nihal Sandadi
  10/12/2025

  Header for multi-histogram feature extractor
*/
#pragma once
#include "FeatureExtractor.h"
#include <opencv2/opencv.hpp>

/*
  Extracts multiple histograms from different image regions
*/
class MultiHistogramExtractor : public FeatureExtractor {
public:
    MultiHistogramExtractor(int binsPerChannel = 8);

    std::vector<float> extract(const cv::Mat& image) override;
    std::string getName() const override { return "MultiHistogram"; }
    size_t getFeatureSize() const override { return 2 * binsPerChannel * binsPerChannel * binsPerChannel; }

private:
    int binsPerChannel;

    std::vector<float> computeRGBHistogram(const cv::Mat& image) const;
    void normalizeHistogram(std::vector<float>& histogram) const;
};