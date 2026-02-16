/*
  Nihal Sandadi
  10/12/2025

  Header for feature extractor interface
*/
#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

/*
  Base interface for all feature extractors
*/
class FeatureExtractor {
public:
    virtual ~FeatureExtractor() = default;
    virtual std::vector<float> extract(const cv::Mat& image) = 0;
    virtual std::string getName() const = 0;
    virtual size_t getFeatureSize() const = 0;
};