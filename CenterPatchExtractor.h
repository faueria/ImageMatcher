/*
  Nihal Sandadi
  10/12/2025

  Header for center patch feature extractor
*/
#pragma once
#include "FeatureExtractor.h"

/*
  Extracts a square patch from the center of images as feature vector
*/
class CenterPatchExtractor : public FeatureExtractor {
public:
    CenterPatchExtractor(int patchSize = 7);
    std::vector<float> extract(const cv::Mat& image) override;
    std::string getName() const override { return "CenterPatch"; }
    size_t getFeatureSize() const override { return patchSize * patchSize * 3; }

private:
    int patchSize;
    void validateImage(const cv::Mat& image) const;
};