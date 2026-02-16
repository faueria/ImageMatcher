/*
  Nihal Sandadi
  10/12/2025

  Header for basketball feature extractor
*/
#pragma once
#include "FeatureExtractor.h"
#include <opencv2/opencv.hpp>
#include <map>
#include <string>

/*
  Feature extractor for basketball detection that combines traditional
  computer vision features with deep neural network embeddings
*/
class BasketballExtractor : public FeatureExtractor {
public:
    BasketballExtractor();

    std::vector<float> extract(const cv::Mat& image) override;
    std::vector<float> extractWithFilename(const cv::Mat& image, const std::string& filename);
    std::string getName() const override { return "Basketball"; }
    size_t getFeatureSize() const override { return 514; }
    std::vector<float> computeBasketballFeatures(const cv::Mat& image) const;
    std::vector<float> getResNetEmbedding(const std::string& filename) const;

    cv::Mat extractCenterRegion(const cv::Mat& image) const;

    static std::map<std::string, std::vector<float>> resnetEmbeddings;
    static bool embeddingsLoaded;
    void loadResNetEmbeddings();
    std::string getFilenameFromPath(const std::string& fullPath) const;

private:


};