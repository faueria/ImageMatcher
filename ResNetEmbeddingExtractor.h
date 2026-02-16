/*
  Nihal Sandadi
  10/12/2025

  Header for ResNet embedding extractor
*/
#pragma once
#include "FeatureExtractor.h"
#include <opencv2/opencv.hpp>
#include <string>
#include <map>

/*
  Extracts the computed ResNet18 embeddings from CSV file
*/
class ResNetEmbeddingExtractor : public FeatureExtractor {
public:
    ResNetEmbeddingExtractor(const std::string& csvFilePath);

    std::vector<float> extract(const cv::Mat& image) override;
    std::vector<float> getEmbeddingByFilename(const std::string& filename) const;
    std::string getName() const override { return "ResNetEmbedding"; }
    size_t getFeatureSize() const override { return 512; }

    bool hasEmbedding(const std::string& filename) const;

private:
    std::map<std::string, std::vector<float>> embeddings;
    std::string csvFilePath;

    void loadEmbeddings();
    std::string getFilenameFromPath(const std::string& fullPath) const;
};