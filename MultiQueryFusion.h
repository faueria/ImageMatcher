/*
  Nihal Sandadi
  10/12/2025

  Header for multi-query fusion system
*/
#pragma once
#include "FeatureExtractor.h"
#include "DistanceMetric.h"
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <memory>

#ifdef __has_include
#   if __has_include(<filesystem>)
#       include <filesystem>
namespace fs = std::filesystem;
#   elif __has_include(<experimental/filesystem>)
#       include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#   endif
#endif

/*
  Combines multiple query images to find matches using average distance
*/
class MultiQueryFusion {
public:
    MultiQueryFusion(std::unique_ptr<FeatureExtractor> featureExtractor,
        std::unique_ptr<DistanceMetric> distanceMetric);

    std::vector<std::pair<std::string, double>> findMatches(
        const std::vector<std::string>& queryPaths,
        const std::string& databaseDir,
        int numMatches = 10);

private:
    std::unique_ptr<FeatureExtractor> featureExtractor;
    std::unique_ptr<DistanceMetric> distanceMetric;

    std::vector<std::string> getImageFiles(const std::string& directory) const;
};