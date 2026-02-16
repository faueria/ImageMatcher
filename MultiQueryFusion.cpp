/*
  Nihal Sandadi
  10/12/2025

  Implementation of multi-query fusion system
*/
#include "MultiQueryFusion.h"
#include <iostream>
#include <stdexcept>
#include <numeric>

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
  featureExtractor : method to extract image features
  distanceMetric : method to compare features

  Constructs multi-query fusion with specified feature and distance methods
*/
MultiQueryFusion::MultiQueryFusion(std::unique_ptr<FeatureExtractor> featureExtractor,
    std::unique_ptr<DistanceMetric> distanceMetric)
    : featureExtractor(std::move(featureExtractor))
    , distanceMetric(std::move(distanceMetric)) {
}

/*
  queryPaths : paths to multiple query images
  databaseDir : directory containing images to search
  numMatches : number of best matches to return
  returns a list of matches with average distances

  Finds database images with lowest average distance to all query images
*/
std::vector<std::pair<std::string, double>> MultiQueryFusion::findMatches(
    const std::vector<std::string>& queryPaths,
    const std::string& databaseDir,
    int numMatches) {

    std::cout << "=== MULTI-QUERY FUSION ===" << std::endl;
    std::cout << "Using " << queryPaths.size() << " query images" << std::endl;

    std::vector<std::vector<float>> queryFeatures;
    for (size_t i = 0; i < queryPaths.size(); ++i) {
        cv::Mat image = cv::imread(queryPaths[i], cv::IMREAD_COLOR);
        if (image.empty()) {
            throw std::runtime_error("Cannot load query image: " + queryPaths[i]);
        }
        auto features = featureExtractor->extract(image);
        queryFeatures.push_back(features);
        std::cout << "Query " << (i + 1) << ": " << queryPaths[i] << std::endl;
    }

    auto imageFiles = getImageFiles(databaseDir);
    if (imageFiles.empty()) {
        throw std::runtime_error("No images found in database directory");
    }
    std::cout << "Searching through " << imageFiles.size() << " database images..." << std::endl;

    std::vector<std::pair<std::string, double>> results;

    for (const auto& filename : imageFiles) {
        cv::Mat dbImage = cv::imread(filename, cv::IMREAD_COLOR);
        if (!dbImage.empty()) {
            auto dbFeatures = featureExtractor->extract(dbImage);

            double totalDistance = 0.0;
            for (const auto& qFeatures : queryFeatures) {
                double dist = distanceMetric->compute(qFeatures, dbFeatures);
                totalDistance += dist;
            }
            double avgDistance = totalDistance / queryFeatures.size();

            results.emplace_back(filename, avgDistance);
        }
    }

    std::sort(results.begin(), results.end(),
        [](const auto& a, const auto& b) { return a.second < b.second; });

    if (numMatches > results.size()) {
        numMatches = static_cast<int>(results.size());
    }

    std::cout << "Multi-query fusion completed!" << std::endl;
    return std::vector<std::pair<std::string, double>>(
        results.begin(), results.begin() + numMatches);
}

/*
  directory : directory to search for images
  returns a list of image file paths

  Gets all image files from directory with supported extensions
*/
std::vector<std::string> MultiQueryFusion::getImageFiles(const std::string& directory) const {
    std::vector<std::string> imageFiles;

    try {
        for (const auto& entry : fs::directory_iterator(directory)) {
            if (entry.is_regular_file()) {
                std::string filename = entry.path().string();
                std::string ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

                if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
                    imageFiles.push_back(filename);
                }
            }
        }
    }
    catch (const std::exception& e) {
        std::cout << "Error reading directory: " << e.what() << std::endl;
    }

    return imageFiles;
}