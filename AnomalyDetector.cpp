/*
  Nihal Sandadi
  10/12/2025

  Implementation of anomaly detection system
*/
#include "AnomalyDetector.h"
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

  Anomaly detector with specified feature and distance methods
*/
AnomalyDetector::AnomalyDetector(std::unique_ptr<FeatureExtractor> featureExtractor,
    std::unique_ptr<DistanceMetric> distanceMetric)
    : featureExtractor(std::move(featureExtractor))
    , distanceMetric(std::move(distanceMetric)) {
}

/*
  databaseDir : directory containing images to analyze
  numAnomalies : number of most unusual images to return
  returns list of anomalous images with scores

  Finds images with highest average distance to other images in the database
*/
std::vector<std::pair<std::string, double>> AnomalyDetector::findAnomalies(
    const std::string& databaseDir, int numAnomalies) {

    std::cout << "=== ANOMALY DETECTION ===" << std::endl;
    std::cout << "Looking for " << numAnomalies << " most unusual images in: " << databaseDir << std::endl;

    auto imageFiles = getImageFiles(databaseDir);
    if (imageFiles.empty()) {
        throw std::runtime_error("No images found in directory: " + databaseDir);
    }

    std::cout << "Found " << imageFiles.size() << " images" << std::endl;
    std::cout << "Extracting features..." << std::endl;

    std::vector<std::vector<float>> allFeatures;
    std::vector<std::string> validFiles;

    // for each file we try extracting the features
    for (const auto& filename : imageFiles) {
        cv::Mat image = cv::imread(filename, cv::IMREAD_COLOR);
        if (!image.empty()) {
            try {
                auto features = featureExtractor->extract(image);
                allFeatures.push_back(features);
                validFiles.push_back(filename);
            }
            catch (const std::exception& e) {
                std::cout << "Skipping " << filename << " (error: " << e.what() << ")" << std::endl;
            }
        }
    }

    if (allFeatures.empty()) {
        throw std::runtime_error("Could not extract features from any images");
    }

    std::cout << "Successfully extracted features from " << allFeatures.size() << " images" << std::endl;
    std::cout << "Computing anomaly scores..." << std::endl;

    std::vector<std::pair<std::string, double>> results;

    // compute all the features here
    for (size_t i = 0; i < allFeatures.size(); ++i) {
        double totalDistance = 0.0;
        int comparisonCount = 0;

        for (size_t j = 0; j < allFeatures.size(); ++j) {
            if (i != j) {
                double dist = distanceMetric->compute(allFeatures[i], allFeatures[j]);
                totalDistance += dist;
                comparisonCount++;
            }
        }

        double avgDistance = (comparisonCount > 0) ? totalDistance / comparisonCount : 0.0;
        results.emplace_back(validFiles[i], avgDistance);

        if ((i + 1) % 10 == 0) {
            std::cout << "Processed " << (i + 1) << "/" << allFeatures.size() << " images" << std::endl;
        }
    }

    std::sort(results.begin(), results.end(),
        [](const auto& a, const auto& b) { return a.second > b.second; });

    if (numAnomalies > results.size()) {
        numAnomalies = static_cast<int>(results.size());
    }

    std::cout << "Anomaly detection completed!" << std::endl;
    return std::vector<std::pair<std::string, double>>(
        results.begin(), results.begin() + numAnomalies);
}

/*
  directory : directory to search for images
  returns list of image file paths

  Gets all image files from directory with supported extensions
*/
std::vector<std::string> AnomalyDetector::getImageFiles(const std::string& directory) const {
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