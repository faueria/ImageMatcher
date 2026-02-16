/*
  Nihal Sandadi
  10/12/2025

  Header for image matching system
*/
#pragma once
#include "FeatureExtractor.h"
#include "DistanceMetric.h"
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
  Structure to store image matching results
*/
struct MatchResult {
    std::string filename;
    double distance;

    bool operator<(const MatchResult& other) const {
        return distance < other.distance;
    }
};

/*
  Main class for performing image matching and retrieval
*/
class ImageMatcher {
public:
    ImageMatcher(std::unique_ptr<FeatureExtractor> featureExtractor,
        std::unique_ptr<DistanceMetric> distanceMetric);

    // for single program
    std::vector<MatchResult> findMatches(const std::string& targetPath,
        const std::string& databaseDir,
        int numMatches) const;

    // this is for wo-program approach: feature extraction
    void extractFeaturesToFile(const std::string& databaseDir,
        const std::string& outputFile) const;
    std::vector<MatchResult> findMatchesWithFeatures(const std::string& targetPath,
        const std::string& featureFile,
        int numMatches) const;

    std::vector<MatchResult> findMatchesBasketball(const std::string& targetPath,
        const std::string& databaseDir,
        int numMatches) const;

    std::string getFeatureType() const { return featureExtractor->getName(); }
    std::string getDistanceType() const { return distanceMetric->getName(); }

private:
    std::unique_ptr<FeatureExtractor> featureExtractor;
    std::unique_ptr<DistanceMetric> distanceMetric;

    std::vector<std::string> getImageFiles(const std::string& directory) const;
    std::vector<MatchResult> computeMatches(const std::vector<float>& targetFeatures,
        const std::vector<std::string>& imageFiles) const;
};