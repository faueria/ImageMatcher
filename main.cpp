/*
  Nihal Sandadi
  10/12/2025

  Main application entry point for image matching system
*/
#include <iostream>
#include <string>
#include "ImageMatcher.h"
#include "FeatureFactory.h"
#include "DistanceFactory.h"
#include "AnomalyDetector.h"
#include "MultiQueryFusion.h"

/*
  instructions for the user on how to run commands
*/
void printUsage() {
    std::cout << "Image Matching System" << std::endl;
    std::cout << "====================" << std::endl;
    std::cout << "Usage:" << std::endl;
    std::cout << "  Single program: ImageMatcher single <target> <database> <feature> <distance> <num_matches>" << std::endl;
    std::cout << "  Extract features: ImageMatcher extract <database> <feature> <output_file>" << std::endl;
    std::cout << "  Match with features: ImageMatcher match <target> <feature_file> <feature> <distance> <num_matches>" << std::endl;
    std::cout << std::endl;
    std::cout << "Available features: CenterPatch, RGB_Histogram, RG_Chromaticity_Histogram, " << std::endl;
    std::cout << "                    MultiHistogram, TextureColorHistogram, ResNetEmbedding, Basketball" << std::endl;
    std::cout << "Available distances: SSD, HistogramIntersection, WeightedHistogram, EqualWeighted, Cosine, Basketball" << std::endl;
    std::cout << std::endl;
    std::cout << "  Anomaly detection: ImageMatcher anomaly <database> <feature> <distance> [num_anomalies]" << std::endl;
    std::cout << "  Multi-query fusion: ImageMatcher multi <query1;query2;...> <database> <feature> <distance> [num_matches]" << std::endl;
}

// Helper function to print results
void printResults(const std::vector<std::pair<std::string, double>>& results,
    const std::string& title) {
    std::cout << "\n=== " << title << " ===" << std::endl;
    for (size_t i = 0; i < results.size(); ++i) {
        std::cout << (i + 1) << ". " << results[i].first
            << " (distance: " << results[i].second << ")" << std::endl;
    }
}

/*
  argc : number of command line arguments
  argv[] : array of command line argument strings

  Main application entry point that handles command line interface
*/
int main(int argc, char* argv[]) {
    if (argc < 2) {
        printUsage();
        return 1;
    }

    std::string mode = argv[1];

    try {
        // single program mode
        if (mode == "single" && argc == 7) {
            std::string targetPath = argv[2];
            std::string databaseDir = argv[3];
            std::string featureType = argv[4];
            std::string distanceType = argv[5];
            int numMatches = std::stoi(argv[6]);

            auto featureExtractor = FeatureFactory::create(featureType);
            auto distanceMetric = DistanceFactory::create(distanceType);
            ImageMatcher matcher(std::move(featureExtractor), std::move(distanceMetric));

            std::cout << "Matching with: " << matcher.getFeatureType()
                << " features and " << matcher.getDistanceType() << " distance" << std::endl;

            std::vector<MatchResult> results;

            if (matcher.getFeatureType() == "Basketball") {
                results = matcher.findMatchesBasketball(targetPath, databaseDir, numMatches);
            }
            else {
                results = matcher.findMatches(targetPath, databaseDir, numMatches);
            }

            std::cout << "Top " << results.size() << " matches:" << std::endl;
            for (size_t i = 0; i < results.size(); ++i) {
                std::cout << (i + 1) << ". " << results[i].filename
                    << " (distance: " << results[i].distance << ")" << std::endl;
            }
        }
        // 2 program mode part 1
        else if (mode == "extract" && argc == 5) {
            std::string databaseDir = argv[2];
            std::string featureType = argv[3];
            std::string outputFile = argv[4];

            auto featureExtractor = FeatureFactory::create(featureType);
            auto distanceMetric = DistanceFactory::create("SSD");
            ImageMatcher matcher(std::move(featureExtractor), std::move(distanceMetric));

            matcher.extractFeaturesToFile(databaseDir, outputFile);
            std::cout << "Feature extraction completed!" << std::endl;

        }
        // 2 program mode part 2
        else if (mode == "match" && argc == 7) {
            std::string targetPath = argv[2];
            std::string featureFile = argv[3];
            std::string featureType = argv[4];
            std::string distanceType = argv[5];
            int numMatches = std::stoi(argv[6]);

            auto featureExtractor = FeatureFactory::create(featureType);
            auto distanceMetric = DistanceFactory::create(distanceType);
            ImageMatcher matcher(std::move(featureExtractor), std::move(distanceMetric));

            auto results = matcher.findMatchesWithFeatures(targetPath, featureFile, numMatches);

            std::cout << "Top " << results.size() << " matches:" << std::endl;
            for (size_t i = 0; i < results.size(); ++i) {
                std::cout << (i + 1) << ". " << results[i].filename
                    << " (distance: " << results[i].distance << ")" << std::endl;
            }

        }
        // specifically for anomaly case, n otwo program version
        else if (mode == "anomaly" && argc >= 5) {
            std::string databaseDir = argv[2];
            std::string featureType = argv[3];
            std::string distanceType = argv[4];
            int numAnomalies = (argc > 5) ? std::stoi(argv[5]) : 10;

            auto featureExtractor = FeatureFactory::create(featureType);
            auto distanceMetric = DistanceFactory::create(distanceType);
            AnomalyDetector detector(std::move(featureExtractor), std::move(distanceMetric));

            auto anomalies = detector.findAnomalies(databaseDir, numAnomalies);

            std::cout << "\n=== TOP " << anomalies.size() << " MOST UNUSUAL IMAGES ===" << std::endl;
            for (size_t i = 0; i < anomalies.size(); ++i) {
                std::cout << (i + 1) << ". " << anomalies[i].first
                    << " (unusualness score: " << anomalies[i].second << ")" << std::endl;
            }

            std::cout << "\nExplanation: Higher scores mean the image is more different from others in the database." << std::endl;
        }
        // specifically for multiple input images case, no 2 program version
        else if (mode == "multi" && argc >= 6) {
            std::string queryList = argv[2];
            std::string databaseDir = argv[3];
            std::string featureType = argv[4];
            std::string distanceType = argv[5];
            int numMatches = (argc > 6) ? std::stoi(argv[6]) : 10;

            std::vector<std::string> queryPaths;
            std::stringstream ss(queryList);
            std::string path;
            while (std::getline(ss, path, ';')) {
                if (!path.empty()) {
                    queryPaths.push_back(path);
                }
            }

            if (queryPaths.empty()) {
                std::cerr << "Error: No valid query images provided" << std::endl;
                return 1;
            }

            if (queryPaths.size() < 2) {
                std::cerr << "Error: Multi-query requires at least 2 query images" << std::endl;
                return 1;
            }

            auto featureExtractor = FeatureFactory::create(featureType);
            auto distanceMetric = DistanceFactory::create(distanceType);
            MultiQueryFusion fusion(std::move(featureExtractor), std::move(distanceMetric));

            auto results = fusion.findMatches(queryPaths, databaseDir, numMatches);

            std::cout << "\n=== MULTI-QUERY RESULTS (AVERAGE DISTANCE) ===" << std::endl;
            for (size_t i = 0; i < results.size(); ++i) {
                std::cout << (i + 1) << ". " << results[i].first
                    << " (avg distance: " << results[i].second << ")" << std::endl;
            }
        }
        else {
            printUsage();
            return 1;
        }

    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}