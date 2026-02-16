/*
  Nihal Sandadi
  10/12/2025

  Implementation of image matching system
*/
#include "ImageMatcher.h"
#include <fstream>
#include <algorithm>
#include <iostream>
#include "ResNetEmbeddingExtractor.h"
#include "BasketballExtractor.h"

/*
  featureExtractor : feature extraction method
  distanceMetric : distance calculation method

  Constructor, image matcher with specified feature extractor and distance metric
*/
ImageMatcher::ImageMatcher(std::unique_ptr<FeatureExtractor> featureExtractor,
    std::unique_ptr<DistanceMetric> distanceMetric)
    : featureExtractor(std::move(featureExtractor))
    , distanceMetric(std::move(distanceMetric)) {
}

/*
  targetPath : path to target query image
  databaseDir : directory containing database images
  numMatches : number of top matches to return
  returns a sorted list of best matches

  Finds best matching images in database for given target image
*/
std::vector<MatchResult> ImageMatcher::findMatches(const std::string& targetPath,
    const std::string& databaseDir,
    int numMatches) const {
    // this is for ResNet embeddings handling
    if (featureExtractor->getName() == "ResNetEmbedding") {
        auto resnetExtractor = dynamic_cast<ResNetEmbeddingExtractor*>(featureExtractor.get());
        if (!resnetExtractor) {
            throw std::runtime_error("Feature extractor not a ResNetEmbeddingExtractor");
        }

        std::vector<float> targetFeatures;
        try {
            targetFeatures = resnetExtractor->getEmbeddingByFilename(targetPath);
            std::cout << "Target ResNet embedding loaded: " << targetFeatures.size() << " dimensions" << std::endl;
        }
        catch (const std::exception& e) {
            throw std::runtime_error("Cannot load ResNet");
        }

        std::vector<std::string> imageFiles = getImageFiles(databaseDir);
        std::cout << "Found " << imageFiles.size() << " images in database" << std::endl;

        if (imageFiles.empty()) {
            throw std::runtime_error("No images found in database directory: " + databaseDir);
        }

        std::vector<MatchResult> allMatches;
        // this looks through the file names to extract all the images
        for (const auto& filename : imageFiles) {
            try {
                if (resnetExtractor->hasEmbedding(filename)) {
                    std::vector<float> dbFeatures = resnetExtractor->getEmbeddingByFilename(filename);
                    double distance = distanceMetric->compute(targetFeatures, dbFeatures);
                    allMatches.push_back({ filename, distance });
                }
            }
            catch (const std::exception& e) {
                std::cout << "Error processing " << filename << ": " << e.what() << std::endl;
            }
        }

        std::sort(allMatches.begin(), allMatches.end());
        if (numMatches > allMatches.size()) {
            numMatches = static_cast<int>(allMatches.size());
        }
        return std::vector<MatchResult>(allMatches.begin(), allMatches.begin() + numMatches);
    }
    else {
        cv::Mat targetImage = cv::imread(targetPath, cv::IMREAD_COLOR);
        if (targetImage.empty()) {
            throw std::runtime_error("Cant load target image: " + targetPath);
        }

        std::vector<float> targetFeatures = featureExtractor->extract(targetImage);
        std::cout << "Target features extracted: " << targetFeatures.size() << " dimensions" << std::endl;

        std::vector<std::string> imageFiles = getImageFiles(databaseDir);
        std::cout << "Found " << imageFiles.size() << " images in database" << std::endl;

        if (imageFiles.empty()) {
            throw std::runtime_error("No images found in database directory: " + databaseDir);
        }

        auto allMatches = computeMatches(targetFeatures, imageFiles);
        if (numMatches > allMatches.size()) {
            numMatches = static_cast<int>(allMatches.size());
        }
        return std::vector<MatchResult>(allMatches.begin(), allMatches.begin() + numMatches);
    }
}

/*
  databaseDir : directory containing images to process
  outputFile : file to save extracted features

  Extracts features from all images in directory and saves to binary file
*/
void ImageMatcher::extractFeaturesToFile(const std::string& databaseDir,
    const std::string& outputFile) const {
    std::ofstream file(outputFile, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot create feature file: " + outputFile);
    }

    std::vector<std::string> imageFiles = getImageFiles(databaseDir);
    std::cout << "Extracting features for " << imageFiles.size() << " images..." << std::endl;

    int processedCount = 0;
    for (const auto& filename : imageFiles) {
        cv::Mat image = cv::imread(filename, cv::IMREAD_COLOR);
        if (!image.empty()) {
            std::vector<float> features = featureExtractor->extract(image);

            size_t nameLength = filename.length();
            file.write(reinterpret_cast<const char*>(&nameLength), sizeof(size_t));
            file.write(filename.c_str(), nameLength);

            size_t featureSize = features.size();
            file.write(reinterpret_cast<const char*>(&featureSize), sizeof(size_t));
            file.write(reinterpret_cast<const char*>(features.data()),
                features.size() * sizeof(float));

            processedCount++;
        }
    }

    std::cout << "Extracted features for " << processedCount << " images" << std::endl;
}

/*
  targetPath : path to target query image
  featureFile : file containing the computed features
  numMatches : number of top matches to return
  returns a sorted list of best matches

  Finds matches using the computed features from file
*/
std::vector<MatchResult> ImageMatcher::findMatchesWithFeatures(
    const std::string& targetPath, const std::string& featureFile, int numMatches) const {

    cv::Mat targetImage = cv::imread(targetPath, cv::IMREAD_COLOR);
    if (targetImage.empty()) {
        throw std::runtime_error("Cannot load target image: " + targetPath);
    }
    std::vector<float> targetFeatures = featureExtractor->extract(targetImage);

    std::ifstream file(featureFile, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open feature file: " + featureFile);
    }

    std::vector<MatchResult> allMatches;
    while (file.peek() != EOF) {
        size_t nameLength;
        file.read(reinterpret_cast<char*>(&nameLength), sizeof(size_t));
        std::string filename(nameLength, ' ');
        file.read(&filename[0], nameLength);

        size_t featureSize;
        file.read(reinterpret_cast<char*>(&featureSize), sizeof(size_t));
        std::vector<float> dbFeatures(featureSize);
        file.read(reinterpret_cast<char*>(dbFeatures.data()), featureSize * sizeof(float));

        double distance = distanceMetric->compute(targetFeatures, dbFeatures);
        allMatches.push_back({ filename, distance });
    }

    std::sort(allMatches.begin(), allMatches.end());
    if (numMatches > allMatches.size()) {
        numMatches = static_cast<int>(allMatches.size());
    }

    return std::vector<MatchResult>(allMatches.begin(), allMatches.begin() + numMatches);
}

/*
  directory : directory to search for images
  returns a list of image file paths

  Gets all image files from directory with supported extensions
*/
std::vector<std::string> ImageMatcher::getImageFiles(const std::string& directory) const {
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

/*
  targetFeatures : target image features
  imageFiles : database image paths
  returns a sorted list of matches

  Computes distances between target and all database images
*/
std::vector<MatchResult> ImageMatcher::computeMatches(
    const std::vector<float>& targetFeatures,
    const std::vector<std::string>& imageFiles) const {

    std::vector<MatchResult> matches;

    for (const auto& filename : imageFiles) {
        cv::Mat image = cv::imread(filename, cv::IMREAD_COLOR);
        if (!image.empty()) {
            std::vector<float> features = featureExtractor->extract(image);
            double distance = distanceMetric->compute(targetFeatures, features);
            matches.push_back({ filename, distance });
        }
    }

    std::sort(matches.begin(), matches.end());
    return matches;
}

/*
  targetPath : path to target query image
  databaseDir : directory containing database images
  numMatches : number of top matches to return
  returns a sorted list of best matches for basketballs

  Special matching method for basketball detection using DNN embeddings
*/
std::vector<MatchResult> ImageMatcher::findMatchesBasketball(const std::string& targetPath,
    const std::string& databaseDir,
    int numMatches) const {
    auto basketballExtractor = std::make_unique<BasketballExtractor>();

    cv::Mat targetImage = cv::imread(targetPath);
    if (targetImage.empty()) {
        throw std::runtime_error("Cannot load target image: " + targetPath);
    }

    auto targetSimple = basketballExtractor->computeBasketballFeatures(targetImage);
    auto targetDNN = basketballExtractor->getResNetEmbedding(targetPath);

    std::vector<float> targetFeatures;
    targetFeatures.insert(targetFeatures.end(), targetSimple.begin(), targetSimple.end());
    targetFeatures.insert(targetFeatures.end(), targetDNN.begin(), targetDNN.end());

    std::cout << "Target Basketball features: " << targetSimple.size() << " simple + "
        << targetDNN.size() << " DNN = " << targetFeatures.size() << " total" << std::endl;

    std::vector<std::string> imageFiles = getImageFiles(databaseDir);
    std::cout << "Found " << imageFiles.size() << " images in database" << std::endl;

    std::vector<MatchResult> allMatches;

    for (const auto& filename : imageFiles) {
        cv::Mat dbImage = cv::imread(filename);
        if (!dbImage.empty()) {
            auto dbSimple = basketballExtractor->computeBasketballFeatures(dbImage);
            auto dbDNN = basketballExtractor->getResNetEmbedding(filename);

            std::vector<float> dbFeatures;
            dbFeatures.insert(dbFeatures.end(), dbSimple.begin(), dbSimple.end());
            dbFeatures.insert(dbFeatures.end(), dbDNN.begin(), dbDNN.end());

            double distance = distanceMetric->compute(targetFeatures, dbFeatures);
            allMatches.push_back({ filename, distance });
        }
    }

    std::sort(allMatches.begin(), allMatches.end());
    if (numMatches > allMatches.size()) {
        numMatches = static_cast<int>(allMatches.size());
    }

    return std::vector<MatchResult>(allMatches.begin(), allMatches.begin() + numMatches);
}