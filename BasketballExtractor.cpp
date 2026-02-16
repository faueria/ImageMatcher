/*
  Nihal Sandadi
  10/12/2025

  Implementation of basketball feature extractor
*/
#include "BasketballExtractor.h"
#include <fstream>
#include <sstream>
#include <iostream>

// Static member initialization
std::map<std::string, std::vector<float>> BasketballExtractor::resnetEmbeddings;
bool BasketballExtractor::embeddingsLoaded = false;

/*
  Constructor that loads ResNet embeddings on first instance
*/
BasketballExtractor::BasketballExtractor() {
    if (!embeddingsLoaded) {
        loadResNetEmbeddings();
    }
}

/*
  Loads precomputed ResNet18 embeddings from CSV file into memory
*/
void BasketballExtractor::loadResNetEmbeddings() {
    std::string csvPath = "C:\\Users\\Nihal Sandadi\\Desktop\\computer vision\\hw2\\ImageMatcher\\ImageMatcher\\ResNet18_olym.csv";
    std::ifstream file(csvPath);
    if (!file.is_open()) {
        std::cout << "Warning: Could not open ResNet embeddings CSV file: " << csvPath << std::endl;
        return;
    }

    std::string line;
    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string filename;
        std::vector<float> embedding;
        std::getline(ss, filename, ',');

        std::string value;
        while (std::getline(ss, value, ',')) {
            if (!value.empty()) {
                embedding.push_back(std::stof(value));
            }
        }

        if (embedding.size() == 512) {
            resnetEmbeddings[filename] = embedding;
        }
    }
    embeddingsLoaded = true;
    std::cout << "Loaded " << resnetEmbeddings.size() << " ResNet18 embeddings" << std::endl;
}

/*
  image : input image to extract features from
  returns feature vector containing orange percentage and circularity

  Extracts traditional computer vision features for basketball detection
*/
std::vector<float> BasketballExtractor::computeBasketballFeatures(const cv::Mat& image) const {
    cv::Mat centerRegion = extractCenterRegion(image);

    std::vector<float> features;

    float orangePercent = 0.0f;
    if (centerRegion.channels() == 3) {
        cv::Mat hsv;
        cv::cvtColor(centerRegion, hsv, cv::COLOR_BGR2HSV);

        cv::Mat orangeMask;
        cv::inRange(hsv, cv::Scalar(5, 100, 100), cv::Scalar(15, 255, 255), orangeMask);

        int orangePixels = cv::countNonZero(orangeMask);
        int totalPixels = centerRegion.rows * centerRegion.cols;
        orangePercent = (float)orangePixels / totalPixels;
    }
    features.push_back(orangePercent);

    float circularity = 0.0f;
    if (centerRegion.channels() == 3) {
        cv::Mat gray;
        cv::cvtColor(centerRegion, gray, cv::COLOR_BGR2GRAY);

        cv::Mat edges;
        cv::Canny(gray, edges, 50, 150);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(edges, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        for (const auto& contour : contours) {
            if (contour.size() < 5) continue;

            double area = cv::contourArea(contour);
            double perimeter = cv::arcLength(contour, true);

            if (perimeter > 0) {
                double circleScore = (4 * 3.14159 * area) / (perimeter * perimeter);
                circularity = std::max(circularity, (float)circleScore);
            }
        }
    }
    features.push_back(circularity);

    return features;
}

/*
  image : input image to extract center region from
  returns center region of the image

  Extracts the center region of an image for focused feature analysis
*/
cv::Mat BasketballExtractor::extractCenterRegion(const cv::Mat& image) const {
    int centerX = image.cols / 2;
    int centerY = image.rows / 2;
    int width = image.cols / 4;
    int height = image.rows / 4;

    int startX = centerX - width / 2;
    int startY = centerY - height / 2;

    cv::Rect centerROI(startX, startY, width, height);
    return image(centerROI);
}

/*
  filename : full path to image file
  returns a 512-dimensional ResNet embedding

  finds the precomputed ResNet embedding for given filename
*/
std::vector<float> BasketballExtractor::getResNetEmbedding(const std::string& filename) const {
    std::string shortFilename = getFilenameFromPath(filename);
    auto it = resnetEmbeddings.find(shortFilename);
    if (it != resnetEmbeddings.end()) {
        return it->second;
    }
    return std::vector<float>(512, 0.0f);
}

/*
  fullPath : full file path
  returns filename without directory path

  Extracts filename from full file path
*/
std::string BasketballExtractor::getFilenameFromPath(const std::string& fullPath) const {
    size_t lastSlash = fullPath.find_last_of("/\\");
    if (lastSlash != std::string::npos) {
        return fullPath.substr(lastSlash + 1);
    }
    return fullPath;
}

/*
  image : input image to extract features from
  returns feature vector with placeholder DNN values

  Default feature extraction without filename access
*/
std::vector<float> BasketballExtractor::extract(const cv::Mat& image) {
    std::vector<float> features = computeBasketballFeatures(image);
    features.insert(features.end(), 512, 0.0f);
    return features;
}

/*
  image : input image to extract features from
  filename : image filename for DNN lookup
  returns complete feature vector with DNN embeddings

  Full feature extraction with DNN embeddings using filename
*/
std::vector<float> BasketballExtractor::extractWithFilename(const cv::Mat& image, const std::string& filename) {
    std::vector<float> features = computeBasketballFeatures(image);
    std::vector<float> dnnFeatures = getResNetEmbedding(filename);
    features.insert(features.end(), dnnFeatures.begin(), dnnFeatures.end());
    return features;
}