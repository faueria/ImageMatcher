#include "BananaCenterExtractor.h"
#include <fstream>
#include <sstream>
#include <map>

// Simple ResNet embedding cache (you'd need to load from your CSV file)
class ResNetCache {
public:
    static std::map<std::string, std::vector<float>> embeddings;

    static void loadEmbeddings(const std::string& csvPath) {
        std::ifstream file(csvPath);
        std::string line;
        while (std::getline(file, line)) {
            std::stringstream ss(line);
            std::string filename;
            std::vector<float> embedding;

            std::getline(ss, filename, ',');
            std::string value;
            while (std::getline(ss, value, ',')) {
                if (!value.empty()) embedding.push_back(std::stof(value));
            }

            if (embedding.size() == 512) {
                embeddings[filename] = embedding;
            }
        }
    }
};

std::map<std::string, std::vector<float>> ResNetCache::embeddings;

BananaCenterExtractor::BananaCenterExtractor() {
    // Load ResNet embeddings once
    static bool loaded = false;
    if (!loaded) {
        ResNetCache::loadEmbeddings("C:\\Users\\Nihal Sandadi\\Desktop\\computer vision\\hw2\\ImageMatcher\\ImageMatcher\\ResNet18_olym.csv");
        loaded = true;
    }
}

std::vector<float> BananaCenterExtractor::extract(const cv::Mat& image) {
    std::vector<float> features;

    // 1. ResNet embeddings for general object recognition (512 features)
    // Note: In real implementation, you'd need the filename. For simplicity, we'll use a placeholder.
    // auto resnetFeatures = getResNetEmbedding(filename);
    // features.insert(features.end(), resnetFeatures.begin(), resnetFeatures.end());

    // For now, add placeholder ResNet features (all zeros)
    features.insert(features.end(), 512, 0.0f);

    // 2. Banana-specific color features in center (32 features)
    auto colorFeatures = computeBananaColorFeatures(image);
    features.insert(features.end(), colorFeatures.begin(), colorFeatures.end());

    // 3. Center shape/edge feature (1 feature)
    auto shapeFeature = computeCenterShapeFeature(image);
    features.insert(features.end(), shapeFeature.begin(), shapeFeature.end());

    return features;
}

std::vector<float> BananaCenterExtractor::computeBananaColorFeatures(const cv::Mat& image) const {
    cv::Mat centerRegion = extractCenterRegion(image);
    cv::Mat hsv;
    cv::cvtColor(centerRegion, hsv, cv::COLOR_BGR2HSV);

    // Banana colors in HSV: Yellow range
    cv::Mat yellowMask;
    cv::inRange(hsv, cv::Scalar(20, 100, 100), cv::Scalar(30, 255, 255), yellowMask);

    // Also include greenish-yellow for less ripe bananas
    cv::Mat greenYellowMask;
    cv::inRange(hsv, cv::Scalar(25, 100, 100), cv::Scalar(35, 255, 255), greenYellowMask);

    cv::Mat combinedMask = yellowMask | greenYellowMask;

    // Calculate yellow pixel ratio
    int yellowPixels = cv::countNonZero(combinedMask);
    int totalPixels = centerRegion.rows * centerRegion.cols;
    float yellowRatio = (totalPixels > 0) ? (float)yellowPixels / totalPixels : 0.0f;

    // NEW: Penalize images with too much yellow (like solid fire hydrants)
    // Bananas typically don't fill more than 40-60% of the center region
    float yellowDensityPenalty = 0.0f;
    if (yellowRatio > 0.6f) { // If more than 60% yellow, apply penalty
        yellowDensityPenalty = (yellowRatio - 0.6f) * 2.0f; // Scale the penalty
    }

    // Convert to single channel for histogram calculation
    std::vector<cv::Mat> hsvChannels;
    cv::split(hsv, hsvChannels);
    cv::Mat hueChannel = hsvChannels[0]; // Hue channel

    // Compute histogram of yellow pixels in center region
    int histSize = 32;
    float range[] = { 0, 180 };
    const float* histRange = { range };

    cv::Mat hist;
    cv::calcHist(&hueChannel, 1, 0, combinedMask, hist, 1, &histSize, &histRange, true, false);

    // Normalize
    cv::normalize(hist, hist, 1, 0, cv::NORM_L1);

    std::vector<float> features(histSize);
    for (int i = 0; i < histSize; ++i) {
        features[i] = hist.at<float>(i);
    }

    // NEW: Add the density penalty as an additional feature
    features.push_back(yellowDensityPenalty);

    return features;
}

std::vector<float> BananaCenterExtractor::computeCenterShapeFeature(const cv::Mat& image) const {
    cv::Mat centerRegion = extractCenterRegion(image);
    cv::Mat gray;
    cv::cvtColor(centerRegion, gray, cv::COLOR_BGR2GRAY);

    // Edge detection to find curved shapes (banana-like)
    cv::Mat edges;
    cv::Canny(gray, edges, 50, 150);

    // Find contours
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(edges, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    double maxCurvature = 0.0;

    for (const auto& contour : contours) {
        if (contour.size() < 5) continue;

        // Simple curvature estimation
        double arcLength = cv::arcLength(contour, true);
        double area = cv::contourArea(contour);

        if (arcLength > 0) {
            // Circularity-like measure (bananas are curved)
            double circularity = 4 * CV_PI * area / (arcLength * arcLength);
            maxCurvature = std::max(maxCurvature, circularity);
        }
    }

    return { static_cast<float>(maxCurvature) };
}

cv::Mat BananaCenterExtractor::extractCenterRegion(const cv::Mat& image) const {
    int centerX = image.cols / 2;
    int centerY = image.rows / 2;
    int width = image.cols / 3;  // Center 1/3 of image
    int height = image.rows / 3;

    int startX = centerX - width / 2;
    int startY = centerY - height / 2;

    cv::Rect centerROI(startX, startY, width, height);
    return image(centerROI);
}

bool BananaCenterExtractor::isYellowColor(const cv::Vec3b& pixel) const {
    // Simple RGB-based yellow detection
    int r = pixel[2], g = pixel[1], b = pixel[0];
    return (r > 150 && g > 150 && b < 100); // Yellow has high R, high G, low B
}

std::vector<float> BananaCenterExtractor::getResNetEmbedding(const std::string& filename) const {
    // Extract filename from path
    size_t lastSlash = filename.find_last_of("/\\");
    std::string shortName = (lastSlash != std::string::npos) ? filename.substr(lastSlash + 1) : filename;

    auto it = ResNetCache::embeddings.find(shortName);
    if (it != ResNetCache::embeddings.end()) {
        return it->second;
    }

    // Return zeros if not found
    return std::vector<float>(512, 0.0f);
}