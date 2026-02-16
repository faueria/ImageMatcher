/*
  Nihal Sandadi
  10/12/2025

  Implementation of center patch feature extractor
*/
#include "CenterPatchExtractor.h"
#include <stdexcept>
#include <iostream>

CenterPatchExtractor::CenterPatchExtractor(int patchSize) : patchSize(patchSize) {}

/*
  image : input image to extract features from
  returns flattened pixel values from center patch

  Extracts a square patch from the center of the image and converts to feature vector
*/
std::vector<float> CenterPatchExtractor::extract(const cv::Mat& image) {
    validateImage(image);

    int centerX = image.cols / 2;
    int centerY = image.rows / 2;

    int startX = centerX - patchSize / 2;
    int startY = centerY - patchSize / 2;
    int endX = startX + patchSize;
    int endY = startY + patchSize;

    startX = std::max(0, startX);
    startY = std::max(0, startY);
    endX = std::min(image.cols, endX);
    endY = std::min(image.rows, endY);

    int actualWidth = endX - startX;
    int actualHeight = endY - startY;

    cv::Mat patch;
    cv::Mat roi(image, cv::Rect(startX, startY, actualWidth, actualHeight));
    roi.convertTo(patch, CV_32F);

    if (actualWidth != patchSize || actualHeight != patchSize) {
        cv::Mat paddedPatch = cv::Mat::zeros(patchSize, patchSize, patch.type());
        patch.copyTo(paddedPatch(cv::Rect(0, 0, actualWidth, actualHeight)));
        patch = paddedPatch;
    }

    patch /= 255.0;

    std::vector<float> features;
    if (patch.isContinuous()) {
        features.assign((float*)patch.datastart, (float*)patch.dataend);
    }
    else {
        for (int i = 0; i < patch.rows; ++i) {
            const float* row = patch.ptr<float>(i);
            features.insert(features.end(), row, row + patch.cols * patch.channels());
        }
    }

    return features;
}

/*
  image : image to validate
  Validates that image meets requirements for center patch extraction
*/
void CenterPatchExtractor::validateImage(const cv::Mat& image) const {
    if (image.empty()) {
        throw std::runtime_error("Cannot process empty image");
    }
    if (image.rows < patchSize || image.cols < patchSize) {
        std::cout << "Warning: Image is smaller than " << patchSize << "x" << patchSize
            << ". Will pad with zeros." << std::endl;
    }
}