/*
  Nihal Sandadi
  10/12/2025

  Implementation of texture and color histogram extractor
*/
#include "TextureColorHistogramExtractor.h"
#include <stdexcept>

TextureColorHistogramExtractor::TextureColorHistogramExtractor(int colorBins, int textureBins)
    : colorBins(colorBins), textureBins(textureBins) {
}

/*
  image : input image to extract features from
  returns a combined color and texture histogram features

  Extracts both color and texture histogram features from image
*/
std::vector<float> TextureColorHistogramExtractor::extract(const cv::Mat& image) {
    if (image.empty()) {
        throw std::runtime_error("Cannot compute features for empty image");
    }

    std::vector<float> combinedFeatures;

    std::vector<float> colorHist = computeColorHistogram(image);
    combinedFeatures.insert(combinedFeatures.end(), colorHist.begin(), colorHist.end());

    std::vector<float> textureHist = computeTextureHistogram(image);
    combinedFeatures.insert(combinedFeatures.end(), textureHist.begin(), textureHist.end());

    return combinedFeatures;
}

/*
  image : image to compute color histogram from
  returns a 3D RGB color histogram features

  Computes normalized 3D RGB color histogram
*/
std::vector<float> TextureColorHistogramExtractor::computeColorHistogram(const cv::Mat& image) const {
    cv::Mat floatImage;
    image.convertTo(floatImage, CV_32F, 1.0 / 255.0);

    int histSize[] = { colorBins, colorBins, colorBins };
    float range[] = { 0, 1 };
    const float* ranges[] = { range, range, range };
    int channels[] = { 0, 1, 2 };

    cv::Mat hist;
    cv::calcHist(&floatImage, 1, channels, cv::Mat(), hist, 3, histSize, ranges, true, false);

    std::vector<float> features(hist.total());
    std::memcpy(features.data(), hist.data, hist.total() * sizeof(float));

    normalizeHistogram(features);
    return features;
}

/*
  image : image to compute texture histogram from
  returns a 1D Sobel gradient magnitude histogram

  Computes texture histogram using Sobel gradient magnitudes
*/
std::vector<float> TextureColorHistogramExtractor::computeTextureHistogram(const cv::Mat& image) const {
    cv::Mat gray;
    if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }
    else {
        gray = image.clone();
    }

    cv::Mat sobelX, sobelY;
    cv::Sobel(gray, sobelX, CV_32F, 1, 0, 3);
    cv::Sobel(gray, sobelY, CV_32F, 0, 1, 3);

    cv::Mat magnitude;
    cv::magnitude(sobelX, sobelY, magnitude);

    double minVal, maxVal;
    cv::minMaxLoc(magnitude, &minVal, &maxVal);
    if (maxVal > 0) {
        magnitude /= maxVal;
    }

    int histSize[] = { textureBins };
    float range[] = { 0, 1 };
    const float* ranges[] = { range };

    cv::Mat hist;
    cv::calcHist(&magnitude, 1, 0, cv::Mat(), hist, 1, histSize, ranges, true, false);

    std::vector<float> features(hist.total());
    std::memcpy(features.data(), hist.data, hist.total() * sizeof(float));

    normalizeHistogram(features);
    return features;
}

/*
  histogram : histogram to normalize
  Normalizes histogram
*/
void TextureColorHistogramExtractor::normalizeHistogram(std::vector<float>& histogram) const {
    float sum = 0.0f;
    for (float val : histogram) {
        sum += val;
    }

    if (sum > 0) {
        for (float& val : histogram) {
            val /= sum;
        }
    }
}