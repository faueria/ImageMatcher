/*
  Nihal Sandadi
  10/12/2025

  Implementation of multi-histogram feature extractor
*/
#include "MultiHistogramExtractor.h"
#include <stdexcept>

MultiHistogramExtractor::MultiHistogramExtractor(int binsPerChannel)
    : binsPerChannel(binsPerChannel) {
}

/*
  image : input image to extract features from
  returns a combined histogram features from multiple regions

  Extracts RGB histograms from the whole image and the center region
*/
std::vector<float> MultiHistogramExtractor::extract(const cv::Mat& image) {
    if (image.empty()) {
        throw std::runtime_error("Cannot compute histogram for empty image");
    }

    std::vector<float> combinedFeatures;
    std::vector<float> wholeHistogram = computeRGBHistogram(image);
    combinedFeatures.insert(combinedFeatures.end(), wholeHistogram.begin(), wholeHistogram.end());

    int centerX = image.cols / 2;
    int centerY = image.rows / 2;
    int width = image.cols / 2;
    int height = image.rows / 2;
    int startX = centerX - width / 2;
    int startY = centerY - height / 2;

    cv::Rect centerROI(startX, startY, width, height);
    cv::Mat centerRegion = image(centerROI);

    std::vector<float> centerHistogram = computeRGBHistogram(centerRegion);
    combinedFeatures.insert(combinedFeatures.end(), centerHistogram.begin(), centerHistogram.end());

    return combinedFeatures;
}

/*
  image : image to compute histogram from
  returns a 3D RGB histogram features

  computes a normalized 3D RGB histogram from image
*/
std::vector<float> MultiHistogramExtractor::computeRGBHistogram(const cv::Mat& image) const {
    cv::Mat floatImage;
    image.convertTo(floatImage, CV_32F, 1.0 / 255.0);

    int histSize[] = { binsPerChannel, binsPerChannel, binsPerChannel };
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
  histogram : histogram to normalize
  Normalizes the histogram
*/
void MultiHistogramExtractor::normalizeHistogram(std::vector<float>& histogram) const {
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