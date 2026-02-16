/*
  Nihal Sandadi
  10/12/2025

  Implementation of histogram feature extractor
*/
#include "HistogramExtractor.h"
#include <stdexcept>

HistogramExtractor::HistogramExtractor(ColorSpace colorSpace, int binsPerChannel, bool normalize)
    : colorSpace(colorSpace), binsPerChannel(binsPerChannel), normalize(normalize) {
    if (binsPerChannel <= 0) {
        throw std::invalid_argument("Bins per channel must be positive");
    }
}

/*
  image : input image to extract histogram from
  returns a histogram feature vector

  Extracts color histogram from image in specified color space
*/
std::vector<float> HistogramExtractor::extract(const cv::Mat& image) {
    if (image.empty()) {
        throw std::runtime_error("Cannot compute histogram for empty image");
    }

    cv::Mat convertedImage = convertColorSpace(image);

    switch (colorSpace) {
    case ColorSpace::RGB:
        return computeRGBHistogram(convertedImage);
    case ColorSpace::RG_CHROMATICITY:
        return computeRGChromaticityHistogram(convertedImage);
    case ColorSpace::HSV:
        return computeHSVHistogram(convertedImage);
    case ColorSpace::LAB:
        return computeLabHistogram(convertedImage);
    default:
        return computeRGBHistogram(convertedImage);
    }
}

/*
  returns a string name of the histogram type
  Gets descriptive name of the histogram feature extractor
*/
std::string HistogramExtractor::getName() const {
    switch (colorSpace) {
    case ColorSpace::RGB: return "RGB_Histogram";
    case ColorSpace::RG_CHROMATICITY: return "RG_Chromaticity_Histogram";
    case ColorSpace::HSV: return "HSV_Histogram";
    case ColorSpace::LAB: return "Lab_Histogram";
    default: return "Histogram";
    }
}

/*
  returns the size of the feature vector
  Calculates feature vector size based on color space and bins
*/
size_t HistogramExtractor::getFeatureSize() const {
    switch (colorSpace) {
    case ColorSpace::RGB:
    case ColorSpace::HSV:
    case ColorSpace::LAB:
        return binsPerChannel * binsPerChannel * binsPerChannel;
    case ColorSpace::RG_CHROMATICITY:
        return binsPerChannel * binsPerChannel;
    default:
        return binsPerChannel * binsPerChannel * binsPerChannel;
    }
}

/*
  image : input image to convert
  returns a image converted to target color space

  Converts image to specified color space and normalizes values
*/
cv::Mat HistogramExtractor::convertColorSpace(const cv::Mat& image) const {
    cv::Mat converted;

    switch (colorSpace) {
    case ColorSpace::RGB:
        image.convertTo(converted, CV_32F, 1.0 / 255.0);
        break;
    case ColorSpace::RG_CHROMATICITY:
        image.convertTo(converted, CV_32F, 1.0 / 255.0);
        break;
    case ColorSpace::HSV:
        cv::cvtColor(image, converted, cv::COLOR_BGR2HSV);
        converted.convertTo(converted, CV_32F);
        converted.col(0) /= 180.0f;
        converted.col(1) /= 255.0f;
        converted.col(2) /= 255.0f;
        break;
    case ColorSpace::LAB:
        cv::cvtColor(image, converted, cv::COLOR_BGR2Lab);
        converted.convertTo(converted, CV_32F);
        converted.col(0) /= 100.0f;
        converted.col(1) = (converted.col(1) + 128.0f) / 255.0f;
        converted.col(2) = (converted.col(2) + 128.0f) / 255.0f;
        break;
    }

    return converted;
}

/*
  image : RGB image to compute histogram from
  returns a 3D RGB histogram features

  Computes 3D histogram in RGB color space
*/
std::vector<float> HistogramExtractor::computeRGBHistogram(const cv::Mat& image) const {
    int histSize[] = { binsPerChannel, binsPerChannel, binsPerChannel };
    float range[] = { 0, 1 };
    const float* ranges[] = { range, range, range };
    int channels[] = { 0, 1, 2 };

    cv::Mat hist;
    cv::calcHist(&image, 1, channels, cv::Mat(), hist, 3, histSize, ranges, true, false);

    std::vector<float> features(hist.total());
    std::memcpy(features.data(), hist.data, hist.total() * sizeof(float));

    if (normalize) {
        normalizeHistogram(features);
    }

    return features;
}

/*
  image : RGB image to compute histogram from
  returns a 2D RG chromaticity histogram features

  Computes 2D histogram in RG chromaticity color space
*/
std::vector<float> HistogramExtractor::computeRGChromaticityHistogram(const cv::Mat& image) const {
    std::vector<cv::Mat> channels(3);
    cv::split(image, channels);

    cv::Mat B = channels[0], G = channels[1], R = channels[2];
    cv::Mat sum = R + G + B;

    cv::Mat mask = sum > 0;
    cv::Mat r, g;
    cv::divide(R, sum, r, 1.0, CV_32F);
    cv::divide(G, sum, g, 1.0, CV_32F);

    int histSize[] = { binsPerChannel, binsPerChannel };
    float range[] = { 0, 1 };
    const float* ranges[] = { range, range };
    int channels2D[] = { 0, 1 };

    cv::Mat rgChromaticity;
    cv::Mat channels2DArray[] = { r, g };
    cv::merge(channels2DArray, 2, rgChromaticity);

    cv::Mat hist;
    cv::calcHist(&rgChromaticity, 1, channels2D, mask, hist, 2, histSize, ranges, true, false);

    std::vector<float> features(hist.total());
    std::memcpy(features.data(), hist.data, hist.total() * sizeof(float));

    if (normalize) {
        normalizeHistogram(features);
    }

    return features;
}

/*
  image : HSV image to compute histogram from
  returns a 3D HSV histogram features

  Computes 3D histogram in HSV color space
*/
std::vector<float> HistogramExtractor::computeHSVHistogram(const cv::Mat& image) const {
    int histSize[] = { binsPerChannel, binsPerChannel, binsPerChannel };
    float range[] = { 0, 1 };
    const float* ranges[] = { range, range, range };
    int channels[] = { 0, 1, 2 };

    cv::Mat hist;
    cv::calcHist(&image, 1, channels, cv::Mat(), hist, 3, histSize, ranges, true, false);

    std::vector<float> features(hist.total());
    std::memcpy(features.data(), hist.data, hist.total() * sizeof(float));

    if (normalize) {
        normalizeHistogram(features);
    }

    return features;
}

/*
  image : Lab image to compute histogram from
  returns a 3D Lab histogram features

  Computes 3D histogram in Lab color space
*/
std::vector<float> HistogramExtractor::computeLabHistogram(const cv::Mat& image) const {
    int histSize[] = { binsPerChannel, binsPerChannel, binsPerChannel };
    float range[] = { 0, 1 };
    const float* ranges[] = { range, range, range };
    int channels[] = { 0, 1, 2 };

    cv::Mat hist;
    cv::calcHist(&image, 1, channels, cv::Mat(), hist, 3, histSize, ranges, true, false);

    std::vector<float> features(hist.total());
    std::memcpy(features.data(), hist.data, hist.total() * sizeof(float));

    if (normalize) {
        normalizeHistogram(features);
    }

    return features;
}

/*
  histogram : histogram to normalize
  Normalizes histogram to sum to 1.0
*/
void HistogramExtractor::normalizeHistogram(std::vector<float>& histogram) const {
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