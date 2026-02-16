/*
  Nihal Sandadi
  10/12/2025

  Header for histogram feature extractor
*/
#pragma once
#include "FeatureExtractor.h"
#include <opencv2/opencv.hpp>

/*
  Extracts color histograms from images in various color spaces
*/
class HistogramExtractor : public FeatureExtractor {
public:
    enum class ColorSpace { RGB, RG_CHROMATICITY, HSV, LAB };
    enum class HistogramType { COLOR, TEXTURE };

    HistogramExtractor(ColorSpace colorSpace = ColorSpace::RGB,
        int binsPerChannel = 8,
        bool normalize = true);

    std::vector<float> extract(const cv::Mat& image) override;
    std::string getName() const override;
    size_t getFeatureSize() const override;

    void setColorSpace(ColorSpace space) { colorSpace = space; }
    void setBinsPerChannel(int bins) { binsPerChannel = bins; }
    void setNormalize(bool norm) { normalize = norm; }

private:
    ColorSpace colorSpace;
    int binsPerChannel;
    bool normalize;

    cv::Mat convertColorSpace(const cv::Mat& image) const;
    std::vector<float> computeRGBHistogram(const cv::Mat& image) const;
    std::vector<float> computeRGChromaticityHistogram(const cv::Mat& image) const;
    std::vector<float> computeHSVHistogram(const cv::Mat& image) const;
    std::vector<float> computeLabHistogram(const cv::Mat& image) const;

    void normalizeHistogram(std::vector<float>& histogram) const;
};