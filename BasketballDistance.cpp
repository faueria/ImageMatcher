/*
  Nihal Sandadi
  10/12/2025

  Distance metric for basketball image matching
*/
#include "BasketballDistance.h"
#include <cmath>
#include <algorithm>

/*
  feat1 : first image's feature vector
  feat2 : second image's feature vector
  returns double : distance between images (0 = identical, 1 = different)

  Combines orange color, circular shape, and DNN embedding distances
*/
double BasketballDistance::compute(const std::vector<float>& feat1, const std::vector<float>& feat2) {
    if (feat1.size() != 514 || feat2.size() != 514) {
        return 1.0;
    }

    float orange1 = feat1[0];
    float orange2 = feat2[0];
    float circularity1 = feat1[1];
    float circularity2 = feat2[1];

    std::vector<float> dnn1(feat1.begin() + 2, feat1.end());
    std::vector<float> dnn2(feat2.begin() + 2, feat2.end());

    double orangeDist = std::abs(orange1 - orange2);
    double circleDist = std::abs(circularity1 - circularity2);

    double dot = 0.0, norm1 = 0.0, norm2 = 0.0;
    for (size_t i = 0; i < dnn1.size(); i++) {
        dot += dnn1[i] * dnn2[i];
        norm1 += dnn1[i] * dnn1[i];
        norm2 += dnn2[i] * dnn2[i];
    }

    double dnnDist = 1.0;
    if (norm1 > 0 && norm2 > 0) {
        double cosineSim = dot / (std::sqrt(norm1) * std::sqrt(norm2));
        dnnDist = 1.0 - cosineSim;
    }

    return 0.1 * orangeDist + 0.1 * circleDist + 0.8 * dnnDist;
}