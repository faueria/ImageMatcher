/*
  Nihal Sandadi
  10/12/2025

  Implementation of ResNet embedding extractor
*/
#include "ResNetEmbeddingExtractor.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <stdexcept>

/*
  csvFilePath : path to CSV file containing embeddings
  Constructs extractor and loads the computed ResNet embeddings
*/
ResNetEmbeddingExtractor::ResNetEmbeddingExtractor(const std::string& csvFilePath)
    : csvFilePath(csvFilePath) {
    loadEmbeddings();
}

/*
  Loads the computed ResNet18 embeddings from CSV file
*/
void ResNetEmbeddingExtractor::loadEmbeddings() {
    std::ifstream file(csvFilePath);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open CSV file: " + csvFilePath);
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
            embeddings[filename] = embedding;
        }
    }

    std::cout << "Loaded " << embeddings.size() << " ResNet18 embeddings from CSV." << std::endl;
}

/*
  image : input image
  returns an empty vector

  Placeholder method
*/
std::vector<float> ResNetEmbeddingExtractor::extract(const cv::Mat& image) {
    return std::vector<float>();
}

/*
  filename : full path to image file
  returns a 512-dimensional ResNet embedding

  Retrieves precomputed ResNet embedding for given filename
*/
std::vector<float> ResNetEmbeddingExtractor::getEmbeddingByFilename(const std::string& filename) const {
    std::string shortFilename = getFilenameFromPath(filename);
    auto it = embeddings.find(shortFilename);
    if (it != embeddings.end()) {
        return it->second;
    }
    throw std::runtime_error("No ResNet embedding found for: " + shortFilename);
}

/*
  filename : image filename to check
  returns true if embedding exists for filename

  Checks if ResNet embedding exists for given filename
*/
bool ResNetEmbeddingExtractor::hasEmbedding(const std::string& filename) const {
    std::string shortFilename = getFilenameFromPath(filename);
    return embeddings.find(shortFilename) != embeddings.end();
}

/*
  fullPath : full file path
  returns a filename without directory path

  Extracts filename from full file path
*/
std::string ResNetEmbeddingExtractor::getFilenameFromPath(const std::string& fullPath) const {
    size_t lastSlash = fullPath.find_last_of("/\\");
    if (lastSlash != std::string::npos) {
        return fullPath.substr(lastSlash + 1);
    }
    return fullPath;
}