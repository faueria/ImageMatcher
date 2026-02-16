<h1>HOW TO RUN</h1>

<h3>Option 1: single program approach</h3>

ImageMatcher single <target_image> <database_dir> <feature_type> <distance_metric> <num_matches>

single = run everything in one program
target_image = path to query image you want to match
database_dir = database of images
feature_type = features to extract (CenterPatch for Task 1)
distance_metric = how to compare features (SSD for Task 1)
num_matches = number of top results to return, inclusive of input image

Example: ImageMatcher single query.jpg images_folder CenterPatch SSD 5

<h3>Option 2: Two-Program Approach</h3>

Run feature extraction:

ImageMatcher extract <database_dir> <feature_type> <output_file>

extract = compute features first for faster future searches
database_dir = database of images
feature_type = features to extract (CenterPatch for Task 1)
output_file = file to save the extracted features

Example: ImageMatcher extract images_folder CenterPatch features.bin

Run matching:

ImageMatcher match <target_image> <feature_file> <feature_type> <distance_metric> <num_matches>

match = search using precomputed features
target_image = path to query image
feature_file = file containing precomputed features
feature_type = must match what was used to create features
distance_metric = method to compare features (SSD for Task 1)
num_matches = number of top results to return

Example: ImageMatcher match query.jpg features.bin CenterPatch SSD 5


<h3>List of Queries Used</h3>

Required Image 1:
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.1016.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" CenterPatch SSD 4

Required Image 2:
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0164.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" RG_Chromaticity_Histogram HistogramIntersection 4

Required Image 3:
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0274.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" MultiHistogram WeightedHistogram 4

Required Image 4:
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0535.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" TextureColorHistogram EqualWeighted 4

Required Image 5:
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0893.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" ResNetEmbedding Cosine 4
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0164.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" ResNetEmbedding Cosine 4

Required Image 6:
texture and color
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0236.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" TextureColorHistogram EqualWeighted 4

multi hist
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0236.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" MultiHistogram WeightedHistogram 4

-

dnn
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0236.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" ResNetEmbedding Cosine 4

Optional Image 6.1:
texture and color
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0635.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" TextureColorHistogram EqualWeighted 4

multi hist
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0635.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" MultiHistogram WeightedHistogram 4

-

dnn
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0635.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" ResNetEmbedding Cosine 4

Optional Image 6.2:
texture and color
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.1072.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" TextureColorHistogram EqualWeighted 4

multi hist
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.1072.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" MultiHistogram WeightedHistogram 4

-

dnn
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.1072.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" ResNetEmbedding Cosine 4

Required Image 7:
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0280.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" Basketball Basketball 6
ImageMatcher single "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0284.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" Basketball Basketball 6

Extensions:

2-program
ImageMatcher extract "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" CenterPatch "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\output.txt"
ImageMatcher match "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.1016.jpg"  "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\output.txt" CenterPatch SSD 4

Anomaly
ImageMatcher anomaly "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" MultiHistogram WeightedHistogram 10

multi-query fusion
ImageMatcher multi "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0709.jpg;C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.1080.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" TextureColorHistogram SSD 4 max
ImageMatcher multi "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0344.jpg;C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus\pic.0135.jpg" "C:\Users\Nihal Sandadi\Desktop\computer vision\hw2\olympus" TextureColorHistogram SSD 4 max