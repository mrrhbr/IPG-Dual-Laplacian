
# Supeer pixel Segmentation
Superpixel segmentation is a technique used in image processing that divides an image into regions based on certain features, often resulting in more meaningful and computationally efficient image analysis compared to traditional pixel-based methods.


## Metrics 

- BR ( Boundary Recall )
- UE ( Undersegmentation Error )
- ASA ( Achivable Segmentation Accuracy )
- Explained Variation  

## Models

### A . Non-neural Algoritgms (no weight)
 all metrics are reported based on BSDS500, K=600

| Model | Year | Category | Structure | BR ↑ | UE ↓  | ASA ↑ | EV ↑ | Computational Cost |
|---|---:|---|---|---|---:|---:|---:|---:|
| SLIC | 2012 | Clustering | K-means + local color-spatial distance search | 89.903 | 3.967 | 95.890 | 84.456 | Low |
| SNIC | 2017 | Clustering | Pixel grouping + direct polygon generation (non iterative) | 89.772 | 3.820 | 96.122 | 86.005 | Low | 
| LSC | 2015 | Clusetering | Weighted k-means + normalized feature clustering | 89.745 | 4.400 | 95.640 | 85.823 | Low |
| DBSCAN | 2016 | Clustering | DBSCAN pixel grouping + small-cluster merging | 89.889 | 4.145 | 95.694 | 85.225 | Low | 
| SEEDS | 2013 | Boundary | Initial grouping + iterative boundary optimization | 97.018 | 5.337 | 94.673 | 87.375 | Low
| ERS | 2011 | Graph | Greedy graph merging + size balancing | 94.887 | 4.025 | 95.699 | 82.335 | Medium | 
| DRW | 2020 | Seed initialization + random-walk pixel assignment | 94.577 | 4.209 | 95.644 | 85.110 | 0.813 | Medium–High|


#### Top 3 under the speed and computational cost constraint
| RANK | Model |
|---|---:|
| 1 | DBSCAN |  
| 2 | SLIC |
| 3 | SNIC |


### B . CNN-based Algorithms
 all metrics are reported based on BSDS500, K=600

| Model | Year | Category | Structure | BR ↑ | UE ↓ | ASA ↑ | EV ↑ | Computational Cost |
|---|---:|---|---|---|---:|---:|---:|---:|---:|
| SEAL | 2018 | CNN + classical clustering | CNN learns pixel affinities, then a non-differentiable clustering step | N/R | 0.063 | 0.977 | N/R | High |
| SSN | 2018 | CNN + differentiable clustering | U-Net-style CNN features, then iterative soft k-means | N/R | 0.072 | 0.967 | N/R | Medium | 
| SCN | 2020 | CNN, direct association | U-Net-style FCN predicts the 9-neighbor grid association in one pass | N/R | 0.07 | 0.964 | N/R | Low |
| AINet | 2021 | CNN, direct association | Encoder-decoder with an association-implantation module for pixel-to-grid context | N/R | 0.065 | 0.966 | N/R | Low |
| SIN | 2021 | CNN, direct association | FCN association scores plus horizontal and vertical interpolation steps | N/R | N/R |0.958 | N/R | Low | 
| CDS | 2024 | Learned association | Learned association with a gradient-map auxiliary input, grid size 16 | N/R | 0.059 | 0.978 | N/R | Low |

#### Top 3 under the speed and computational cost constraint
| RANK | Model |
|---|---:|
| 1 | SCN (SpixelFCN) |  
| 2 | CDS |
| 3 | AINet |

### 1. Core Problem

In the current architecture, a Superpixel Map extracted from the input image is used to construct global graph nodes across different MGBs. However, in intermediate and deeper network layers, Feature Maps no longer directly represent low-level visual properties such as color and texture. Instead, they encode increasingly abstract features learned by the network.

This raises a fundamental question:

Is it still conceptually and architecturally justified to use the initial image-based superpixel partition throughout all network stages?

### 2. Potential Assumptions and Research Directions

**Option 1: Fixed Superpixel Partition**

- Extract the Superpixel Map once from the input image.
- Reuse the same spatial partition across all MGBs.
- Recalculate node features from the Feature Map at each stage.
- Reconstruct graph connections based on the updated node features.

**Open question:** Does the initial spatial structure of the image remain suitable for grouping feature representations in deeper network layers?

**Option 2: Dynamic Feature-based Partitioning**

- Apply a segmentation algorithm to the input Feature Map of each MGB.
- Generate new regions according to the features extracted at that stage.
- Use these regions to aggregate information and construct global graph nodes.

This approach requires a segmentation algorithm to be integrated into the network and executed whenever a new global graph is constructed. The algorithm could be either non-neural or learning-based.

**Open question:** Can the benefits of adaptive region formation justify the additional computational cost of performing segmentation at every MGB?

**Option 3: Moving Towards Feature / Region Segmentation**

Instead of restricting the problem to conventional Superpixel Segmentation, we could reformulate it as region formation based on learned features and spatial information.

In this approach:

- Each spatial position in the Feature Map is represented by a feature descriptor.
- Feature similarity and spatial proximity are considered when forming regions.
- The resulting regions are treated as nodes of the global graph.

Potential methods include:

- Clustering-based Region Formation
- K-means and related methods
- Graph-based Clustering
- Spectral Clustering

### 3. Research Questions for Discussion

1. Is the term *Superpixel Segmentation* still conceptually appropriate when applied to intermediate and deep Feature Maps, particularly in a dynamic setting?

2. Is reusing the initial Superpixel Map throughout the network sufficiently justified, or should the spatial partition be updated according to the evolving feature representations?

3. Would it be more appropriate to move beyond conventional Superpixel Segmentation towards *Feature-based Region Formation*, where regions are formed according to feature similarity and spatial proximity?

4. Could spectral methods, particularly *Spectral Clustering*, offer meaningful advantages for region formation and global graph construction compared with simpler clustering approaches?

5. Considering the primary objective of this project—reducing the computational cost of global graph construction—which direction offers a more reasonable trade-off between reconstruction quality and computational efficiency?

### 4. Overall Research Objective

To investigate an efficient approach for transforming pixel-level Feature Maps into a limited number of graph nodes, while preserving relevant information for image reconstruction and reducing the computational cost of global graph construction.
