## Supeer pixel Segmentation
Superpixel segmentation is a technique used in image processing that divides an image into regions based on certain features, often resulting in more meaningful and computationally efficient image analysis compared to traditional pixel-based methods.


## Metrics 

- BR ( Boundary Recall )
- UE ( Undersegmentation Error )
- ASA ( Achivable Segmentation Accuracy )
- Explained Variation  

## Models

### Non-neural Algoritgms (no weight)
 all metrics are reported based on BSDS500, K=600

| Model | Year | Category | Structure | BR ↑ | UE ↓  | ASA ↑ | EV ↑ | Cost |
|---|---:|---|---|---|---:|---:|---:|---:|---:|
| SLIC | 2012 | Clustering | K-means + local color-spatial distance search | 89.903 | 3.967 | 95.890 | Low |
| SNIC | 2017 | Clustering | Pixel grouping + direct polygon generation (non iterative) | 89.772 | 3.820 | 96.122 | 86.005 | Low | 
| LSC | 2015 | Clusetering | Weighted k-means + normalized feature clustering | 89.745 | 4.400 | 95.640 | 85.823 | Low |
| DBSCAN | 2016 | Clustering | DBSCAN pixel grouping + small-cluster merging | 89.889 | 4.145 | 95.694 | 85.225 | Low | 
| SEEDS | 2013 | Boundary | Initial grouping + iterative boundary optimization | 97.018 | 5.337 | 94.673 | 87.375 | Low
| ERS | 2011 | Graph | Greedy graph merging + size balancing | 94.887 | 4.025 | 95.699 | 82.335 | Medium | 
| DRW | 2020 | Seed initialization + random-walk pixel assignment | 94.577 | 4.209 | 95.644 | 85.110 | 0.813 | Medium–High |


#### Top 3 under the speed and computational cost constraint
| RANK | Model |
|---|---:|
| 1 | DBSCAN |  
| 2 | SLIC |
| 3 | SNIC |
