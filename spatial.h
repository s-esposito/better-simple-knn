/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include <torch/extension.h>
#include <tuple>

torch::Tensor distCUDA2(const torch::Tensor& points);

// Returns (idx, dist2), each [P, K]: K nearest neighbours (self included as neighbour 0,
// matching pointops.knn_query). dist2 holds squared distances. `offset` (optional) gives
// cumulative per-cloud counts (pointops convention) for batched, per-cloud KNN.
std::tuple<torch::Tensor, torch::Tensor> knnIndices(const torch::Tensor& points, const int K, torch::optional<torch::Tensor> offset);