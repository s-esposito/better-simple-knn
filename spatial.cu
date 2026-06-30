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

#include "spatial.h"
#include "simple_knn.h"

torch::Tensor
distCUDA2(const torch::Tensor& points)
{
  const int P = points.size(0);

  auto float_opts = points.options().dtype(torch::kFloat32);
  torch::Tensor means = torch::full({P}, 0.0, float_opts);
  
  SimpleKNN::knn(P, (float3*)points.contiguous().data<float>(), means.contiguous().data<float>());

  return means;
}

std::tuple<torch::Tensor, torch::Tensor>
knnIndices(const torch::Tensor& points, const int K)
{
  TORCH_CHECK(points.dim() == 2 && points.size(1) == 3, "knn_indices expects [P, 3] points");
  TORCH_CHECK(K == 3 || K == 4 || K == 8 || K == 16 || K == 32,
              "knn_indices supports K in {3,4,8,16,32}, got ", K);
  const int P = points.size(0);
  TORCH_CHECK(P >= 1, "knn_indices needs at least 1 point");

  auto int_opts = points.options().dtype(torch::kInt32);
  auto float_opts = points.options().dtype(torch::kFloat32);
  torch::Tensor idx = torch::full({P, K}, -1, int_opts);
  torch::Tensor dist2 = torch::full({P, K}, 0.0, float_opts);

  SimpleKNN::knnIndices(P, (float3*)points.contiguous().data<float>(), K,
                        idx.contiguous().data<int>(), dist2.contiguous().data<float>());

  return std::make_tuple(idx, dist2);
}