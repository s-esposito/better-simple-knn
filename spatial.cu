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
knnIndices(const torch::Tensor& points, const int K, torch::optional<torch::Tensor> offset)
{
  TORCH_CHECK(points.dim() == 2 && points.size(1) == 3, "knn_indices expects [P, 3] points");
  TORCH_CHECK(K == 3 || K == 4 || K == 8 || K == 16 || K == 32,
              "knn_indices supports K in {3,4,8,16,32}, got ", K);
  const int P = points.size(0);
  TORCH_CHECK(P >= 1, "knn_indices needs at least 1 point");

  auto pts_c = points.contiguous();
  float3* pts = (float3*)pts_c.data<float>();
  auto int_opts = points.options().dtype(torch::kInt32);
  auto float_opts = points.options().dtype(torch::kFloat32);
  torch::Tensor idx = torch::full({P, K}, -1, int_opts);
  torch::Tensor dist2 = torch::full({P, K}, 0.0, float_opts);
  int* idx_p = idx.data<int>();
  float* dist2_p = dist2.data<float>();

  if (!offset.has_value())
  {
    // Single cloud: all P points, base 0.
    SimpleKNN::knnIndices(P, pts, 0, K, idx_p, dist2_p);
  }
  else
  {
    // Batched: `offset` is cumulative per-cloud counts (pointops convention). KNN is computed
    // independently within each cloud's [start, end) slice; indices are global into `points`.
    auto off = offset.value().to(torch::kCPU).to(torch::kInt32).contiguous();
    const int b = off.numel();
    const int* o = off.data<int>();
    TORCH_CHECK(b == 0 || o[b - 1] == P, "knn_indices: offset[-1] must equal the point count");
    int start = 0;
    for (int i = 0; i < b; i++)
    {
      int end = o[i];
      int Pc = end - start;
      if (Pc > 0)
        SimpleKNN::knnIndices(Pc, pts + start, start, K, idx_p, dist2_p);
      start = end;
    }
  }

  return std::make_tuple(idx, dist2);
}