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

#ifndef SIMPLEKNN_H_INCLUDED
#define SIMPLEKNN_H_INCLUDED

class SimpleKNN
{
public:
	static void knn(int P, float3* points, float* meanDists);
	// K-nearest-neighbour indices (and squared distances) for one cloud, self included as
	// neighbour 0 (matches pointops.knn_query semantics). `base` is the cloud's start index in
	// the concatenated batch, so rows and indices are written globally into idx/dist2 [*, K].
	static void knnIndices(int P, float3* points, int base, int K, int* idx, float* dist2);
};

#endif