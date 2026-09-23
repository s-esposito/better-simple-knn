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

#define BOX_SIZE 1024

#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "simple_knn.h"
#include <cfloat>
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <vector>
#include <cuda_runtime_api.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <algorithm>
#define __CUDACC__
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

struct CustomMin
{
	__device__ __forceinline__
		float3 operator()(const float3& a, const float3& b) const {
		return { min(a.x, b.x), min(a.y, b.y), min(a.z, b.z) };
	}
};

struct CustomMax
{
	__device__ __forceinline__
		float3 operator()(const float3& a, const float3& b) const {
		return { max(a.x, b.x), max(a.y, b.y), max(a.z, b.z) };
	}
};

__host__ __device__ uint32_t prepMorton(uint32_t x)
{
	x = (x | (x << 16)) & 0x030000FF;
	x = (x | (x << 8)) & 0x0300F00F;
	x = (x | (x << 4)) & 0x030C30C3;
	x = (x | (x << 2)) & 0x09249249;
	return x;
}

__host__ __device__ uint32_t coord2Morton(float3 coord, float3 minn, float3 maxx)
{
	uint32_t x = prepMorton(((coord.x - minn.x) / (maxx.x - minn.x)) * ((1 << 10) - 1));
	uint32_t y = prepMorton(((coord.y - minn.y) / (maxx.y - minn.y)) * ((1 << 10) - 1));
	uint32_t z = prepMorton(((coord.z - minn.z) / (maxx.z - minn.z)) * ((1 << 10) - 1));

	return x | (y << 1) | (z << 2);
}

// bbox = {min, max} on the device, so the host never waits for the bbox reduction.
__global__ void coord2Morton(int P, const float3* points, const float3* bbox, uint32_t* codes)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	codes[idx] = coord2Morton(points[idx], bbox[0], bbox[1]);
}

__global__ void iota(int P, uint32_t* out)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx < P)
		out[idx] = idx;
}

// Scratch memory from PyTorch's caching allocator. Unlike a device_vector (raw cudaMalloc/cudaFree,
// and cudaFree synchronizes the device), allocating and freeing it does not sync.
struct TorchBuffer
{
	void* ptr;
	explicit TorchBuffer(size_t bytes) : ptr(bytes ? c10::cuda::CUDACachingAllocator::raw_alloc(bytes) : nullptr) {}
	~TorchBuffer() { if (ptr) c10::cuda::CUDACachingAllocator::raw_delete(ptr); }
	TorchBuffer(const TorchBuffer&) = delete;
	TorchBuffer& operator=(const TorchBuffer&) = delete;
	template<typename T> T* as() const { return static_cast<T*>(ptr); }
};

struct MinMax
{
	float3 minn;
	float3 maxx;
};

__global__ void boxMinMax(uint32_t P, float3* points, uint32_t* indices, MinMax* boxes)
{
	auto idx = cg::this_grid().thread_rank();

	MinMax me;
	if (idx < P)
	{
		me.minn = points[indices[idx]];
		me.maxx = points[indices[idx]];
	}
	else
	{
		me.minn = { FLT_MAX, FLT_MAX, FLT_MAX };
		me.maxx = { -FLT_MAX,-FLT_MAX,-FLT_MAX };
	}

	__shared__ MinMax redResult[BOX_SIZE];

	for (int off = BOX_SIZE / 2; off >= 1; off /= 2)
	{
		if (threadIdx.x < 2 * off)
			redResult[threadIdx.x] = me;
		__syncthreads();

		if (threadIdx.x < off)
		{
			MinMax other = redResult[threadIdx.x + off];
			me.minn.x = min(me.minn.x, other.minn.x);
			me.minn.y = min(me.minn.y, other.minn.y);
			me.minn.z = min(me.minn.z, other.minn.z);
			me.maxx.x = max(me.maxx.x, other.maxx.x);
			me.maxx.y = max(me.maxx.y, other.maxx.y);
			me.maxx.z = max(me.maxx.z, other.maxx.z);
		}
		__syncthreads();
	}

	if (threadIdx.x == 0)
		boxes[blockIdx.x] = me;
}

__device__ __host__ float distBoxPoint(const MinMax& box, const float3& p)
{
	float3 diff = { 0, 0, 0 };
	if (p.x < box.minn.x || p.x > box.maxx.x)
		diff.x = min(abs(p.x - box.minn.x), abs(p.x - box.maxx.x));
	if (p.y < box.minn.y || p.y > box.maxx.y)
		diff.y = min(abs(p.y - box.minn.y), abs(p.y - box.maxx.y));
	if (p.z < box.minn.z || p.z > box.maxx.z)
		diff.z = min(abs(p.z - box.minn.z), abs(p.z - box.maxx.z));
	return diff.x * diff.x + diff.y * diff.y + diff.z * diff.z;
}

template<int K>
__device__ void updateKBest(const float3& ref, const float3& point, float* knn)
{
	float3 d = { point.x - ref.x, point.y - ref.y, point.z - ref.z };
	float dist = d.x * d.x + d.y * d.y + d.z * d.z;
	for (int j = 0; j < K; j++)
	{
		if (knn[j] > dist)
		{
			float t = knn[j];
			knn[j] = dist;
			dist = t;
		}
	}
}

__global__ void boxMeanDist(uint32_t P, float3* points, uint32_t* indices, MinMax* boxes, float* dists)
{
	int idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	float3 point = points[indices[idx]];
	float best[3] = { FLT_MAX, FLT_MAX, FLT_MAX };

	for (int i = max(0, idx - 3); i <= min(P - 1, idx + 3); i++)
	{
		if (i == idx)
			continue;
		updateKBest<3>(point, points[indices[i]], best);
	}

	float reject = best[2];
	best[0] = FLT_MAX;
	best[1] = FLT_MAX;
	best[2] = FLT_MAX;

	for (int b = 0; b < (P + BOX_SIZE - 1) / BOX_SIZE; b++)
	{
		MinMax box = boxes[b];
		float dist = distBoxPoint(box, point);
		if (dist > reject || dist > best[2])
			continue;

		for (int i = b * BOX_SIZE; i < min(P, (b + 1) * BOX_SIZE); i++)
		{
			if (i == idx)
				continue;
			updateKBest<3>(point, points[indices[i]], best);
		}
	}
	dists[indices[idx]] = (best[0] + best[1] + best[2]) / 3.0f;
}

// Shared setup for the Morton-box KNN kernels: reduce the point-cloud bbox, Morton-sort the
// points, and build the per-BOX_SIZE bounding boxes. Fills indices_sorted (the Morton
// permutation) and boxes; used by both knn (distCUDA2) and knnIndices.
// indices_sorted must hold P entries and boxes (P + BOX_SIZE - 1) / BOX_SIZE. Nothing here syncs.
static void buildMortonBoxes(int P, float3* points, uint32_t* indices_sorted, MinMax* boxes)
{
	float3 init = { 0, 0, 0 };
	TorchBuffer bbox(2 * sizeof(float3));  // {min, max}
	TorchBuffer morton(P * sizeof(uint32_t)), morton_sorted(P * sizeof(uint32_t)), indices(P * sizeof(uint32_t));

	size_t reduce_bytes = 0, sort_bytes = 0;
	cub::DeviceReduce::Reduce(nullptr, reduce_bytes, points, bbox.as<float3>(), P, CustomMin(), init);
	cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, morton.as<uint32_t>(), morton_sorted.as<uint32_t>(), indices.as<uint32_t>(), indices_sorted, P);
	TorchBuffer temp_storage(std::max(reduce_bytes, sort_bytes));

	cub::DeviceReduce::Reduce(temp_storage.ptr, reduce_bytes, points, bbox.as<float3>(), P, CustomMin(), init);
	cub::DeviceReduce::Reduce(temp_storage.ptr, reduce_bytes, points, bbox.as<float3>() + 1, P, CustomMax(), init);

	coord2Morton << <(P + 255) / 256, 256 >> > (P, points, bbox.as<float3>(), morton.as<uint32_t>());
	iota << <(P + 255) / 256, 256 >> > (P, indices.as<uint32_t>());

	cub::DeviceRadixSort::SortPairs(temp_storage.ptr, sort_bytes, morton.as<uint32_t>(), morton_sorted.as<uint32_t>(), indices.as<uint32_t>(), indices_sorted, P);

	boxMinMax << <(P + BOX_SIZE - 1) / BOX_SIZE, BOX_SIZE >> > (P, points, indices_sorted, boxes);
}

void SimpleKNN::knn(int P, float3* points, float* meanDists)
{
	uint32_t num_boxes = (P + BOX_SIZE - 1) / BOX_SIZE;
	TorchBuffer indices_sorted(P * sizeof(uint32_t)), boxes(num_boxes * sizeof(MinMax));
	buildMortonBoxes(P, points, indices_sorted.as<uint32_t>(), boxes.as<MinMax>());

	boxMeanDist << <num_boxes, BOX_SIZE >> > (P, points, indices_sorted.as<uint32_t>(), boxes.as<MinMax>(), meanDists);
}

// Insertion-sort variant of updateKBest that carries the neighbour's index alongside its
// squared distance, keeping knnDist[]/knnIdx[] sorted ascending (the K nearest so far).
template<int K>
__device__ void updateKBestIdx(const float3& ref, const float3& point, int point_idx, float* knnDist, int* knnIdx)
{
	float3 d = { point.x - ref.x, point.y - ref.y, point.z - ref.z };
	float dist = d.x * d.x + d.y * d.y + d.z * d.z;
	// Fast reject: knnDist[] is sorted ascending, so a candidate no closer than the current
	// K-th best can't enter -- skip the O(K) insertion scan (the common case during a scan).
	if (dist >= knnDist[K - 1])
		return;
	int idx = point_idx;
	for (int j = 0; j < K; j++)
	{
		if (knnDist[j] > dist)
		{
			float td = knnDist[j]; knnDist[j] = dist; dist = td;
			int ti = knnIdx[j]; knnIdx[j] = idx; idx = ti;
		}
	}
}

// Per-point exact K-NN (self included as neighbour 0, dist 0) using the same Morton-box pruning
// as boxMeanDist. `points`/`indices` are this cloud's slice; `base` is its start in the
// concatenated batch, so rows and neighbour indices are written as global ([base, base+P)).
template<int K>
__global__ void boxKNN(uint32_t P, const float3* points, const uint32_t* indices, const MinMax* boxes, int base, int* out_idx, float* out_dist2)
{
	int idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	int self = indices[idx];
	float3 point = points[self];

	float best[K];
	int bestI[K];
	for (int j = 0; j < K; j++) { best[j] = FLT_MAX; bestI[j] = -1; }

	uint32_t num_boxes = (P + BOX_SIZE - 1) / BOX_SIZE;
	uint32_t own = idx / BOX_SIZE;

	// Scan the query's own box first: it holds self (dist 0) and most near neighbours, so
	// best[K-1] is seeded tight and the remaining boxes prune well -- no separate window pass.
	for (int i = own * BOX_SIZE; i < min(P, (own + 1) * BOX_SIZE); i++)
		updateKBestIdx<K>(point, points[indices[i]], indices[i], best, bestI);

	// Exact scan over the other non-pruned boxes; each point is visited exactly once.
	for (uint32_t b = 0; b < num_boxes; b++)
	{
		if (b == own)
			continue;
		if (distBoxPoint(boxes[b], point) > best[K - 1])
			continue;
		for (int i = b * BOX_SIZE; i < min(P, (b + 1) * BOX_SIZE); i++)
			updateKBestIdx<K>(point, points[indices[i]], indices[i], best, bestI);
	}

	for (int j = 0; j < K; j++)
	{
		out_idx[(base + self) * K + j] = bestI[j] < 0 ? -1 : base + bestI[j];
		out_dist2[(base + self) * K + j] = best[j];
	}
}

void SimpleKNN::knnIndices(int P, float3* points, int base, int K, int* idx, float* dist2)
{
	TorchBuffer indices_sorted(P * sizeof(uint32_t)), boxes((P + BOX_SIZE - 1) / BOX_SIZE * sizeof(MinMax));
	buildMortonBoxes(P, points, indices_sorted.as<uint32_t>(), boxes.as<MinMax>());

	// boxKNN keeps best[K]/bestI[K] in registers, so it can't run BOX_SIZE(=1024) threads/block
	// (exceeds the 64K-register/block limit for larger K). It indexes queries by global thread
	// rank, independent of the box layout, so launch it with a small block instead.
	const int KNN_THREADS = 128;
	uint32_t knn_blocks = (P + KNN_THREADS - 1) / KNN_THREADS;
	switch (K)
	{
	case 3:  boxKNN<3>  << <knn_blocks, KNN_THREADS >> > (P, points, indices_sorted.as<uint32_t>(), boxes.as<MinMax>(), base, idx, dist2); break;
	case 4:  boxKNN<4>  << <knn_blocks, KNN_THREADS >> > (P, points, indices_sorted.as<uint32_t>(), boxes.as<MinMax>(), base, idx, dist2); break;
	case 8:  boxKNN<8>  << <knn_blocks, KNN_THREADS >> > (P, points, indices_sorted.as<uint32_t>(), boxes.as<MinMax>(), base, idx, dist2); break;
	case 16: boxKNN<16> << <knn_blocks, KNN_THREADS >> > (P, points, indices_sorted.as<uint32_t>(), boxes.as<MinMax>(), base, idx, dist2); break;
	case 32: boxKNN<32> << <knn_blocks, KNN_THREADS >> > (P, points, indices_sorted.as<uint32_t>(), boxes.as<MinMax>(), base, idx, dist2); break;
	}
}