#include <hip/hip_runtime_api.h>
#include "src/hash/api.h"

#ifndef __HIP_PLATFORM_AMD__
#error "This isolated O-Voxel hash extension is only for AMD HIP"
#endif

namespace {
void require_inputs(const torch::Tensor& keys, const torch::Tensor& values,
                    const torch::Tensor& coords, int w, int h, int d) {
    TORCH_CHECK(keys.is_cuda() && values.is_cuda() && coords.is_cuda()
                && keys.device() == coords.device() && values.device() == coords.device(),
                "O-Voxel hash expects HIP tensors on the same device");
    TORCH_CHECK(keys.is_contiguous() && values.is_contiguous() && coords.is_contiguous()
                && keys.dim() == 1 && values.dim() == 1 && keys.size(0) == values.size(0)
                && coords.dim() == 2 && coords.size(1) == 4 && coords.scalar_type() == torch::kInt32
                && w > 0 && h > 0 && d > 0, "Invalid O-Voxel hash inputs");
    int device = -1;
    auto error = hipGetDevice(&device);
    TORCH_CHECK(error == hipSuccess && device == coords.get_device(), "Incorrect HIP device for O-Voxel hash");
}

void require_valid_launch() {
    auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "O-Voxel HIP hash launch failed: ", hipGetErrorString(error));
}

void insert(torch::Tensor& keys, torch::Tensor& values, const torch::Tensor& coords, int w, int h, int d) {
    require_inputs(keys, values, coords, w, h, d);
    if (!coords.size(0)) return;
    TORCH_CHECK(keys.size(0) >= 2 * coords.size(0), "O-Voxel hash insertion must not fill the table");
    hashmap_insert_3d_idx_as_val_cuda(keys, values, coords, w, h, d);
    require_valid_launch();
}

torch::Tensor lookup(const torch::Tensor& keys, const torch::Tensor& values,
                    const torch::Tensor& coords, int w, int h, int d) {
    require_inputs(keys, values, coords, w, h, d);
    if (!coords.size(0)) return torch::empty({0}, values.options());
    TORCH_CHECK(keys.size(0) > 0, "O-Voxel hash lookup requires a nonempty table");
    auto result = hashmap_lookup_3d_cuda(keys, values, coords, w, h, d);
    require_valid_launch();
    return result;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hashmap_insert_3d_idx_as_val_cuda", &insert);
    m.def("hashmap_lookup_3d_cuda", &lookup);
}
