#pragma once

#include <faiss/IndexHNSW.h>
#include <faiss/impl/RefinementCascade.h>

namespace faiss {

struct IndexHNSW2DRC : IndexHNSWFlat {
    RefinementCascade cascade;
    float search_delta = 1e-6f;

    IndexHNSW2DRC();
    IndexHNSW2DRC(int d, int M, MetricType metric = METRIC_L2);

    void set_shared_rotation(bool enabled);
    void clear_schedule();
    void add_stage(int prefix_dims, int bits);
    void set_default_schedule();
    void refresh_staged_storage();

    void add(idx_t n, const float* x) override;
    void reset() override;
    void permute_entries(const idx_t* perm) override;

    size_t staged_code_size_bytes() const;
    size_t staged_scalar_size_bytes() const;
};

} // namespace faiss
