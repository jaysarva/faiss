#include <faiss/IndexHNSW2DRC.h>

#include <cstring>

#include <faiss/impl/FaissAssert.h>

namespace faiss {

IndexHNSW2DRC::IndexHNSW2DRC() : IndexHNSWFlat(), cascade(0) {
    hnsw.is_2drc = true;
    is_trained = true;
}

IndexHNSW2DRC::IndexHNSW2DRC(int d_in, int M, MetricType metric)
        : IndexHNSWFlat(d_in, M, metric), cascade(d_in) {
    // The 2DRC prototype derives squared-distance bounds, so only L2 is
    // supported in Phase 1.
    FAISS_THROW_IF_NOT(metric == METRIC_L2);
    hnsw.is_2drc = true;
    cascade.set_default_schedule();
}

void IndexHNSW2DRC::set_shared_rotation(bool enabled) {
    cascade.set_rotation_mode(
            enabled ? TWO_DRC_ROTATION_SHARED_PREFIX
                    : TWO_DRC_ROTATION_INDEPENDENT_PER_STAGE);
    cascade.rebuild_metadata();
    if (ntotal > 0) {
        refresh_staged_storage();
    }
}

void IndexHNSW2DRC::clear_schedule() {
    cascade.clear_schedule();
}

void IndexHNSW2DRC::add_stage(int prefix_dims, int bits) {
    cascade.add_stage(prefix_dims, bits);
    if (ntotal > 0) {
        cascade.rebuild_metadata();
        refresh_staged_storage();
    }
}

void IndexHNSW2DRC::set_default_schedule() {
    cascade.set_default_schedule();
    if (ntotal > 0) {
        refresh_staged_storage();
    }
}

void IndexHNSW2DRC::add(idx_t n, const float* x) {
    if (cascade.stages.empty()) {
        cascade.set_default_schedule();
    } else if (cascade.layouts.empty()) {
        cascade.rebuild_metadata();
    }

    const idx_t n0 = ntotal;
    cascade.append_vectors(n0, n, x);
    IndexHNSWFlat::add(n, x);
}

void IndexHNSW2DRC::refresh_staged_storage() {
    auto* flat_storage = dynamic_cast<IndexFlat*>(storage);
    FAISS_THROW_IF_NOT_MSG(
            flat_storage, "IndexHNSW2DRC expects IndexFlat storage");

    if (cascade.stages.empty()) {
        cascade.set_default_schedule();
    } else if (cascade.layouts.empty()) {
        cascade.rebuild_metadata();
    }

    cascade.clear_storage();
    cascade.append_vectors(0, ntotal, flat_storage->get_xb());
}

void IndexHNSW2DRC::reset() {
    cascade.clear_storage();
    IndexHNSWFlat::reset();
}

void IndexHNSW2DRC::permute_entries(const idx_t* perm) {
    cascade.permute_entries(ntotal, perm);
    IndexHNSWFlat::permute_entries(perm);
}

size_t IndexHNSW2DRC::staged_code_size_bytes() const {
    return cascade.codes_size_bytes();
}

size_t IndexHNSW2DRC::staged_scalar_size_bytes() const {
    return cascade.scalar_size_bytes();
}

} // namespace faiss
