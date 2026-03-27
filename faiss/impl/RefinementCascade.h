#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/RaBitQUtils.h>

namespace faiss {

enum TwoDRCRotationMode {
    TWO_DRC_ROTATION_SHARED_PREFIX = 0,
    TWO_DRC_ROTATION_INDEPENDENT_PER_STAGE = 1,
};

struct TwoDRCStage {
    int dims = 0;
    int bits = 32;
};

struct TwoDRCStageLayout {
    int dims = 0;
    int bits = 32;
    size_t code_size = 0;
    bool uses_shared_binary_codes = false;
};

struct TwoDRCQueryState {
    std::vector<rabitq_utils::QueryFactorsData> query_factors;
    std::vector<float> tail_norms;
};

struct TwoDRCBound {
    float lower = 0.0f;
    float upper = 0.0f;
    float exact_distance = 0.0f;
    bool exact = false;
};

struct RefinementCascade {
    int d = 0;
    TwoDRCRotationMode rotation_mode = TWO_DRC_ROTATION_SHARED_PREFIX;
    int rotation_seed = 12345;

    std::vector<TwoDRCStage> stages;
    std::vector<TwoDRCStageLayout> layouts;
    std::vector<std::vector<float>> stage_rotations;

    int shared_binary_max_stage = -1;
    size_t shared_binary_code_size = 0;
    std::vector<uint8_t> shared_binary_codes;

    std::vector<std::vector<uint8_t>> stage_codes;
    std::vector<std::vector<rabitq_utils::SignBitFactorsWithError>>
            stage_sign_factors;
    std::vector<std::vector<rabitq_utils::ExtraBitsFactors>> stage_extra_factors;
    std::vector<float> tail_norms;

    idx_t nstored = 0;

    explicit RefinementCascade(int d_in = 0);

    void set_dimension(int d_in);
    void clear_storage();
    void clear_schedule();
    void set_default_schedule();
    void add_stage(int dims, int bits);
    void set_rotation_mode(TwoDRCRotationMode mode);
    void rebuild_metadata();

    bool uses_single_exact_stage() const;
    size_t nstages() const;
    size_t ntotal() const;

    void append_vectors(idx_t offset, idx_t n, const float* x);
    void permute_entries(idx_t ntotal, const idx_t* perm);

    TwoDRCQueryState make_query_state(const float* q) const;
    TwoDRCBound compute_bound(
            const TwoDRCQueryState& qstate,
            idx_t id,
            int stage_index,
            float confidence_scale = 1.0f,
            DistanceComputer* exact_qdis = nullptr) const;

    size_t codes_size_bytes() const;
    size_t scalar_size_bytes() const;
};

std::vector<TwoDRCStage> make_default_2drc_schedule(int d);

} // namespace faiss
