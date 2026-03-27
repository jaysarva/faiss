#include <faiss/impl/RefinementCascade.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#include <faiss/VectorTransform.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/RaBitQuantizerMultiBit.h>
#include <faiss/utils/distances.h>

namespace faiss {

namespace {

using rabitq_utils::ExtraBitsFactors;
using rabitq_utils::QueryFactorsData;
using rabitq_utils::SignBitFactorsWithError;

constexpr int kBinaryBits = 1;
constexpr int kNibbleBits = 4;
constexpr int kExactBits = 32;
// c_epsilon = 5.75 from Extended RaBitQ's full-D experiments. Prefix-local
// stages may need recalibration because the effective error scales with the
// prefix dimension; see PLAN.md Phase 3.
constexpr float kMultiBitErrorConstant = 5.75f;
// Phase 1 keeps pruning calibrated conservatively until SIFT1M-derived stage
// constants are available. This inflates the theoretical prefix radius
// uniformly across stages instead of dropping the prefix term from the lower
// bound altogether.
constexpr float kBinaryPrefixConfidenceCalibration = 4.0f;
constexpr float kMultiBitPrefixConfidenceCalibration = 2.0f;

inline size_t binary_code_size(int dims) {
    return (dims + 7) / 8;
}

inline size_t extra_code_size(int dims, int bits) {
    if (bits <= kBinaryBits) {
        return 0;
    }
    return (size_t(dims) * size_t(bits - 1) + 7) / 8;
}

inline size_t code_size_for_bits(int dims, int bits) {
    if (bits == kBinaryBits) {
        return binary_code_size(dims);
    }
    if (bits == kNibbleBits) {
        return binary_code_size(dims) + extra_code_size(dims, bits);
    }
    if (bits == kExactBits) {
        return 0;
    }
    FAISS_THROW_FMT("unsupported 2DRC bit width: %d", bits);
}

inline void apply_rotation(
        const std::vector<float>& rotation,
        const float* x,
        int dims,
        float* y) {
    for (int i = 0; i < dims; ++i) {
        const float* row = rotation.data() + i * dims;
        float acc = 0.0f;
        for (int j = 0; j < dims; ++j) {
            acc += row[j] * x[j];
        }
        y[i] = acc;
    }
}

inline void set_binary_bit(uint8_t* code, int bit_index) {
    code[bit_index / 8] |= uint8_t(1u << (bit_index % 8));
}

inline bool get_binary_bit(const uint8_t* code, int bit_index) {
    return (code[bit_index / 8] >> (bit_index % 8)) & 1u;
}

inline void pack_binary_code(const float* rotated, int dims, uint8_t* code) {
    std::memset(code, 0, binary_code_size(dims));
    for (int i = 0; i < dims; ++i) {
        if (rotated[i] >= 0.0f) {
            set_binary_bit(code, i);
        }
    }
}

inline float compute_tail_norm(const float* x, int start, int d) {
    if (start >= d) {
        return 0.0f;
    }
    float norm_sq = 0.0f;
    for (int i = start; i < d; ++i) {
        norm_sq += x[i] * x[i];
    }
    return std::sqrt(norm_sq);
}

inline float compute_1bit_prefix_distance(
        const uint8_t* sign_bits,
        const SignBitFactorsWithError& db_factors,
        const QueryFactorsData& query_factors,
        int dims) {
    float dot_qo = 0.0f;
    uint64_t sum_q = 0;

    for (int i = 0; i < dims; ++i) {
        const bool bit = get_binary_bit(sign_bits, i);
        dot_qo += bit ? query_factors.rotated_q[i] : 0.0f;
        sum_q += bit ? 1u : 0u;
    }

    const float normalized_distance =
            query_factors.c1 * dot_qo + query_factors.c2 * sum_q;
    return rabitq_utils::compute_1bit_adjusted_distance(
            normalized_distance,
            db_factors,
            query_factors,
            false,
            1,
            dims);
}

inline float compute_prefix_error_radius(
        const SignBitFactorsWithError& db_factors,
        const QueryFactorsData& query_factors,
        int bits,
        int dims,
        int full_dims,
        float confidence_scale) {
    // Prefix-local stages pay the sqrt(D / l) inflation from Assumption 1 /
    // Theorem 1 because the RaBitQ concentration now lives on the prefix
    // dimension instead of the full embedding dimension.
    const float calibration = bits == kBinaryBits
            ? kBinaryPrefixConfidenceCalibration
            : kMultiBitPrefixConfidenceCalibration;
    const float prefix_inflation =
            calibration *
            std::sqrt(float(std::max(1, full_dims)) / float(std::max(1, dims)));
    if (bits == kBinaryBits) {
        return confidence_scale * prefix_inflation * db_factors.f_error *
                query_factors.g_error;
    }

    const float alpha_q = std::sqrt(std::max(0.0f, query_factors.qr_to_c_L2sqr));
    const float alpha_v = std::sqrt(std::max(0.0f, db_factors.or_minus_c_l2sqr));
    const float eta = kMultiBitErrorConstant * std::pow(2.0f, -float(bits)) /
            std::sqrt(float(std::max(1, dims)));
    return confidence_scale * prefix_inflation * 2.0f * alpha_q * alpha_v * eta;
}

inline QueryFactorsData make_query_factors_for_stage(
        const float* rotated_prefix,
        int dims,
        int bits) {
    std::vector<float> rotated_q;
    std::vector<uint8_t> rotated_qq;
    QueryFactorsData query_factors = rabitq_utils::compute_query_factors(
            rotated_prefix,
            dims,
            nullptr,
            uint8_t(std::min(bits, kNibbleBits)),
            false,
            METRIC_L2,
            rotated_q,
            rotated_qq);
    query_factors.rotated_q.swap(rotated_q);
    return query_factors;
}

} // namespace

std::vector<TwoDRCStage> make_default_2drc_schedule(int d) {
    std::vector<TwoDRCStage> schedule;
    const int candidates[4] = {
            std::max(1, d / 8),
            std::max(1, d / 4),
            std::max(1, d / 2),
            d};
    const int bits[4] = {1, 1, 4, 32};

    int prev_dims = 0;
    for (int i = 0; i < 4; ++i) {
        int dims = candidates[i];
        if (i == 3) {
            dims = d;
        }
        if (dims <= prev_dims && dims != d) {
            continue;
        }
        if (dims == d && !schedule.empty() && schedule.back().dims == d) {
            schedule.back().bits = bits[i];
            continue;
        }
        schedule.push_back({dims, bits[i]});
        prev_dims = dims;
    }

    if (schedule.empty() || schedule.back().dims != d ||
        schedule.back().bits != kExactBits) {
        schedule.push_back({d, kExactBits});
    }

    return schedule;
}

RefinementCascade::RefinementCascade(int d_in) : d(d_in) {}

void RefinementCascade::set_dimension(int d_in) {
    d = d_in;
}

void RefinementCascade::clear_storage() {
    shared_binary_codes.clear();
    for (auto& codes : stage_codes) {
        codes.clear();
    }
    for (auto& sign_factors : stage_sign_factors) {
        sign_factors.clear();
    }
    for (auto& extra_factors : stage_extra_factors) {
        extra_factors.clear();
    }
    tail_norms.clear();
    nstored = 0;
}

void RefinementCascade::clear_schedule() {
    stages.clear();
    layouts.clear();
    stage_rotations.clear();
    stage_codes.clear();
    stage_sign_factors.clear();
    stage_extra_factors.clear();
    shared_binary_max_stage = -1;
    shared_binary_code_size = 0;
    clear_storage();
}

void RefinementCascade::set_default_schedule() {
    stages = make_default_2drc_schedule(d);
    rebuild_metadata();
}

void RefinementCascade::add_stage(int dims, int bits) {
    stages.push_back({dims, bits});
}

void RefinementCascade::set_rotation_mode(TwoDRCRotationMode mode) {
    rotation_mode = mode;
}

void RefinementCascade::rebuild_metadata() {
    FAISS_THROW_IF_NOT_MSG(d > 0, "2DRC requires a positive dimension");
    FAISS_THROW_IF_NOT_MSG(!stages.empty(), "2DRC schedule must not be empty");

    shared_binary_max_stage = -1;
    shared_binary_code_size = 0;

    layouts.resize(stages.size());
    stage_rotations.assign(stages.size(), {});
    stage_codes.assign(stages.size(), {});
    stage_sign_factors.assign(stages.size(), {});
    stage_extra_factors.assign(stages.size(), {});

    int prev_dims = 0;
    for (size_t i = 0; i < stages.size(); ++i) {
        const auto& stage = stages[i];
        FAISS_THROW_IF_NOT(stage.dims > prev_dims);
        FAISS_THROW_IF_NOT(stage.dims <= d);
        FAISS_THROW_IF_NOT(
                stage.bits == kBinaryBits || stage.bits == kNibbleBits ||
                stage.bits == kExactBits);

        if (stage.bits == kExactBits) {
            FAISS_THROW_IF_NOT(i + 1 == stages.size());
            FAISS_THROW_IF_NOT(stage.dims == d);
        }

        layouts[i].dims = stage.dims;
        layouts[i].bits = stage.bits;
        layouts[i].code_size = code_size_for_bits(stage.dims, stage.bits);
        layouts[i].uses_shared_binary_codes =
                rotation_mode == TWO_DRC_ROTATION_SHARED_PREFIX &&
                stage.bits == kBinaryBits;

        if (layouts[i].uses_shared_binary_codes) {
            shared_binary_max_stage = int(i);
            shared_binary_code_size = binary_code_size(stage.dims);
        }

        prev_dims = stage.dims;
    }

    int previous_approx_dims = 0;
    std::vector<float> previous_rotation;
    int rotation_ordinal = 0;
    for (size_t i = 0; i < stages.size(); ++i) {
        const auto& stage = stages[i];
        if (stage.bits == kExactBits) {
            continue;
        }

        if (rotation_mode == TWO_DRC_ROTATION_SHARED_PREFIX) {
            const int block_dims = stage.dims - previous_approx_dims;
            RandomRotationMatrix rr(block_dims, block_dims);
            rr.init(rotation_seed + rotation_ordinal);

            std::vector<float> rotation(stage.dims * stage.dims, 0.0f);
            // Shared-prefix mode builds one nested block-diagonal family of
            // rotations. The top-left block for an earlier stage is copied
            // verbatim into every later shared stage so smaller binary codes
            // remain exact prefixes of the longest shared code.
            for (int r = 0; r < previous_approx_dims; ++r) {
                for (int c = 0; c < previous_approx_dims; ++c) {
                    rotation[r * stage.dims + c] =
                            previous_rotation[r * previous_approx_dims + c];
                }
            }

            for (int r = 0; r < block_dims; ++r) {
                for (int c = 0; c < block_dims; ++c) {
                    rotation[(previous_approx_dims + r) * stage.dims +
                             previous_approx_dims + c] =
                            rr.A[r * block_dims + c];
                }
            }

            stage_rotations[i] = rotation;
            previous_rotation = std::move(rotation);
            previous_approx_dims = stage.dims;
        } else {
            RandomRotationMatrix rr(stage.dims, stage.dims);
            rr.init(rotation_seed + rotation_ordinal);
            stage_rotations[i] = rr.A;
        }

        rotation_ordinal++;
    }

    clear_storage();
}

bool RefinementCascade::uses_single_exact_stage() const {
    return stages.size() == 1 && stages[0].bits == kExactBits &&
            stages[0].dims == d;
}

size_t RefinementCascade::nstages() const {
    return stages.size();
}

size_t RefinementCascade::ntotal() const {
    return size_t(nstored);
}

void RefinementCascade::append_vectors(idx_t offset, idx_t n, const float* x) {
    FAISS_THROW_IF_NOT(offset == nstored);
    if (n == 0) {
        return;
    }

    const idx_t new_total = offset + n;
    const size_t num_stages = stages.size();

    tail_norms.resize(size_t(new_total) * num_stages);
    if (shared_binary_max_stage >= 0) {
        shared_binary_codes.resize(size_t(new_total) * shared_binary_code_size);
    }

    for (size_t stage = 0; stage < num_stages; ++stage) {
        if (stages[stage].bits == kExactBits) {
            continue;
        }

        stage_sign_factors[stage].resize(new_total);
        if (stages[stage].bits > kBinaryBits) {
            stage_extra_factors[stage].resize(new_total);
        }

        if (!layouts[stage].uses_shared_binary_codes) {
            stage_codes[stage].resize(size_t(new_total) * layouts[stage].code_size);
        }
    }

#pragma omp parallel for if (n > 256)
    for (idx_t i = 0; i < n; ++i) {
        const idx_t absolute_id = offset + i;
        const float* xi = x + i * d;

        for (size_t stage = 0; stage < num_stages; ++stage) {
            tail_norms[size_t(absolute_id) * num_stages + stage] =
                    compute_tail_norm(xi, stages[stage].dims, d);
        }

        std::vector<float> shared_binary_rotated;
        if (shared_binary_max_stage >= 0) {
            const int dims = stages[shared_binary_max_stage].dims;
            shared_binary_rotated.resize(dims);
            apply_rotation(
                    stage_rotations[shared_binary_max_stage],
                    xi,
                    dims,
                    shared_binary_rotated.data());

            uint8_t* shared_code = shared_binary_codes.data() +
                    size_t(absolute_id) * shared_binary_code_size;
            pack_binary_code(shared_binary_rotated.data(), dims, shared_code);
        }

        for (size_t stage = 0; stage < num_stages; ++stage) {
            const auto& spec = stages[stage];
            if (spec.bits == kExactBits) {
                continue;
            }

            if (layouts[stage].uses_shared_binary_codes) {
                stage_sign_factors[stage][absolute_id] =
                        rabitq_utils::compute_vector_factors(
                                shared_binary_rotated.data(),
                                spec.dims,
                                nullptr,
                                METRIC_L2,
                                true);
                continue;
            }

            std::vector<float> rotated(spec.dims);
            apply_rotation(
                    stage_rotations[stage], xi, spec.dims, rotated.data());

            uint8_t* code =
                    stage_codes[stage].data() +
                    size_t(absolute_id) * layouts[stage].code_size;
            std::memset(code, 0, layouts[stage].code_size);
            pack_binary_code(rotated.data(), spec.dims, code);

            stage_sign_factors[stage][absolute_id] =
                    rabitq_utils::compute_vector_factors(
                            rotated.data(), spec.dims, nullptr, METRIC_L2, true);

            if (spec.bits > kBinaryBits) {
                uint8_t* ex_code = code + binary_code_size(spec.dims);
                ExtraBitsFactors ex_factors;
                rabitq_multibit::quantize_ex_bits(
                        rotated.data(),
                        spec.dims,
                        spec.bits,
                        ex_code,
                        ex_factors,
                        METRIC_L2,
                        nullptr);
                stage_extra_factors[stage][absolute_id] = ex_factors;
            }
        }
    }

    nstored = new_total;
}

void RefinementCascade::permute_entries(idx_t ntotal_in, const idx_t* perm) {
    const size_t ntotal_size = size_t(ntotal_in);
    const size_t num_stages = stages.size();

    if (shared_binary_max_stage >= 0) {
        std::vector<uint8_t> reordered(shared_binary_codes.size());
        for (size_t i = 0; i < ntotal_size; ++i) {
            std::memcpy(
                    reordered.data() + i * shared_binary_code_size,
                    shared_binary_codes.data() +
                            size_t(perm[i]) * shared_binary_code_size,
                    shared_binary_code_size);
        }
        shared_binary_codes.swap(reordered);
    }

    for (size_t stage = 0; stage < num_stages; ++stage) {
        if (!stage_codes[stage].empty()) {
            std::vector<uint8_t> reordered(stage_codes[stage].size());
            const size_t code_size = layouts[stage].code_size;
            for (size_t i = 0; i < ntotal_size; ++i) {
                std::memcpy(
                        reordered.data() + i * code_size,
                        stage_codes[stage].data() + size_t(perm[i]) * code_size,
                        code_size);
            }
            stage_codes[stage].swap(reordered);
        }

        if (!stage_sign_factors[stage].empty()) {
            std::vector<SignBitFactorsWithError> reordered(ntotal_size);
            for (size_t i = 0; i < ntotal_size; ++i) {
                reordered[i] = stage_sign_factors[stage][perm[i]];
            }
            stage_sign_factors[stage].swap(reordered);
        }

        if (!stage_extra_factors[stage].empty()) {
            std::vector<ExtraBitsFactors> reordered(ntotal_size);
            for (size_t i = 0; i < ntotal_size; ++i) {
                reordered[i] = stage_extra_factors[stage][perm[i]];
            }
            stage_extra_factors[stage].swap(reordered);
        }
    }

    if (!tail_norms.empty()) {
        std::vector<float> reordered(tail_norms.size());
        for (size_t i = 0; i < ntotal_size; ++i) {
            for (size_t stage = 0; stage < num_stages; ++stage) {
                reordered[i * num_stages + stage] =
                        tail_norms[size_t(perm[i]) * num_stages + stage];
            }
        }
        tail_norms.swap(reordered);
    }
}

TwoDRCQueryState RefinementCascade::make_query_state(const float* q) const {
    TwoDRCQueryState state;
    const size_t num_stages = stages.size();
    state.query_factors.resize(num_stages);
    state.tail_norms.resize(num_stages);

    std::vector<float> shared_binary_rotated;
    if (shared_binary_max_stage >= 0) {
        const int dims = stages[shared_binary_max_stage].dims;
        shared_binary_rotated.resize(dims);
        apply_rotation(
                stage_rotations[shared_binary_max_stage],
                q,
                dims,
                shared_binary_rotated.data());
    }

    for (size_t stage = 0; stage < num_stages; ++stage) {
        state.tail_norms[stage] = compute_tail_norm(q, stages[stage].dims, d);
        if (stages[stage].bits == kExactBits) {
            continue;
        }

        if (layouts[stage].uses_shared_binary_codes) {
            state.query_factors[stage] = make_query_factors_for_stage(
                    shared_binary_rotated.data(),
                    stages[stage].dims,
                    stages[stage].bits);
            state.query_factors[stage].rotated_q.resize(stages[stage].dims);
            std::copy(
                    shared_binary_rotated.begin(),
                    shared_binary_rotated.begin() + stages[stage].dims,
                    state.query_factors[stage].rotated_q.begin());
        } else {
            std::vector<float> rotated(stages[stage].dims);
            apply_rotation(
                    stage_rotations[stage],
                    q,
                    stages[stage].dims,
                    rotated.data());
            state.query_factors[stage] = make_query_factors_for_stage(
                    rotated.data(), stages[stage].dims, stages[stage].bits);
        }
    }

    return state;
}

TwoDRCBound RefinementCascade::compute_bound(
        const TwoDRCQueryState& qstate,
        idx_t id,
        int stage_index,
        float confidence_scale,
        DistanceComputer* exact_qdis) const {
    FAISS_THROW_IF_NOT(stage_index >= 0 && stage_index < int(stages.size()));
    FAISS_THROW_IF_NOT(id >= 0 && id < nstored);

    const auto& stage = stages[stage_index];
    if (stage.bits == kExactBits) {
        FAISS_THROW_IF_NOT_MSG(
                exact_qdis != nullptr, "2DRC exact stage requires a distance computer");
        const float exact_distance = (*exact_qdis)(id);
        return {exact_distance, exact_distance, exact_distance, true};
    }

    const uint8_t* code = nullptr;
    if (layouts[stage_index].uses_shared_binary_codes) {
        // shared_binary_codes stores the longest 1-bit stage. Smaller shared
        // stages read only their own prefix because compute_1bit_prefix_distance
        // stops at stage.dims.
        code = shared_binary_codes.data() + size_t(id) * shared_binary_code_size;
    } else {
        code = stage_codes[stage_index].data() +
                size_t(id) * layouts[stage_index].code_size;
    }

    const auto& query_factors = qstate.query_factors[stage_index];
    const auto& sign_factors = stage_sign_factors[stage_index][id];

    float prefix_center = 0.0f;
    if (stage.bits == kBinaryBits) {
        prefix_center = compute_1bit_prefix_distance(
                code, sign_factors, query_factors, stage.dims);
    } else {
        const uint8_t* ex_code = code + binary_code_size(stage.dims);
        prefix_center = rabitq_utils::compute_full_multibit_distance(
                code,
                ex_code,
                stage_extra_factors[stage_index][id],
                query_factors.rotated_q.data(),
                query_factors.qr_to_c_L2sqr,
                stage.dims,
                stage.bits - 1,
                METRIC_L2);
    }

    const float prefix_radius = compute_prefix_error_radius(
            sign_factors,
            query_factors,
            stage.bits,
            stage.dims,
            d,
            confidence_scale);
    const float tail_q = qstate.tail_norms[stage_index];
    const float tail_v = tail_norms[size_t(id) * stages.size() + stage_index];
    const float tail_lower = tail_q - tail_v;
    const float tail_upper = tail_q + tail_v;

    TwoDRCBound bound;
    // Theorem 1: combine the calibrated prefix interval with the exact
    // Cauchy-Schwarz tail interval. The non-negativity clamp keeps the prefix
    // contribution a valid squared-distance bound even when the estimator
    // center is slightly negative.
    const float prefix_lower = std::max(0.0f, prefix_center - prefix_radius);
    const float prefix_upper =
            std::max(prefix_lower, prefix_center + prefix_radius);
    bound.lower = prefix_lower + tail_lower * tail_lower;
    bound.upper = prefix_upper + tail_upper * tail_upper;
    return bound;
}

size_t RefinementCascade::codes_size_bytes() const {
    size_t total = shared_binary_codes.size();
    for (const auto& codes : stage_codes) {
        total += codes.size();
    }
    return total;
}

size_t RefinementCascade::scalar_size_bytes() const {
    size_t total = tail_norms.size() * sizeof(float);
    for (const auto& sign_factors : stage_sign_factors) {
        total += sign_factors.size() * sizeof(SignBitFactorsWithError);
    }
    for (const auto& extra_factors : stage_extra_factors) {
        total += extra_factors.size() * sizeof(ExtraBitsFactors);
    }
    return total;
}

} // namespace faiss
