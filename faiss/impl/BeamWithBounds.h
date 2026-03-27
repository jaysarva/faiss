#pragma once

#include <queue>
#include <vector>

#include <faiss/Index.h>

namespace faiss {

struct BeamWithBounds {
    struct Entry {
        idx_t id = -1;
        float lower_bound = 0.0f;
        float upper_bound = 0.0f;
        int stage = 0;
        uint32_t version = 0;
        bool confirmed = false;
        bool expanded = false;
        bool pruned = false;
    };

    size_t add_entry(
            idx_t id,
            float lower_bound,
            float upper_bound,
            int stage,
            bool confirmed,
            bool expanded);

    Entry& get(size_t handle);
    const Entry& get(size_t handle) const;

    void requeue(size_t handle);
    void mark_pruned(size_t handle);

    bool pop_next(size_t* handle);
    bool empty();
    float peek_lower_bound();

   private:
    struct HeapItem {
        float lower_bound = 0.0f;
        float upper_bound = 0.0f;
        size_t handle = 0;
        uint32_t version = 0;
    };

    struct HeapCompare {
        bool operator()(const HeapItem& lhs, const HeapItem& rhs) const {
            if (lhs.lower_bound != rhs.lower_bound) {
                return lhs.lower_bound > rhs.lower_bound;
            }
            if (lhs.upper_bound != rhs.upper_bound) {
                return lhs.upper_bound > rhs.upper_bound;
            }
            return lhs.handle > rhs.handle;
        }
    };

    void discard_stale();

    std::priority_queue<HeapItem, std::vector<HeapItem>, HeapCompare> heap_;
    std::vector<Entry> entries_;
};

} // namespace faiss
