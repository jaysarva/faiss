#include <faiss/impl/BeamWithBounds.h>

#include <faiss/impl/FaissAssert.h>

namespace faiss {

size_t BeamWithBounds::add_entry(
        idx_t id,
        float lower_bound,
        float upper_bound,
        int stage,
        bool confirmed,
        bool expanded) {
    Entry entry;
    entry.id = id;
    entry.lower_bound = lower_bound;
    entry.upper_bound = upper_bound;
    entry.stage = stage;
    entry.confirmed = confirmed;
    entry.expanded = expanded;

    entries_.push_back(entry);
    const size_t handle = entries_.size() - 1;
    heap_.push({lower_bound, upper_bound, handle, entry.version});
    return handle;
}

BeamWithBounds::Entry& BeamWithBounds::get(size_t handle) {
    FAISS_ASSERT(handle < entries_.size());
    return entries_[handle];
}

const BeamWithBounds::Entry& BeamWithBounds::get(size_t handle) const {
    FAISS_ASSERT(handle < entries_.size());
    return entries_[handle];
}

void BeamWithBounds::requeue(size_t handle) {
    Entry& entry = entries_[handle];
    entry.version++;
    heap_.push(
            {entry.lower_bound, entry.upper_bound, handle, entry.version});
}

void BeamWithBounds::mark_pruned(size_t handle) {
    entries_[handle].pruned = true;
}

void BeamWithBounds::discard_stale() {
    while (!heap_.empty()) {
        const HeapItem& item = heap_.top();
        const Entry& entry = entries_[item.handle];
        if (entry.pruned || entry.version != item.version) {
            heap_.pop();
            continue;
        }
        break;
    }
}

bool BeamWithBounds::pop_next(size_t* handle) {
    discard_stale();
    if (heap_.empty()) {
        return false;
    }

    *handle = heap_.top().handle;
    heap_.pop();
    return true;
}

bool BeamWithBounds::empty() {
    discard_stale();
    return heap_.empty();
}

float BeamWithBounds::peek_lower_bound() {
    discard_stale();
    return heap_.empty() ? 0.0f : heap_.top().lower_bound;
}

} // namespace faiss
