#pragma once
// Which experts are in VRAM when not all fit, and which are also in RAM. Host bookkeeping only, no HIP.
//
// An expert is in a slot (VRAM), in a record (pinned RAM), or in both. A token that needs one without a slot takes the slot of
// an expert that was used little: the GPU does that alone, so such a slot can only be offered if its expert has a record. The
// records beyond those of the experts outside VRAM are for that. With few of them, RAM holds little more than what is missing
// in VRAM, but experts that leave have to be copied over PCIe first. The more there are, the fewer such copies.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace rdna4::runtime {
class ExpertResidency {
public:
    static constexpr int kNone = -1;
    static constexpr int kMemory = 64; // Tokens. Longer, and it follows a new topic too slowly.
    static constexpr int kSpares = 64;      // Slots on offer in one step. They should be enough for its misses.
    static constexpr int kMostSpares = 192; // With more records than necessary.
    // Records an engine needs: the experts without a slot, and copies of those that leave next.
    static constexpr int records_for(int experts, int slots, int spares = kSpares) { return std::min(experts, experts - slots + 2 * spares); }
    // More than this is of little use: when few experts are missing, few move.
    static constexpr int most_records_for(int experts, int slots, int spares = kSpares) {
        return std::min(experts, 3 * (experts - slots) + 2 * spares);
    }
    static constexpr int spares_for(int experts, int slots, int records, int least = kSpares) {
        return std::clamp(records - (experts - slots), least, 3 * least);
    }
    struct Copy {
        int expert, slot, record;
    };

    ExpertResidency() = default;
    ExpertResidency(int experts, int slots, int records)
        : slot_(std::size_t(experts), kNone), record_(std::size_t(experts), kNone), use_(std::size_t(experts)),
          in_slot_(std::size_t(slots), kNone), in_record_(std::size_t(records), kNone) {
        if (slots <= 0 || slots > experts || records < experts - slots) throw std::invalid_argument("experts need a place");
    }

    int experts() const { return int(slot_.size()); }
    int slots() const { return int(in_slot_.size()); }
    int records() const { return int(in_record_.size()); }
    int slot(int expert) const { return slot_[std::size_t(expert)]; }
    int record(int expert) const { return record_[std::size_t(expert)]; }
    int holder(int slot) const { return in_slot_[std::size_t(slot)]; }
    float unit() const { return unit_; } // One use now.
    float use(int expert) const { return use_[std::size_t(expert)]; }

    // Whoever had the slot or record is out of it.
    void put(int expert, int slot) { set(slot_, in_slot_, expert, slot); }
    void store(int expert, int record) { set(record_, in_record_, expert, record); }
    void vacate(int slot) {
        int& held = in_slot_[std::size_t(slot)];
        if (held != kNone) slot_[std::size_t(held)] = kNone;
        held = kNone;
    }

    // Uses count less the longer ago they were.
    void next_token(float rows = 1) { unit_ *= 1 + rows / kMemory; if (unit_ > 1e18f) rescale(); }
    void used(int expert, float times = 1) { use_[std::size_t(expert)] += times * unit_; }

    // The n least used slots, coldest first. Of equals those whose expert has a record.
    std::vector<int> coldest(int n) const {
        std::vector<int> order;
        order.reserve(in_slot_.size());
        for (int s = 0; s < slots(); ++s) if (holder(s) != kNone) order.push_back(s);
        n = std::min(n, int(order.size()));
        std::partial_sort(order.begin(), order.begin() + n, order.end(), [&](int a, int b) {
            const int x = holder(a), y = holder(b);
            if (use(x) != use(y)) return use(x) < use(y);
            const bool p = record(x) == kNone, q = record(y) == kNone;
            return p != q ? p < q : a < b;
        });
        order.resize(std::size_t(n));
        return order;
    }
    // Copies to RAM that `cold` slots still need. They take the records of the most used experts in VRAM outside of `cold`.
    std::vector<Copy> copies(const std::vector<int>& cold, int most) const {
        std::vector<int> need;
        for (const int s : cold) if (int(need.size()) < most && record(holder(s)) == kNone) need.push_back(s);
        if (need.empty()) return {};
        std::vector<char> keep(slot_.size());
        for (const int s : cold) keep[std::size_t(holder(s))] = 1;
        std::vector<int> free;
        for (int r = 0; r < records(); ++r) {
            const int e = in_record_[std::size_t(r)];
            if (e == kNone || (slot(e) != kNone && !keep[std::size_t(e)])) free.push_back(r);
        }
        const auto heat = [&](int r) { const int e = in_record_[std::size_t(r)]; return e == kNone ? 1e38f : use(e); };
        const auto n = std::min(need.size(), free.size());
        std::partial_sort(free.begin(), free.begin() + std::ptrdiff_t(n), free.end(), [&](int a, int b) { return heat(a) > heat(b); });
        std::vector<Copy> out;
        for (std::size_t i = 0; i < n; ++i) out.push_back({holder(need[i]), need[i], free[i]});
        return out;
    }
    // The n most used experts without a slot, best first.
    std::vector<int> wanted(int n) const {
        std::vector<int> out;
        for (int e = 0; e < experts(); ++e) if (slot(e) == kNone) out.push_back(e);
        n = std::min(n, int(out.size()));
        std::partial_sort(out.begin(), out.begin() + n, out.end(), [&](int a, int b) { return use(a) != use(b) ? use(a) > use(b) : a < b; });
        out.resize(std::size_t(n));
        return out;
    }

private:
    static void set(std::vector<int>& of, std::vector<int>& held, int expert, int place) {
        int& before = held[std::size_t(place)];
        if (before != kNone && of[std::size_t(before)] == place) of[std::size_t(before)] = kNone;
        int& mine = of[std::size_t(expert)];
        if (mine != kNone) held[std::size_t(mine)] = kNone;
        mine = place;
        before = expert;
    }
    void rescale() {
        for (float& u : use_) u /= unit_;
        unit_ = 1;
    }
    std::vector<int> slot_, record_;
    std::vector<float> use_;
    std::vector<int> in_slot_, in_record_;
    float unit_ = 1;
};
} // namespace rdna4::runtime
