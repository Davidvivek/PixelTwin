#pragma once

/**
 * bruteforce_index.hpp — C++17 linear Hamming scan index.
 *
 * Drop-in accelerated counterpart to Python BruteForceIndex, supporting
 * exact k-NN queries with distance thresholding and lexicographic tie-breaking.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hamming.hpp"

namespace pixeltwin {

class BruteForceIndexCpp {
public:
    BruteForceIndexCpp() = default;

    std::size_t size() const noexcept {
        return ids_.size();
    }

    void add(std::uint64_t hash_val, const std::string& image_id) {
        hashes_.push_back(hash_val);
        ids_.push_back(image_id);
    }

    void add_batch_raw(
        const std::uint64_t* hashes,
        std::size_t n,
        const std::vector<std::string>& ids
    ) {
        if (n != ids.size()) {
            throw std::invalid_argument(
                "hashes and ids must have the same length"
            );
        }
        if (n == 0) {
            return;
        }
        hashes_.insert(hashes_.end(), hashes, hashes + n);
        ids_.insert(ids_.end(), ids.begin(), ids.end());
    }

    std::vector<std::pair<std::string, int>> query(
        std::uint64_t query_hash,
        int k = 10,
        int threshold = 10
    ) const {
        if (hashes_.empty() || k <= 0) {
            return {};
        }

        // Store (distance, index) to avoid copying strings during sorting.
        std::vector<std::pair<int, std::size_t>> matches;
        const std::size_t n = hashes_.size();
        for (std::size_t i = 0; i < n; ++i) {
            const int dist = hamming_distance(hashes_[i], query_hash);
            if (dist <= threshold) {
                matches.emplace_back(dist, i);
            }
        }

        if (matches.empty()) {
            return {};
        }

        const auto cmp = [this](
            const std::pair<int, std::size_t>& a,
            const std::pair<int, std::size_t>& b
        ) {
            if (a.first != b.first) {
                return a.first < b.first;
            }
            return ids_[a.second] < ids_[b.second];
        };

        const std::size_t limit = std::min(
            static_cast<std::size_t>(k), matches.size()
        );
        if (limit < matches.size()) {
            std::partial_sort(matches.begin(), matches.begin() + limit, matches.end(), cmp);
        } else {
            std::sort(matches.begin(), matches.end(), cmp);
        }

        std::vector<std::pair<std::string, int>> result;
        result.reserve(limit);
        for (std::size_t i = 0; i < limit; ++i) {
            result.emplace_back(ids_[matches[i].second], matches[i].first);
        }
        return result;
    }

    void clear() noexcept {
        hashes_.clear();
        ids_.clear();
    }

    const std::vector<std::uint64_t>& hashes() const noexcept {
        return hashes_;
    }

    const std::vector<std::string>& ids() const noexcept {
        return ids_;
    }

private:
    std::vector<std::uint64_t> hashes_;
    std::vector<std::string> ids_;
};

}  // namespace pixeltwin
