#pragma once

/**
 * lsh_index.hpp — C++17 banded / bit-sampled LSH index over 64-bit hashes.
 *
 * Drop-in accelerated counterpart to Python LSHIndex.  Uses epoch-stamped
 * O(1) candidate deduplication and hardware popcount scoring.
 */

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hamming.hpp"

namespace pixeltwin {

class LSHIndexCpp {
public:
    explicit LSHIndexCpp(
        int num_bands = 8,
        int bits_per_band = 8,
        std::optional<std::uint64_t> seed = std::nullopt
    )
        : num_bands_(num_bands),
          bits_per_band_(bits_per_band),
          seed_(seed) {
        if (num_bands_ < 1) {
            throw std::invalid_argument("num_bands must be >= 1");
        }
        if (bits_per_band_ < 1 || bits_per_band_ > 64) {
            throw std::invalid_argument("bits_per_band must be in [1, 64]");
        }
        if (!seed_.has_value() && num_bands_ * bits_per_band_ > 64) {
            throw std::invalid_argument(
                "Contiguous bands require num_bands * bits_per_band <= 64; "
                "pass an integer seed to enable random bit-sampling."
            );
        }

        bit_mask_ = (bits_per_band_ == 64)
            ? ~std::uint64_t{0}
            : ((std::uint64_t{1} << bits_per_band_) - std::uint64_t{1});

        tables_.resize(static_cast<std::size_t>(num_bands_));

        if (seed_.has_value()) {
            std::mt19937_64 rng(*seed_);
            std::vector<int> all_bits(64);
            std::iota(all_bits.begin(), all_bits.end(), 0);

            band_positions_.reserve(static_cast<std::size_t>(num_bands_));
            for (int b = 0; b < num_bands_; ++b) {
                std::vector<int> pool = all_bits;
                std::shuffle(pool.begin(), pool.end(), rng);
                pool.resize(static_cast<std::size_t>(bits_per_band_));
                std::sort(pool.begin(), pool.end());
                band_positions_.push_back(std::move(pool));
            }
        }
    }

    int num_bands() const noexcept { return num_bands_; }
    int bits_per_band() const noexcept { return bits_per_band_; }
    std::optional<std::uint64_t> seed() const noexcept { return seed_; }
    std::size_t last_candidate_count() const noexcept { return last_candidate_count_; }
    std::size_t size() const noexcept { return ids_.size(); }

    std::optional<std::int64_t> build_time_ns() const noexcept {
        return build_time_ns_;
    }

    const std::vector<std::uint64_t>& hashes() const noexcept { return hashes_; }
    const std::vector<std::string>& ids() const noexcept { return ids_; }

    void add(std::uint64_t hash_val, const std::string& image_id) {
        hashes_.push_back(hash_val);
        ids_.push_back(image_id);
        dirty_ = true;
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
        dirty_ = true;
    }

    void build() {
        const auto t0 = std::chrono::steady_clock::now();

        tables_.assign(static_cast<std::size_t>(num_bands_), {});
        const std::size_t n = hashes_.size();

        if (n > 0) {
            for (int b = 0; b < num_bands_; ++b) {
                auto& table = tables_[static_cast<std::size_t>(b)];
                table.reserve(n);
                for (std::size_t i = 0; i < n; ++i) {
                    const std::uint64_t key = extract_key(hashes_[i], b);
                    table[key].push_back(i);
                }
            }
        }

        visited_epoch_.assign(n, 0);
        current_epoch_ = 0;
        dirty_ = false;

        const auto t1 = std::chrono::steady_clock::now();
        build_time_ns_ = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
    }

    std::vector<std::pair<std::string, int>> query(
        std::uint64_t query_hash,
        int k = 10,
        int threshold = 10
    ) {
        if (hashes_.empty() || k <= 0) {
            last_candidate_count_ = 0;
            return {};
        }

        if (dirty_) {
            build();
        }

        ++current_epoch_;
        if (current_epoch_ == 0) {
            std::fill(visited_epoch_.begin(), visited_epoch_.end(), 0);
            current_epoch_ = 1;
        }

        std::size_t cand_count = 0;
        std::vector<std::pair<int, std::size_t>> matches;

        for (int b = 0; b < num_bands_; ++b) {
            const std::uint64_t key = extract_key(query_hash, b);
            const auto& table = tables_[static_cast<std::size_t>(b)];
            const auto it = table.find(key);
            if (it == table.end()) {
                continue;
            }
            for (const std::size_t entry_idx : it->second) {
                if (visited_epoch_[entry_idx] == current_epoch_) {
                    continue;
                }
                visited_epoch_[entry_idx] = current_epoch_;
                ++cand_count;

                const int dist = hamming_distance(hashes_[entry_idx], query_hash);
                if (dist <= threshold) {
                    matches.emplace_back(dist, entry_idx);
                }
            }
        }

        last_candidate_count_ = cand_count;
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
        tables_.assign(static_cast<std::size_t>(num_bands_), {});
        visited_epoch_.clear();
        current_epoch_ = 0;
        dirty_ = false;
        build_time_ns_.reset();
        last_candidate_count_ = 0;
    }

private:
    std::uint64_t extract_key(std::uint64_t hash_val, int band_idx) const noexcept {
        if (!seed_.has_value()) {
            const int shift = band_idx * bits_per_band_;
            return (shift >= 64) ? std::uint64_t{0} : ((hash_val >> shift) & bit_mask_);
        }
        const auto& positions = band_positions_[static_cast<std::size_t>(band_idx)];
        std::uint64_t key = 0;
        for (std::size_t out_bit = 0; out_bit < positions.size(); ++out_bit) {
            if ((hash_val >> positions[out_bit]) & std::uint64_t{1}) {
                key |= (std::uint64_t{1} << out_bit);
            }
        }
        return key;
    }

    int num_bands_;
    int bits_per_band_;
    std::optional<std::uint64_t> seed_;
    std::uint64_t bit_mask_{0};
    std::vector<std::vector<int>> band_positions_;

    std::vector<std::uint64_t> hashes_;
    std::vector<std::string> ids_;
    std::vector<std::unordered_map<std::uint64_t, std::vector<std::size_t>>> tables_;
    std::vector<std::uint32_t> visited_epoch_;
    std::uint32_t current_epoch_{0};
    bool dirty_{false};
    std::optional<std::int64_t> build_time_ns_;
    std::size_t last_candidate_count_{0};
};

}  // namespace pixeltwin
