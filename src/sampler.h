#ifndef LLM_SAMPLER_H
#define LLM_SAMPLER_H

// Token sampling strategies: greedy, temperature, top-k, top-p (nucleus).

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <unordered_set>
#include <vector>

struct SamplerConfig {
    float temperature = 0.8f;
    int top_k = 40;
    float top_p = 0.9f;
    float repeat_penalty = 1.2f;  // Increased from 1.1 for small models
    int no_repeat_ngram_size = 3; // Prevent repeating n-grams (critical for small models)
    uint64_t seed = 0;  // 0 = random seed
};

class Sampler {
public:
    SamplerConfig config;
    std::mt19937 rng;

    explicit Sampler(const SamplerConfig& cfg) : config(cfg) {
        if (config.seed == 0) {
            std::random_device rd;
            rng.seed(rd());
        } else {
            rng.seed(static_cast<unsigned>(config.seed));
        }
    }

    // Sample a token from logits array of size vocab_size
    int sample(const float* logits, int vocab_size,
               const std::vector<int>& recent_tokens = {},
               const std::vector<int>& all_generated_tokens = {}) {
        // Copy logits
        std::vector<float> probs(logits, logits + vocab_size);

        // Apply repetition penalty (token-level)
        if (config.repeat_penalty != 1.0f && !recent_tokens.empty()) {
            for (int tok : recent_tokens) {
                if (tok >= 0 && tok < vocab_size) {
                    if (probs[tok] > 0) {
                        probs[tok] /= config.repeat_penalty;
                    } else {
                        probs[tok] *= config.repeat_penalty;
                    }
                }
            }
        }

        // Apply no-repeat-ngram penalty (block complete n-grams from repeating)
        if (config.no_repeat_ngram_size > 0 && all_generated_tokens.size() >= static_cast<size_t>(config.no_repeat_ngram_size - 1)) {
            // Build the current (n-1)-gram context
            int n = config.no_repeat_ngram_size;
            size_t ctx_start = all_generated_tokens.size() - (n - 1);
            
            // Find all tokens that would complete a repeated n-gram
            for (size_t i = 0; i <= all_generated_tokens.size() - static_cast<size_t>(n - 1); i++) {
                bool match = true;
                for (int j = 0; j < n - 1; j++) {
                    if (all_generated_tokens[ctx_start + j] != all_generated_tokens[i + j]) {
                        match = false;
                        break;
                    }
                }
                if (match && i + n - 1 < all_generated_tokens.size()) {
                    // This token would complete a repeated n-gram, suppress it
                    int forbidden_token = all_generated_tokens[i + n - 1];
                    if (forbidden_token >= 0 && forbidden_token < vocab_size) {
                        probs[forbidden_token] = -std::numeric_limits<float>::infinity();
                    }
                }
            }
        }

        // Greedy if temperature <= 0
        if (config.temperature <= 0.0f) {
            return static_cast<int>(
                std::max_element(probs.begin(), probs.end()) - probs.begin());
        }

        // Apply temperature
        for (int i = 0; i < vocab_size; i++) {
            probs[i] /= config.temperature;
        }

        // Create sorted index for top-k / top-p
        struct TokenProb {
            int id;
            float logit;
        };
        std::vector<TokenProb> candidates(vocab_size);
        for (int i = 0; i < vocab_size; i++) {
            candidates[i] = {i, probs[i]};
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const TokenProb& a, const TokenProb& b) {
                      return a.logit > b.logit;
                  });

        // Top-K filtering
        int k = config.top_k > 0 ? std::min(config.top_k, vocab_size) : vocab_size;
        candidates.resize(k);

        // Softmax over remaining candidates
        float max_logit = candidates[0].logit;
        float sum = 0.0f;
        for (auto& c : candidates) {
            c.logit = expf(c.logit - max_logit);
            sum += c.logit;
        }
        for (auto& c : candidates) {
            c.logit /= sum;
        }

        // Top-P (nucleus) filtering
        if (config.top_p < 1.0f) {
            float cumsum = 0.0f;
            int cutoff = static_cast<int>(candidates.size());
            for (int i = 0; i < static_cast<int>(candidates.size()); i++) {
                cumsum += candidates[i].logit;
                if (cumsum >= config.top_p) {
                    cutoff = i + 1;
                    break;
                }
            }
            candidates.resize(cutoff);

            // Renormalize
            sum = 0.0f;
            for (auto& c : candidates) sum += c.logit;
            for (auto& c : candidates) c.logit /= sum;
        }

        // Sample from distribution
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float r = dist(rng);
        float cumsum = 0.0f;
        for (const auto& c : candidates) {
            cumsum += c.logit;
            if (r <= cumsum) {
                return c.id;
            }
        }
        return candidates.back().id;
    }

    // Sample from a reduced candidate set (token ids + raw logits) as
    // produced by the GPU top-k pass. Mirrors sample() semantics exactly:
    // penalties only demote scores, so a generous raw-logit superset contains
    // the true post-penalty top-k and results are equivalent.
    int sample_candidates(std::vector<int>& ids, std::vector<float>& logits,
                          const std::vector<int>& recent_tokens,
                          const std::vector<int>& all_generated_tokens) {
        const int n = static_cast<int>(ids.size());
        if (n == 0) return -1;

        // Repetition penalty on candidates present in the recent window
        if (config.repeat_penalty != 1.0f && !recent_tokens.empty()) {
            std::unordered_set<int> recent(recent_tokens.begin(), recent_tokens.end());
            for (int i = 0; i < n; i++) {
                if (recent.count(ids[i])) {
                    if (logits[i] > 0) logits[i] /= config.repeat_penalty;
                    else logits[i] *= config.repeat_penalty;
                }
            }
        }

        // No-repeat n-gram: forbid tokens that would complete a seen n-gram
        if (config.no_repeat_ngram_size > 0 &&
            all_generated_tokens.size() >= static_cast<size_t>(config.no_repeat_ngram_size - 1)) {
            const int ng = config.no_repeat_ngram_size;
            const size_t sz = all_generated_tokens.size();
            const size_t ctx_start = sz - static_cast<size_t>(ng - 1);
            std::unordered_set<int> forbidden;
            for (size_t i = 0; i + static_cast<size_t>(ng - 1) <= sz; i++) {
                bool match = true;
                for (int j = 0; j < ng - 1; j++) {
                    if (all_generated_tokens[ctx_start + j] != all_generated_tokens[i + j]) {
                        match = false;
                        break;
                    }
                }
                if (match && i + static_cast<size_t>(ng - 1) < sz)
                    forbidden.insert(all_generated_tokens[i + ng - 1]);
            }
            for (int i = 0; i < n; i++)
                if (forbidden.count(ids[i]))
                    logits[i] = -std::numeric_limits<float>::infinity();
        }

        // Greedy
        if (config.temperature <= 0.0f) {
            int best = 0;
            for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
            return ids[best];
        }

        // Temperature (order-preserving)
        for (int i = 0; i < n; i++) logits[i] /= config.temperature;

        // Sort candidates desc, top-k truncate
        std::vector<int> order(n);
        for (int i = 0; i < n; i++) order[i] = i;
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return logits[a] > logits[b]; });
        int k = config.top_k > 0 ? std::min(config.top_k, n) : n;
        order.resize(k);

        // Softmax over remaining
        const float mx = logits[order[0]];
        float sum = 0.0f;
        std::vector<float> p(k);
        for (int i = 0; i < k; i++) { p[i] = std::exp(logits[order[i]] - mx); sum += p[i]; }
        for (int i = 0; i < k; i++) p[i] /= sum;

        // Top-p nucleus cut + renormalize
        if (config.top_p < 1.0f) {
            float cum = 0.0f; int cutoff = k;
            for (int i = 0; i < k; i++) { cum += p[i]; if (cum >= config.top_p) { cutoff = i + 1; break; } }
            k = cutoff;
            sum = 0.0f;
            for (int i = 0; i < k; i++) sum += p[i];
            for (int i = 0; i < k; i++) p[i] /= sum;
        }

        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float r = dist(rng);
        float cumsum = 0.0f;
        for (int i = 0; i < k; i++) {
            cumsum += p[i];
            if (r <= cumsum) return ids[order[i]];
        }
        return ids[order[k - 1]];
    }
};

#endif // LLM_SAMPLER_H
