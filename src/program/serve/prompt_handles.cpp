// src/program/serve/prompt_handles.cpp - prompts held by handle, and what the idle slots hold of them (the slots).
#include "prefix_anchor.hpp"
#include "state.hpp"

namespace basalt::program::serve {

const std::vector<int32_t>* Runtime::idle_ids(int b) const {
    if (b < 0 || (size_t) b >= bs.size() || bs[(size_t) b].active) return nullptr;
    // slot 0 beside a solo session holds that session's conversation in place
    if (b == 0 && slot0_solo() && live_ok && !live.empty()) return &live;
    return bs[(size_t) b].cached && !bs[(size_t) b].ids.empty() ? &bs[(size_t) b].ids : nullptr;
}

std::vector<Runtime::SlotMeet> Runtime::slot_meets(const std::vector<int32_t>& prompt, bool media) const {
    std::vector<SlotMeet> out(bs.size());
    const auto bytes = [this](int32_t id) { return token_bytes(id); };
    const bool respell = !media && text_tokenizer_note.empty();
    for (size_t b = 0; b < bs.size(); ++b) {
        const std::vector<int32_t>* h = idle_ids((int) b);
        if (h == nullptr) continue;
        out[b].held = (int64_t) h->size();
        const int64_t n = (int64_t) prompt.size();
        const int64_t shared = shared_start(prompt.data(), n, h->data(), (int64_t) h->size());
        int64_t match = slot_cover(prompt.data(), n, h->data(), (int64_t) h->size(), shared, respell, bytes);
        const auto& cks = b == 0 && slot0_solo() && live_ok && !live.empty() ? checks : bs[b].checks;
        int64_t matched_ck = 0;
        for (const ConvCheckpoint& c : cks) {
            const int64_t cl = (int64_t) c.ids.size();
            if (cl <= match) continue;
            const bool exact = cl < n && cl <= shared &&
                               basalt::core::conversation_ids_equal(c.ids.data(), c.ids.size(), prompt.data());
            const bool respelled = !exact && respell && c.imgs.empty() &&
                                   meet_held(prompt.data(), n, c.ids.data(), cl, true, bytes).held == cl;
            if (exact || respelled) {
                match = cl;
                matched_ck = cl;
            }
        }
        const int64_t turn_at = matched_ck > 0 ? matched_ck : match;
        out[b].match = n > 0 ? std::min(match, n - 1) : 0;
        out[b].turn = !media && turn_at > 0 && turn_at < out[b].held &&
                      (basalt::core::conversation_keeps_latest_turn(cks, turn_at) ||
                       basalt::core::conversation_keeps_anchor(cks, turn_at));
    }
    return out;
}

uint64_t Runtime::hold_prompt(HeldPrompt&& p) {
    std::lock_guard<std::mutex> lk(gent_mu);
    const uint64_t handle = ++gent_seq;
    while (prompts.size() >= prompts_cap()) prompts.erase(prompts.begin());   // a request that never freed its prompt
    prompts[handle] = std::move(p);
    return handle;
}

void Runtime::take_prompt_ids(const std::string& cmd) {
    HeldPrompt p;
    const char* at = cmd.c_str() + 7;
    while (*at == ' ') ++at;
    if (std::strncmp(at, "img", 3) == 0) {
        p.media = true;
        at += 3;
    }
    std::vector<int64_t> v;
    std::string pe;
    if (!cli::parse_i64_list(at, v, pe)) {
        std::printf("PROMPT ERR bad request: %s\n", pe.c_str());
        std::fflush(stdout);
        return;
    }
    p.ids.assign(v.begin(), v.end());
    const size_t n = p.ids.size();
    const uint64_t handle = hold_prompt(std::move(p));
    std::printf("PROMPT %llu %zu\n", (unsigned long long) handle, n);
    std::fflush(stdout);
}

void Runtime::prompt_command(const std::string& cmd) {
    const uint64_t handle = std::strtoull(cmd.c_str() + 6, nullptr, 10);
    if (cmd.rfind("PFREE ", 0) == 0) {
        std::lock_guard<std::mutex> lk(gent_mu);
        const auto it = prompts.find(handle);
        // A read that gave way waits in its slot for the request holding `partial_owner`. Once that prompt is freed the
        // request has gone, unless it holds the same prompt again under a new handle (after a wait for KV room) and
        // the read waits for that one. Else the part read stays as the slot's idle conversation, for the pool to take.
        for (BSlot& sl : bs) {
            if (!sl.partial || sl.partial_owner == 0 || sl.partial_owner != handle) continue;
            auto again = prompts.end();
            if (it != prompts.end())
                again = std::find_if(prompts.begin(), prompts.end(), [&](const auto& p) {
                    return p.first != handle && p.second.media == it->second.media && p.second.ids == it->second.ids;
                });
            if (again != prompts.end()) sl.partial_owner = again->first;
            else sl.end_partial();
        }
        if (it != prompts.end()) prompts.erase(it);
        return;
    }
    HeldPrompt p;
    {
        std::lock_guard<std::mutex> lk(gent_mu);
        const auto it = prompts.find(handle);
        if (it == prompts.end()) {
            std::printf("ERR the held prompt is gone\n");
            std::fflush(stdout);
            return;
        }
        p = it->second;
    }
    std::string reply = "PMATCH " + std::to_string((unsigned long long) handle);
    for (const SlotMeet& m : slot_meets(p.ids, p.media))
        reply += " " + std::to_string((long long) m.match) + ":" + std::to_string((long long) m.held) +
                 (m.turn ? ":turn" : "");
    std::printf("%s\n", reply.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::program::serve
