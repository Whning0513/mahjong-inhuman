// Fast exact Japanese Riichi Mahjong shanten, waits, ukeire, yaku, and scoring core.
// Compiled to a shared library (_fast_mahjong.so) and called via ctypes from Python.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

namespace {

constexpr int YAOCHUU[13] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};

inline bool is_yaochuu(int t) {
    if (t >= 27) return true;
    int r = t % 9;
    return r == 0 || r == 8;
}

// Compute max taatsu achievable from remaining tiles in a single 9-tile suit.
int dfs_taatsu_suit(int c[9], int idx) {
    while (idx < 9 && c[idx] == 0) ++idx;
    if (idx >= 9) return 0;

    int best = dfs_taatsu_suit(c, idx + 1);  // skip one/all at idx
    // Pair
    if (c[idx] >= 2) {
        c[idx] -= 2;
        best = std::max(best, 1 + dfs_taatsu_suit(c, idx));
        c[idx] += 2;
    }
    // Adjacent (ryanmen/penchan)
    if (idx <= 7 && c[idx] >= 1 && c[idx + 1] >= 1) {
        c[idx] -= 1;
        c[idx + 1] -= 1;
        best = std::max(best, 1 + dfs_taatsu_suit(c, idx));
        c[idx] += 1;
        c[idx + 1] += 1;
    }
    // Kanchan (gap 1)
    if (idx <= 6 && c[idx] >= 1 && c[idx + 2] >= 1) {
        c[idx] -= 1;
        c[idx + 2] -= 1;
        best = std::max(best, 1 + dfs_taatsu_suit(c, idx));
        c[idx] += 1;
        c[idx + 2] += 1;
    }
    return best;
}

// For a single 9-tile suit, compute best_t[m] = max taatsu for m mentsu (m in 0..4), -1 if unreachable.
void dfs_mentsu_suit(int c[9], int idx, int m, int best_t[5]) {
    while (idx < 9 && c[idx] == 0) ++idx;
    if (idx >= 9) {
        int t = dfs_taatsu_suit(c, 0);
        if (t > best_t[m]) best_t[m] = t;
        return;
    }
    // Option 1: Koutsu
    if (c[idx] >= 3) {
        c[idx] -= 3;
        dfs_mentsu_suit(c, idx, m + 1, best_t);
        c[idx] += 3;
    }
    // Option 2: Shuntsu
    if (idx <= 6 && c[idx] >= 1 && c[idx + 1] >= 1 && c[idx + 2] >= 1) {
        c[idx] -= 1;
        c[idx + 1] -= 1;
        c[idx + 2] -= 1;
        dfs_mentsu_suit(c, idx, m + 1, best_t);
        c[idx] += 1;
        c[idx + 1] += 1;
        c[idx + 2] += 1;
    }
    // Option 3: Leave remaining tiles at idx for taatsu
    dfs_mentsu_suit(c, idx + 1, m, best_t);
}

int eval_regular_no_head(const int counts[34], int num_melds, int has_head) {
    int dp[5];
    for (int i = 0; i < 5; ++i) dp[i] = -100;
    if (num_melds > 4) num_melds = 4;
    dp[num_melds] = 0;

    // 3 number suits
    for (int s = 0; s < 3; ++s) {
        int c[9];
        int sum = 0;
        for (int i = 0; i < 9; ++i) {
            c[i] = counts[s * 9 + i];
            sum += c[i];
        }
        if (sum == 0) continue;
        int best_t[5] = {-1, -1, -1, -1, -1};
        dfs_mentsu_suit(c, 0, 0, best_t);

        int ndp[5] = {-100, -100, -100, -100, -100};
        for (int m0 = 0; m0 <= 4; ++m0) {
            if (dp[m0] < 0) continue;
            for (int dm = 0; dm <= 4 - m0; ++dm) {
                if (best_t[dm] < 0) continue;
                int nm = m0 + dm;
                int nt = dp[m0] + best_t[dm];
                if (nt > ndp[nm]) ndp[nm] = nt;
            }
        }
        std::memcpy(dp, ndp, sizeof(dp));
    }

    // Honors (only koutsu or pair)
    int hm = 0, ht = 0;
    for (int i = 27; i < 34; ++i) {
        if (counts[i] >= 3) ++hm;
        else if (counts[i] == 2) ++ht;
    }

    int best_sh = 8;
    for (int m0 = 0; m0 <= 4; ++m0) {
        if (dp[m0] < 0) continue;
        int M = std::min(4, m0 + hm);
        int T = dp[m0] + ht;
        int eff_T = std::min(T, 4 - M);
        int sh = 8 - 2 * M - eff_T - has_head;
        if (sh < best_sh) best_sh = sh;
    }
    return best_sh;
}

int calc_regular_shanten(const int counts_in[34], int num_melds) {
    int counts[34];
    std::memcpy(counts, counts_in, sizeof(counts));
    int best = eval_regular_no_head(counts, num_melds, 0);
    for (int i = 0; i < 34; ++i) {
        if (counts[i] >= 2) {
            counts[i] -= 2;
            int sh = eval_regular_no_head(counts, num_melds, 1);
            if (sh < best) best = sh;
            counts[i] += 2;
        }
    }
    return best;
}

int calc_chiitoi_shanten(const int counts[34]) {
    int pairs = 0, kinds = 0;
    for (int i = 0; i < 34; ++i) {
        if (counts[i] >= 2) ++pairs;
        if (counts[i] >= 1) ++kinds;
    }
    int sh = 6 - pairs + std::max(0, 7 - kinds);
    return sh;
}

int calc_kokushi_shanten(const int counts[34]) {
    int uniq = 0, has_pair = 0;
    for (int i = 0; i < 13; ++i) {
        int c = counts[YAOCHUU[i]];
        if (c >= 1) ++uniq;
        if (c >= 2) has_pair = 1;
    }
    return 13 - uniq - has_pair;
}

// Check if remaining tiles can form exact mentsu (for agari decomposition).
bool can_form_mentsu_suit(int c[9], int idx) {
    while (idx < 9 && c[idx] == 0) ++idx;
    if (idx >= 9) return true;
    if (c[idx] >= 3) {
        c[idx] -= 3;
        if (can_form_mentsu_suit(c, idx)) { c[idx] += 3; return true; }
        c[idx] += 3;
    }
    if (idx <= 6 && c[idx] >= 1 && c[idx + 1] >= 1 && c[idx + 2] >= 1) {
        c[idx] -= 1; c[idx + 1] -= 1; c[idx + 2] -= 1;
        if (can_form_mentsu_suit(c, idx)) {
            c[idx] += 1; c[idx + 1] += 1; c[idx + 2] += 1;
            return true;
        }
        c[idx] += 1; c[idx + 1] += 1; c[idx + 2] += 1;
    }
    return false;
}

bool is_regular_agari(const int counts_in[34]) {
    int counts[34];
    std::memcpy(counts, counts_in, sizeof(counts));
    for (int h = 0; h < 34; ++h) {
        if (counts[h] < 2) continue;
        counts[h] -= 2;
        bool ok = true;
        for (int i = 27; i < 34; ++i) {
            if (counts[i] % 3 != 0) { ok = false; break; }
        }
        if (ok) {
            for (int s = 0; s < 3; ++s) {
                int c[9];
                for (int i = 0; i < 9; ++i) c[i] = counts[s * 9 + i];
                if (!can_form_mentsu_suit(c, 0)) { ok = false; break; }
            }
        }
        counts[h] += 2;
        if (ok) return true;
    }
    return false;
}

}  // namespace

extern "C" {

// Compute exact shanten (-1 = agari, 0 = tenpai, 1 = iishanten, ...).
int calc_shanten(const int32_t* counts34, int num_melds) {
    int c[34];
    for (int i = 0; i < 34; ++i) c[i] = static_cast<int>(counts34[i]);
    int sh = calc_regular_shanten(c, num_melds);
    if (num_melds == 0) {
        sh = std::min(sh, calc_chiitoi_shanten(c));
        sh = std::min(sh, calc_kokushi_shanten(c));
    }
    return sh;
}

// Fast check if 14-tile (with melds) hand is agari (shanten == -1).
int is_agari(const int32_t* counts34, int num_melds) {
    int c[34];
    for (int i = 0; i < 34; ++i) c[i] = static_cast<int>(counts34[i]);
    if (is_regular_agari(c)) return 1;
    if (num_melds == 0) {
        if (calc_chiitoi_shanten(c) == -1) return 1;
        if (calc_kokushi_shanten(c) == -1) return 1;
    }
    return 0;
}

// Compute 34-bool wait mask for a 13-tile (concealed = 13 - 3*num_melds) hand.
// Returns number of unique wait tile types (0 if not tenpai).
int get_waits(const int32_t* counts34, int num_melds, int32_t* waits_out) {
    int c[34];
    for (int i = 0; i < 34; ++i) {
        c[i] = static_cast<int>(counts34[i]);
        waits_out[i] = 0;
    }
    int base_sh = calc_shanten(counts34, num_melds);
    if (base_sh != 0) return 0;

    int count = 0;
    for (int t = 0; t < 34; ++t) {
        if (c[t] >= 4) continue;
        c[t] += 1;
        if (is_regular_agari(c) || (num_melds == 0 && (calc_chiitoi_shanten(c) == -1 || calc_kokushi_shanten(c) == -1))) {
            waits_out[t] = 1;
            ++count;
        }
        c[t] -= 1;
    }
    return count;
}

// Evaluate all discards for a 14-tile hand: outputs shanten_out[34] and ukeire_out[34].
// For tiles not in hand (counts34[t] == 0), shanten_out[t] = 99, ukeire_out[t] = 0.
void eval_discards(
    const int32_t* counts34,
    const int32_t* visible34,
    int num_melds,
    int32_t* shanten_out,
    int32_t* ukeire_out
) {
    int32_t c[34];
    for (int i = 0; i < 34; ++i) {
        c[i] = counts34[i];
        shanten_out[i] = 99;
        ukeire_out[i] = 0;
    }
    for (int d = 0; d < 34; ++d) {
        if (c[d] <= 0) continue;
        c[d] -= 1;
        int sh = calc_shanten(c, num_melds);
        shanten_out[d] = sh;
        int uke = 0;
        for (int a = 0; a < 34; ++a) {
            int rem = 4 - visible34[a];
            if (rem <= 0 || c[a] >= 4) continue;
            c[a] += 1;
            int sh2 = calc_shanten(c, num_melds);
            c[a] -= 1;
            if (sh2 < sh) uke += rem;
        }
        ukeire_out[d] = uke;
        c[d] += 1;
    }
}

// Compute Mortal v4 Single-Player (SP) exact required tiles, keep/next shanten discard masks,
// and analytical per-turn (17 turns) tenpai/win probabilities & expected values.
// All outputs are flat arrays sized for direct consumption by the 1012x34 encoder.
void compute_mortal_sp_v4(
    const int32_t* counts34,
    const int32_t* visible34,
    const int32_t* dora_factor34,
    int num_melds,
    int can_discard,
    int tiles_left,
    int is_closed,
    int is_oya,
    int base_aka_dora,
    int32_t* keep_sh_out,      // [34]
    int32_t* next_sh_out,      // [34]
    int32_t* uncond_tp_out,    // [34]
    float* req_keep_out,       // [34 * 34] row=discard_tid, col=required_tid
    float* req_down_out,       // [34 * 34] row=discard_tid, col=required_tid
    float* cur_req_out,        // [34] required tiles for current 13-tile hand (!can_discard)
    int32_t* max_req_tid_out,  // [1] discard tid with max ukeire (not shanten_down)
    float* sp_tenpai_out,      // [17 * 34] row=turn, col=tid (or broadcast if !can_discard)
    float* sp_win_out,         // [17 * 34]
    float* sp_ev_out,          // [17 * 34] (unnormalized EV; caller divides by max_ev)
    float* max_ev_out          // [1]
) {
    constexpr int MAX_TURNS = 17;
    std::memset(keep_sh_out, 0, 34 * sizeof(int32_t));
    std::memset(next_sh_out, 0, 34 * sizeof(int32_t));
    std::memset(uncond_tp_out, 0, 34 * sizeof(int32_t));
    std::memset(req_keep_out, 0, 34 * 34 * sizeof(float));
    std::memset(req_down_out, 0, 34 * 34 * sizeof(float));
    std::memset(cur_req_out, 0, 34 * sizeof(float));
    std::memset(sp_tenpai_out, 0, MAX_TURNS * 34 * sizeof(float));
    std::memset(sp_win_out, 0, MAX_TURNS * 34 * sizeof(float));
    std::memset(sp_ev_out, 0, MAX_TURNS * 34 * sizeof(float));
    *max_req_tid_out = -1;
    *max_ev_out = 0.0f;

    int32_t c[34];
    int total_unseen = 0;
    int unseen[34];
    for (int i = 0; i < 34; ++i) {
        c[i] = counts34[i];
        unseen[i] = std::max(0, 4 - static_cast<int>(visible34[i]));
        total_unseen += unseen[i];
    }
    if (total_unseen < 1) total_unseen = 1;
    int tsumos_left = std::min(MAX_TURNS, std::max(1, (tiles_left + 3) / 4));

    auto est_hand_pts = [&](const int32_t hand[34]) -> float {
        int dora = base_aka_dora;
        for (int i = 0; i < 34; ++i) dora += hand[i] * dora_factor34[i];
        int han = (is_closed ? 2 : 1) + dora;
        float base = 2000.0f;
        if (han <= 1) base = 240.0f;
        else if (han == 2) base = 480.0f;
        else if (han == 3) base = 960.0f;
        else if (han == 4) base = 1920.0f;
        else if (han == 5) base = 2000.0f;
        else if (han <= 7) base = 3000.0f;
        else if (han <= 10) base = 4000.0f;
        else base = 6000.0f;
        return base * (is_oya ? 6.0f : 4.0f);
    };

    auto calc_curve = [&](int sh, int uke, float pts, float tp[MAX_TURNS], float wp[MAX_TURNS], float ev[MAX_TURNS]) {
        for (int t = 0; t < MAX_TURNS; ++t) { tp[t] = 0.0f; wp[t] = 0.0f; ev[t] = 0.0f; }
        if (sh >= 4 || uke <= 0) return;
        float p_step = std::min(0.95f, static_cast<float>(uke) / static_cast<float>(std::max(total_unseen, 14)));
        // Average downstream transition rates for remaining shanten stages
        float p_win_tenpai = (sh == 0) ? p_step : std::min(0.6f, 6.0f / static_cast<float>(std::max(total_unseen, 20)));
        float p_mid = std::min(0.6f, 16.0f / static_cast<float>(std::max(total_unseen, 20)));

        // Discrete-time absorbing Markov chain over remaining shanten states:
        // state s in {sh, ..., 0, -1(win)}.
        // Mortal v4 stores index 0 = full `tsumos_left` draws, index k = `tsumos_left - k` draws.
        float prob[5] = {0.f, 0.f, 0.f, 0.f, 0.f};  // index k = shanten k (0..3), index 4 = won
        if (sh <= 3) prob[sh] = 1.0f;

        float tp_fwd[MAX_TURNS], wp_fwd[MAX_TURNS], ev_fwd[MAX_TURNS];
        for (int t = 0; t < tsumos_left; ++t) {
            float nprob[5] = {0.f, 0.f, 0.f, 0.f, prob[4]};
            for (int s = 3; s >= 0; --s) {
                if (prob[s] <= 0.f) continue;
                float p_adv = (s == sh) ? p_step : (s == 0 ? p_win_tenpai : p_mid);
                if (s == 0) {
                    nprob[4] += prob[0] * p_adv;
                    nprob[0] += prob[0] * (1.0f - p_adv);
                } else {
                    nprob[s - 1] += prob[s] * p_adv;
                    nprob[s] += prob[s] * (1.0f - p_adv);
                }
            }
            std::memcpy(prob, nprob, sizeof(prob));
            tp_fwd[t] = std::min(1.0f, prob[0] + prob[4]);
            wp_fwd[t] = std::min(1.0f, prob[4]);
            ev_fwd[t] = wp_fwd[t] * pts;
        }
        // Reverse so index 0 = `tsumos_left` draws (global max), index tsumos_left-1 = 1 draw.
        for (int k = 0; k < tsumos_left; ++k) {
            int src = tsumos_left - 1 - k;
            tp[k] = tp_fwd[src];
            wp[k] = wp_fwd[src];
            ev[k] = ev_fwd[src];
        }
    };

    if (!can_discard) {
        int cur_sh = calc_shanten(c, num_melds);
        int uke = 0;
        for (int a = 0; a < 34; ++a) {
            if (c[a] >= 4 || unseen[a] <= 0) continue;
            c[a] += 1;
            int sh2 = calc_shanten(c, num_melds);
            c[a] -= 1;
            if (sh2 < cur_sh) {
                cur_req_out[a] = 1.0f;
                uke += unseen[a];
            }
        }
        float tp[MAX_TURNS], wp[MAX_TURNS], ev[MAX_TURNS];
        calc_curve(cur_sh, uke, est_hand_pts(c), tp, wp, ev);
        *max_ev_out = ev[0];
        for (int t = 0; t < MAX_TURNS; ++t) {
            for (int tile = 0; tile < 34; ++tile) {
                sp_tenpai_out[t * 34 + tile] = tp[t];
                sp_win_out[t * 34 + tile] = wp[t];
                sp_ev_out[t * 34 + tile] = ev[t];
            }
        }
        return;
    }

    int cur_sh = calc_shanten(c, num_melds);
    int d_sh[34];
    int d_uke[34];
    int min_sh = 99;
    for (int d = 0; d < 34; ++d) {
        d_sh[d] = 99;
        d_uke[d] = 0;
        if (c[d] <= 0) continue;
        c[d] -= 1;
        d_sh[d] = calc_shanten(c, num_melds);
        if (d_sh[d] < min_sh) min_sh = d_sh[d];
        c[d] += 1;
    }

    int best_uke = -1;
    int best_uke_tid = -1;
    float global_max_ev = 0.0f;

    for (int d = 0; d < 34; ++d) {
        if (c[d] <= 0) continue;
        int sh = d_sh[d];
        bool is_keep = (sh == cur_sh || sh == min_sh);
        bool is_down = (sh > cur_sh && sh == cur_sh + 1);
        if (sh == min_sh) keep_sh_out[d] = 1;
        if (sh == min_sh + 1) next_sh_out[d] = 1;
        if (sh == 0) uncond_tp_out[d] = 1;

        c[d] -= 1;
        int uke = 0;
        for (int a = 0; a < 34; ++a) {
            if (c[a] >= 4) continue;
            c[a] += 1;
            int sh2 = calc_shanten(c, num_melds);
            c[a] -= 1;
            if (sh2 < sh) {
                if (sh == min_sh) {
                    req_keep_out[d * 34 + a] = 1.0f;
                } else if (sh == min_sh + 1) {
                    req_down_out[d * 34 + a] = 1.0f;
                }
                uke += unseen[a];
            }
        }
        d_uke[d] = uke;
        if (sh == min_sh && uke > best_uke) {
            best_uke = uke;
            best_uke_tid = d;
        }
        if (sh <= min_sh + 1 && sh <= 3) {
            float tp[MAX_TURNS], wp[MAX_TURNS], ev[MAX_TURNS];
            calc_curve(sh, uke, est_hand_pts(c), tp, wp, ev);
            if (ev[0] > global_max_ev) global_max_ev = ev[0];
            for (int t = 0; t < MAX_TURNS; ++t) {
                sp_tenpai_out[t * 34 + d] = tp[t];
                sp_win_out[t * 34 + d] = wp[t];
                sp_ev_out[t * 34 + d] = ev[t];
            }
        }
        c[d] += 1;
    }

    *max_req_tid_out = best_uke_tid;
    *max_ev_out = global_max_ev;
}

// V5 Exact Endgame Arithmetic, Rank-Flip Simulation & Per-Discard Yaku Preservation.
// Strictly S3 suit-permutation equivariant (eg_global[48] is S3-invariant, eg_tile[8*34] is S3-equivariant).
void compute_endgame_and_discard_feats(
    const int32_t* scores4,         // [4] current scores of seats 0..3
    int seat,
    int oya,
    int kyoku_index,
    int max_kyoku,
    int honba,
    int kyotaku,
    int left_tiles,
    int can_agari,
    int is_tsumo_agari,
    int trigger_actor,
    int agari_pts_total,            // exact _han_to_points(han, is_dealer) when can_agari else 0
    const int32_t* hand34,          // [34] concealed hand
    const int32_t* meld34,          // [34] open/closed meld tiles
    const int32_t* dora_factor34,   // [34] dora count per tile34
    int base_aka_count,             // total aka in hand + melds
    int is_closed,
    int round_wind_idx,             // 27..30
    int seat_wind_idx,              // 27..30
    int can_discard,
    const int32_t* legal_disc34,    // [34] 1 if discarding tile d is legal
    float* eg_global_out,           // [48]
    float* eg_tile_out              // [8 * 34]
) {
    std::memset(eg_global_out, 0, 48 * sizeof(float));
    std::memset(eg_tile_out, 0, 8 * 34 * sizeof(float));

    auto rank_of_seat = [](const int32_t sc[4], int target_s) -> int {
        int r = 0;
        for (int s = 0; s < 4; ++s) {
            if (s == target_s) continue;
            if (sc[s] > sc[target_s] || (sc[s] == sc[target_s] && s < target_s)) {
                r += 1;
            }
        }
        return r;  // 0=1st, 1=2nd, 2=3rd, 3=4th
    };

    auto seat_at_rank = [&](const int32_t sc[4], int want_r) -> int {
        for (int s = 0; s < 4; ++s) {
            if (rank_of_seat(sc, s) == want_r) return s;
        }
        return 0;
    };

    int cur_rank = rank_of_seat(scores4, seat);
    eg_global_out[cur_rank] = 1.0f;  // 0..3: current rank 1-hot

    bool is_south3 = (kyoku_index == max_kyoku - 2);
    bool is_all_last = (kyoku_index >= max_kyoku - 1);
    bool is_last_oya = (is_all_last && seat == oya);
    eg_global_out[4] = is_south3 ? 1.0f : 0.0f;
    eg_global_out[5] = is_all_last ? 1.0f : 0.0f;
    eg_global_out[6] = is_last_oya ? 1.0f : 0.0f;
    eg_global_out[7] = (honba >= 4) ? 1.0f : 0.0f;
    eg_global_out[8] = (left_tiles <= 16) ? 1.0f : 0.0f;

    // Exact gaps to rank above, rank below, 1st place, and 3rd/4th boundary
    int s_1st = seat_at_rank(scores4, 0);
    int s_3rd = seat_at_rank(scores4, 2);
    int s_4th = seat_at_rank(scores4, 3);
    int gap_above = 0;
    if (cur_rank > 0) {
        int sa = seat_at_rank(scores4, cur_rank - 1);
        gap_above = (scores4[sa] - scores4[seat]) + (sa < seat ? 100 : 0);
    }
    int margin_below = 100000;
    if (cur_rank < 3) {
        int sb = seat_at_rank(scores4, cur_rank + 1);
        margin_below = (scores4[seat] - scores4[sb]) + (seat < sb ? 100 : 0);
    }
    int gap_to_1st = (cur_rank == 0) ? 0 : ((scores4[s_1st] - scores4[seat]) + (s_1st < seat ? 100 : 0));
    // For 4th place: points needed to pass 3rd; for 1st-3rd: margin above 4th
    int boundary_4th = (cur_rank == 3)
        ? ((scores4[s_3rd] - scores4[seat]) + (s_3rd < seat ? 100 : 0))
        : ((scores4[seat] - scores4[s_4th]) + (seat < s_4th ? 100 : 0));

    // Exact HORA settlement simulation (9..22)
    static constexpr float U_AVOID4[4] = {1.4f, 0.6f, 0.0f, -2.2f};
    static constexpr float U_TOP1[4]   = {1.8f, 0.3f, -0.5f, -1.6f};
    if (can_agari && agari_pts_total > 0) {
        eg_global_out[9] = 1.0f;
        int32_t new_sc[4] = {scores4[0], scores4[1], scores4[2], scores4[3]};
        bool is_dealer = (seat == oya);
        int delta_self = 0;
        if (is_tsumo_agari) {
            if (is_dealer) {
                int each = (((agari_pts_total / 3) + 99) / 100) * 100 + 100 * honba;
                for (int s = 0; s < 4; ++s) {
                    if (s != seat) {
                        new_sc[s] -= each;
                        new_sc[seat] += each;
                        delta_self += each;
                    }
                }
            } else {
                int oya_pay = (((agari_pts_total / 2) + 99) / 100) * 100 + 100 * honba;
                int ko_pay = (((agari_pts_total / 4) + 99) / 100) * 100 + 100 * honba;
                for (int s = 0; s < 4; ++s) {
                    if (s != seat) {
                        int pay = (s == oya) ? oya_pay : ko_pay;
                        new_sc[s] -= pay;
                        new_sc[seat] += pay;
                        delta_self += pay;
                    }
                }
            }
            new_sc[seat] += 1000 * kyotaku;
            delta_self += 1000 * kyotaku;
        } else {
            int pay = agari_pts_total + 300 * honba;
            if (trigger_actor >= 0 && trigger_actor < 4) {
                new_sc[trigger_actor] -= pay;
            }
            new_sc[seat] += pay + 1000 * kyotaku;
            delta_self = pay + 1000 * kyotaku;
        }

        bool any_tobi = (new_sc[0] < 0 || new_sc[1] < 0 || new_sc[2] < 0 || new_sc[3] < 0);
        bool renchan = (is_dealer && honba < 4);
        bool ends_game = any_tobi || (is_all_last && !renchan);
        int new_rank = rank_of_seat(new_sc, seat);

        eg_global_out[10] = ends_game ? 1.0f : 0.0f;
        eg_global_out[11 + new_rank] = 1.0f;
        eg_global_out[15] = static_cast<float>(cur_rank - new_rank) / 3.0f;
        eg_global_out[16] = (ends_game && new_rank == 3) ? 1.0f : 0.0f;       // hora_locks_4th!
        eg_global_out[17] = (ends_game && new_rank == 0) ? 1.0f : 0.0f;       // hora_locks_1st!
        eg_global_out[18] = (cur_rank == 3 && new_rank < 3) ? 1.0f : 0.0f;    // hora_escapes_4th!
        eg_global_out[19] = (cur_rank > 0 && new_rank == 0) ? 1.0f : 0.0f;    // hora_reverses_to_1st!
        eg_global_out[20] = std::min(2.0f, std::max(0.0f, static_cast<float>(delta_self) / 12000.0f));

        float u_a4_cur = U_AVOID4[cur_rank] + 0.10f * (static_cast<float>(scores4[seat] - 25000) / 10000.0f);
        float u_a4_new = U_AVOID4[new_rank] + 0.10f * (static_cast<float>(new_sc[seat] - 25000) / 10000.0f);
        float u_t1_cur = U_TOP1[cur_rank] + 0.30f * (static_cast<float>(scores4[seat] - 25000) / 10000.0f);
        float u_t1_new = U_TOP1[new_rank] + 0.30f * (static_cast<float>(new_sc[seat] - 25000) / 10000.0f);
        eg_global_out[21] = std::max(-1.5f, std::min(1.5f, (u_a4_new - u_a4_cur) / 3.0f));
        eg_global_out[22] = std::max(-1.5f, std::min(1.5f, (u_t1_new - u_t1_cur) / 3.0f));
    }

    // Riichi -1000 stick & Ryukyoku noten-bappu threshold step indicators (23..30)
    int32_t sc_riichi[4] = {scores4[0], scores4[1], scores4[2], scores4[3]};
    sc_riichi[seat] -= 1000;
    int r_after_riichi = rank_of_seat(sc_riichi, seat);
    eg_global_out[23] = (r_after_riichi > cur_rank) ? 1.0f : 0.0f;
    eg_global_out[24] = (cur_rank < 3 && r_after_riichi == 3) ? 1.0f : 0.0f;
    eg_global_out[25] = (cur_rank == 0 && r_after_riichi > 0) ? 1.0f : 0.0f;
    eg_global_out[26] = (cur_rank > 0 && gap_above <= 1500) ? 1.0f : 0.0f;
    eg_global_out[27] = (cur_rank > 0 && gap_above <= 3000) ? 1.0f : 0.0f;
    eg_global_out[28] = (cur_rank < 3 && margin_below <= 1500) ? 1.0f : 0.0f;
    eg_global_out[29] = (cur_rank < 3 && margin_below <= 3000) ? 1.0f : 0.0f;
    eg_global_out[30] = (cur_rank < 3 && margin_below <= 4000) ? 1.0f : 0.0f;

    // Exact discrete point-tier thresholds (31..47)
    static constexpr int TIERS[7] = {1000, 2000, 3900, 5200, 8000, 12000, 16000};
    for (int k = 0; k < 7; ++k) {
        eg_global_out[31 + k] = (cur_rank > 0 && gap_to_1st <= TIERS[k]) ? 1.0f : 0.0f;
        eg_global_out[38 + k] = (boundary_4th <= TIERS[k]) ? 1.0f : 0.0f;
    }
    eg_global_out[45] = std::min(2.0f, static_cast<float>(gap_above) / 12000.0f);
    eg_global_out[46] = std::min(2.0f, static_cast<float>(std::min(margin_below, 24000)) / 12000.0f);
    eg_global_out[47] = std::min(2.0f, static_cast<float>(gap_to_1st) / 12000.0f);

    // Per-discard yaku preservation & point-tier reachability (8 x 34, strictly S3-equivariant!)
    if (!can_discard) return;

    auto is_yaochuu = [](int t) -> bool {
        if (t >= 27) return true;
        int r = t % 9;
        return (r == 0 || r == 8);
    };
    auto han_to_pts = [](int han, bool is_oya) -> int {
        if (han <= 0) return 0;
        int base = 2000;
        if (han >= 13) base = 8000;
        else if (han >= 11) base = 6000;
        else if (han >= 8) base = 4000;
        else if (han >= 6) base = 3000;
        else if (han >= 5) base = 2000;
        else base = std::min(2000, 30 * (1 << (2 + han)));
        int pts = base * (is_oya ? 6 : 4);
        return ((pts + 99) / 100) * 100;
    };

    int32_t tot[34];
    int tot_yaochuu = 0;
    int tot_dora = base_aka_count;
    int suit_cnt[3] = {0, 0, 0};
    int honor_cnt = 0;
    for (int i = 0; i < 34; ++i) {
        tot[i] = hand34[i] + meld34[i];
        if (is_yaochuu(i)) tot_yaochuu += tot[i];
        tot_dora += tot[i] * dora_factor34[i];
        if (i < 27) suit_cnt[i / 9] += tot[i];
        else honor_cnt += tot[i];
    }

    bool is_dealer = (seat == oya);
    int bonus_pts = 300 * honba + 1000 * kyotaku;

    for (int d = 0; d < 34; ++d) {
        if (!legal_disc34[d] || hand34[d] <= 0) continue;
        // 0: loses_dora
        float loses_dora = (dora_factor34[d] > 0) ? 1.0f : 0.0f;
        // 1: keeps_tanyao
        int rem_yaochuu = tot_yaochuu - (is_yaochuu(d) ? 1 : 0);
        float keeps_tanyao = (rem_yaochuu == 0) ? 1.0f : 0.0f;
        // 2: keeps_yakuhai (triplet in dragons / round wind / seat wind after discarding d)
        int yk_han = 0;
        int yk_tiles[5] = {31, 32, 33, round_wind_idx, seat_wind_idx};
        for (int k = 0; k < 5; ++k) {
            int t = yk_tiles[k];
            if (t < 27 || t >= 34) continue;
            // Avoid double-counting if round_wind == seat_wind? Wait: dabuton IS 2 han!
            int cnt_after = tot[t] - (d == t ? 1 : 0);
            if (cnt_after >= 3) yk_han += 1;
        }
        float keeps_yakuhai = (yk_han > 0) ? 1.0f : 0.0f;
        // 3: keeps_honitsu_chinitsu (at most 1 active number suit remaining)
        int sc_after[3] = {suit_cnt[0], suit_cnt[1], suit_cnt[2]};
        int h_after = honor_cnt;
        if (d < 27) sc_after[d / 9] -= 1;
        else h_after -= 1;
        int active_suits = (sc_after[0] > 0 ? 1 : 0) + (sc_after[1] > 0 ? 1 : 0) + (sc_after[2] > 0 ? 1 : 0);
        float keeps_flush = (active_suits <= 1) ? 1.0f : 0.0f;

        // 4: estimated achievable han after discarding d
        int dora_after = std::max(0, tot_dora - dora_factor34[d]);
        int est_han = dora_after + (is_closed ? 1 : 0) + (keeps_tanyao > 0.5f ? 1 : 0) + yk_han;
        if (active_suits == 1) {
            if (h_after == 0) est_han += (is_closed ? 6 : 5);      // chinitsu
            else est_han += (is_closed ? 3 : 2);                   // honitsu
        }
        if (est_han < 1 && is_closed) est_han = 1;
        int est_pts = han_to_pts(est_han, is_dealer) + bonus_pts;

        eg_tile_out[0 * 34 + d] = loses_dora;
        eg_tile_out[1 * 34 + d] = keeps_tanyao;
        eg_tile_out[2 * 34 + d] = keeps_yakuhai;
        eg_tile_out[3 * 34 + d] = keeps_flush;
        eg_tile_out[4 * 34 + d] = std::min(1.5f, static_cast<float>(est_han) / 6.0f);
        eg_tile_out[5 * 34 + d] = (cur_rank > 0 && est_pts >= gap_above) ? 1.0f : 0.0f;
        eg_tile_out[6 * 34 + d] = (cur_rank > 0 && est_pts >= gap_to_1st) ? 1.0f : 0.0f;
        eg_tile_out[7 * 34 + d] = (cur_rank == 3 && est_pts >= boundary_4th) ? 1.0f : 0.0f;
    }
}

}  // extern "C"

namespace {

// Exact minimum draws to form `need_trips` triplets + `need_head` pair from an allowed tile subset,
// respecting `rem_wall[t]` physical availability. Returns 99 if physically impossible.
int min_draws_triplets_subset(
    const int32_t hand[34],
    const int32_t rem[34],
    const int* subset,
    int n_sub,
    int need_trips,
    int need_head
) {
    if (need_trips < 0) need_trips = 0;
    if (need_trips == 0 && need_head == 0) return 0;

    int best = 99;
    // Try each tile in subset as head (if need_head == 1), or head_idx = -1 if need_head == 0
    int start_h = need_head ? 0 : -1;
    int end_h = need_head ? n_sub : 0;
    for (int hi = start_h; hi < end_h; ++hi) {
        int head_cost = 0;
        int head_t = -1;
        if (hi >= 0) {
            head_t = subset[hi];
            if (hand[head_t] + rem[head_t] < 2) continue;
            head_cost = std::max(0, 2 - hand[head_t]);
        }
        int costs[34];
        int nc = 0;
        for (int i = 0; i < n_sub; ++i) {
            int t = subset[i];
            if (t == head_t) continue;
            if (hand[t] + rem[t] < 3) continue;
            costs[nc++] = std::max(0, 3 - hand[t]);
        }
        if (nc < need_trips) continue;
        std::sort(costs, costs + nc);
        int tot = head_cost;
        for (int k = 0; k < need_trips; ++k) tot += costs[k];
        if (tot < best) best = tot;
    }
    return best;
}

struct YakumanEval {
    int d[8];        // [Kokushi, Suuankou, Chuuren, Daisangen, Tsuuiisou, Suushii, Chinroutou, Kazoe]
    int best_d;
    int best_idx;
    int kazoe_suit;  // -1 if none, 0..2 dominant suit
    int chuuren_suit;
};

YakumanEval eval_all_yakuman_state(
    const int32_t hand[34],
    const int32_t meld[34],
    const int32_t rem[34],
    const int32_t dora_factor[34],
    int num_melds,
    int is_closed,
    int base_aka_dora
) {
    YakumanEval ev;
    for (int k = 0; k < 8; ++k) ev.d[k] = 9;
    ev.best_d = 9;
    ev.best_idx = -1;
    ev.kazoe_suit = -1;
    ev.chuuren_suit = -1;

    int32_t tot[34];
    int tot_dora = base_aka_dora;
    bool meld_has_num = false;
    bool meld_has_non_term = false;
    int meld_suits[3] = {0, 0, 0};
    int meld_honors = 0;
    for (int i = 0; i < 34; ++i) {
        tot[i] = hand[i] + meld[i];
        tot_dora += tot[i] * dora_factor[i];
        if (meld[i] > 0) {
            if (i < 27) {
                meld_has_num = true;
                meld_suits[i / 9] += meld[i];
                int r = i % 9;
                if (r != 0 && r != 8) meld_has_non_term = true;
            } else {
                meld_has_non_term = true;
                meld_honors += meld[i];
            }
        }
    }

    // 0. Kokushi Musou (closed, 0 melds)
    if (is_closed && num_melds == 0) {
        bool alive = true;
        int uniq = 0, has_pair = 0, any_pair_possible = 0;
        for (int i = 0; i < 13; ++i) {
            int t = YAOCHUU[i];
            if (hand[t] == 0 && rem[t] == 0) { alive = false; break; }
            if (hand[t] >= 1) ++uniq;
            if (hand[t] >= 2) has_pair = 1;
            if (hand[t] + rem[t] >= 2) any_pair_possible = 1;
        }
        if (alive && (has_pair || any_pair_possible)) {
            ev.d[0] = std::max(-1, 13 - uniq - has_pair);
        }
    }

    // 1. Suuankou (closed; closed ankan allowed)
    if (is_closed) {
        int all_t[34];
        for (int i = 0; i < 34; ++i) all_t[i] = i;
        int need_t = std::max(0, 4 - num_melds);
        int draws = min_draws_triplets_subset(hand, rem, all_t, 34, need_t, 1);
        if (draws < 90) ev.d[1] = std::max(-1, draws - 1);
    }

    // 2. Chuuren Poutou (closed, 0 melds; strictly S3-invariant min over 3 suits)
    if (is_closed && num_melds == 0) {
        const int target[9] = {3, 1, 1, 1, 1, 1, 1, 1, 3};
        int best_ch = 9;
        for (int s = 0; s < 3; ++s) {
            bool alive = true;
            int missing = 0;
            int suit_sum = 0;
            for (int r = 0; r < 9; ++r) {
                int t = s * 9 + r;
                if (hand[t] + rem[t] < target[r]) { alive = false; break; }
                missing += std::max(0, target[r] - hand[t]);
                suit_sum += hand[t];
            }
            if (!alive) continue;
            int extra = (suit_sum > (13 - missing)) ? 1 : 0;
            int d_s = std::max(-1, missing - extra);
            if (d_s < best_ch) {
                best_ch = d_s;
                ev.chuuren_suit = s;
            }
        }
        ev.d[2] = best_ch;
    }

    // 3. Daisangen (closed or open: all 3 dragons >= 3)
    {
        bool alive = true;
        int miss_d = 0;
        int dragon_melds = 0;
        for (int t = 31; t <= 33; ++t) {
            if (tot[t] + rem[t] < 3) { alive = false; break; }
            if (meld[t] >= 3) ++dragon_melds;
            miss_d += std::max(0, 3 - tot[t]);
        }
        if (alive && miss_d <= 5) {
            // Remaining hand without dragons needs (1 - non_dragon_melds) mentsu + 1 head
            int rem_c[34];
            for (int i = 0; i < 34; ++i) rem_c[i] = (i >= 31) ? 0 : hand[i];
            int non_drag_m = std::max(0, num_melds - dragon_melds);
            int reg_rem = calc_regular_shanten(rem_c, std::min(4, 3 + non_drag_m));
            // reg_rem is shanten assuming 3 dragon melds already complete
            ev.d[3] = std::max(-1, miss_d + std::max(0, reg_rem));
            if (miss_d == 0 && reg_rem <= 0) ev.d[3] = reg_rem;
        }
    }

    // 4. Tsuuiisou (all honors; closed or open)
    if (!meld_has_num) {
        const int honors[7] = {27, 28, 29, 30, 31, 32, 33};
        int need_t = std::max(0, 4 - num_melds);
        int draws = min_draws_triplets_subset(hand, rem, honors, 7, need_t, 1);
        if (draws < 90) ev.d[4] = std::max(-1, draws - 1);
    }

    // 5. Shousuushii / Daisuushii (4 winds: >=3 triplets + 1 pair)
    {
        int best_suu = 9;
        // Daisuushii: 4 wind triplets + any 1 pair
        bool dai_alive = true;
        int dai_miss = 0;
        int wind_melds = 0;
        for (int w = 27; w <= 30; ++w) {
            if (tot[w] + rem[w] < 3) dai_alive = false;
            if (meld[w] >= 3) ++wind_melds;
            dai_miss += std::max(0, 3 - tot[w]);
        }
        if (dai_alive && dai_miss <= 5) {
            bool has_other_pair = false;
            for (int i = 0; i < 34; ++i) {
                if (i >= 27 && i <= 30) continue;
                if (hand[i] >= 2) has_other_pair = true;
            }
            best_suu = std::min(best_suu, std::max(-1, dai_miss + (has_other_pair ? 0 : 1) - 1));
        }
        // Shousuushii: 3 wind triplets + 1 wind pair + 1 other mentsu
        for (int hw = 27; hw <= 30; ++hw) {
            if (meld[hw] >= 3) continue;  // already triplet meld
            if (tot[hw] + rem[hw] < 2) continue;
            bool ok = true;
            int w_miss = std::max(0, 2 - tot[hw]);
            for (int w = 27; w <= 30; ++w) {
                if (w == hw) continue;
                if (tot[w] + rem[w] < 3) { ok = false; break; }
                w_miss += std::max(0, 3 - tot[w]);
            }
            if (!ok || w_miss > 5) continue;
            int non_w_m = std::max(0, num_melds - wind_melds);
            int extra = 0;
            if (non_w_m == 0) {
                // Check if non-wind hand already has a mentsu or taatsu
                int rem_c[34];
                for (int i = 0; i < 34; ++i) rem_c[i] = (i >= 27 && i <= 30) ? 0 : hand[i];
                int sh_e = eval_regular_no_head(rem_c, 3, 1);  // 3 wind melds + 1 wind head accounted
                extra = std::max(0, sh_e + 1);
            }
            int d_sh = std::max(-1, w_miss + extra - 1);
            if (d_sh < best_suu) best_suu = d_sh;
        }
        ev.d[5] = best_suu;
    }

    // 6. Chinroutou (all terminals; closed or open)
    if (!meld_has_non_term) {
        const int terms[6] = {0, 8, 9, 17, 18, 26};
        int need_t = std::max(0, 4 - num_melds);
        int draws = min_draws_triplets_subset(hand, rem, terms, 6, need_t, 1);
        if (draws < 90) ev.d[6] = std::max(-1, draws - 1);
    }

    // 7. Kazoe Yakuman (13+ han: Chinitsu/Honitsu + heavy Dora/Aka, strictly S3-invariant)
    {
        int best_kz = 9;
        for (int s = 0; s < 3; ++s) {
            int other_meld = meld_suits[(s + 1) % 3] + meld_suits[(s + 2) % 3];
            if (other_meld > 0) continue;
            // Chinitsu path (no honor melds)
            if (meld_honors == 0) {
                int suit_dora = base_aka_dora;
                int s_cnt[34] = {0};
                for (int r = 0; r < 9; ++r) {
                    int t = s * 9 + r;
                    s_cnt[t] = hand[t];
                    suit_dora += tot[t] * dora_factor[t];
                }
                // Achievable max han: Chinitsu (6/5) + suit_dora + closed bonus (Riichi+Tsumo+Pinfu/Iipeikou ~ 4) or open (~1)
                int pot_han = (is_closed ? 6 : 5) + suit_dora + (is_closed ? 4 : 1);
                if (pot_han >= 12) {
                    int sh_s = calc_regular_shanten(s_cnt, num_melds);
                    int han_gap = std::max(0, 13 - pot_han);
                    int d_kz = std::max(-1, sh_s + han_gap);
                    if (d_kz < best_kz) {
                        best_kz = d_kz;
                        ev.kazoe_suit = s;
                    }
                }
            }
            // Honitsu + heavy dora path (suit + honors)
            {
                int hon_dora = base_aka_dora;
                int h_cnt[34] = {0};
                for (int r = 0; r < 9; ++r) {
                    int t = s * 9 + r;
                    h_cnt[t] = hand[t];
                    hon_dora += tot[t] * dora_factor[t];
                }
                for (int t = 27; t < 34; ++t) {
                    h_cnt[t] = hand[t];
                    hon_dora += tot[t] * dora_factor[t];
                }
                int pot_han = (is_closed ? 3 : 2) + hon_dora + (is_closed ? 4 : 2);
                if (pot_han >= 13) {
                    int sh_h = calc_regular_shanten(h_cnt, num_melds);
                    if (sh_h < best_kz) {
                        best_kz = sh_h;
                        ev.kazoe_suit = s;
                    }
                }
            }
        }
        // Extreme pure-dora Kazoe path (tot_dora >= 7 even without flush)
        if (tot_dora >= 7) {
            int pot_han = tot_dora + (is_closed ? 5 : 2);
            if (pot_han >= 13) {
                int sh_r = calc_regular_shanten(hand, num_melds);
                if (sh_r < best_kz) best_kz = sh_r;
            }
        }
        ev.d[7] = best_kz;
    }

    for (int k = 0; k < 8; ++k) {
        if (ev.d[k] < ev.best_d) {
            ev.best_d = ev.d[k];
            ev.best_idx = k;
        }
    }
    return ev;
}

}  // namespace

extern "C" {

// Microsecond strictly S3-equivariant Yakuman feasibility & per-discard shaping probe.
// Outputs:
//   ym_global_out[16]: [min_d/8, viable(d<=3), close(d<=2), tenpai(d<=0), uke/32,
//                       8x closeness(k), open_ok, closed_only, tot_dora/8]
//   ym_tile_out[4 * 34]: [keeps_ym_sh, delta_d_ym/3, ym_uke_after/32, is_ym_core_tile]
void compute_yakuman_probe(
    const int32_t* hand34,
    const int32_t* meld34,
    const int32_t* visible34,
    const int32_t* dora_factor34,
    int num_melds,
    int is_closed,
    int base_aka_dora,
    int can_discard,
    float* ym_global_out,
    float* ym_tile_out
) {
    std::memset(ym_global_out, 0, 16 * sizeof(float));
    std::memset(ym_tile_out, 0, 4 * 34 * sizeof(float));

    int32_t rem[34];
    int tot_dora = base_aka_dora;
    for (int i = 0; i < 34; ++i) {
        rem[i] = std::max(0, 4 - visible34[i]);
        tot_dora += (hand34[i] + meld34[i]) * dora_factor34[i];
    }

    YakumanEval base = eval_all_yakuman_state(hand34, meld34, rem, dora_factor34, num_melds, is_closed, base_aka_dora);

    // Compute live Yakuman ukeire for current 13-tile or best-discard 14-tile hand
    auto calc_ym_uke = [&](const int32_t h13[34], int cur_d) -> int {
        if (cur_d > 3 || cur_d < 0) return 0;
        int uke = 0;
        int32_t tmp[34];
        std::memcpy(tmp, h13, sizeof(tmp));
        for (int t = 0; t < 34; ++t) {
            if (rem[t] <= 0 || tmp[t] >= 4) continue;
            tmp[t] += 1;
            int32_t rem_t = rem[t];
            int32_t rem2[34];
            std::memcpy(rem2, rem, sizeof(rem2));
            rem2[t] = std::max(0, rem_t - 1);
            YakumanEval nx = eval_all_yakuman_state(tmp, meld34, rem2, dora_factor34, num_melds, is_closed, base_aka_dora);
            if (nx.best_d < cur_d) uke += rem_t;
            tmp[t] -= 1;
        }
        return uke;
    };

    int best_d_overall = base.best_d;
    int best_uke_overall = 0;

    if (can_discard) {
        int d_after[34];
        int uke_after[34];
        int min_d_after = 9;
        int32_t h13[34];
        std::memcpy(h13, hand34, sizeof(h13));
        for (int d = 0; d < 34; ++d) {
            d_after[d] = 9;
            uke_after[d] = 0;
            if (hand34[d] <= 0) continue;
            h13[d] -= 1;
            YakumanEval ev_d = eval_all_yakuman_state(h13, meld34, rem, dora_factor34, num_melds, is_closed, base_aka_dora);
            d_after[d] = ev_d.best_d;
            if (ev_d.best_d < min_d_after) min_d_after = ev_d.best_d;
            h13[d] += 1;
        }
        best_d_overall = min_d_after;
        if (min_d_after <= 3) {
            for (int d = 0; d < 34; ++d) {
                if (hand34[d] <= 0) continue;
                if (d_after[d] == min_d_after) {
                    h13[d] -= 1;
                    uke_after[d] = calc_ym_uke(h13, min_d_after);
                    h13[d] += 1;
                    if (uke_after[d] > best_uke_overall) best_uke_overall = uke_after[d];
                }
                ym_tile_out[0 * 34 + d] = (d_after[d] == min_d_after) ? 1.0f : 0.0f;
                ym_tile_out[1 * 34 + d] = std::min(1.0f, std::max(0.0f, static_cast<float>(d_after[d] - min_d_after) / 3.0f));
                ym_tile_out[2 * 34 + d] = std::min(1.0f, static_cast<float>(uke_after[d]) / 32.0f);
            }
        }
    } else if (base.best_d <= 3) {
        best_uke_overall = calc_ym_uke(hand34, base.best_d);
    }

    // Core tile mask for active best Yakuman path (strictly S3-equivariant!)
    if (base.best_d <= 3) {
        int bi = base.best_idx;
        for (int t = 0; t < 34; ++t) {
            bool core = false;
            if (bi == 0) core = is_yaochuu(t);
            else if (bi == 1) core = (hand34[t] >= 2);
            else if (bi == 2) core = (base.chuuren_suit >= 0 && t < 27 && (t / 9) == base.chuuren_suit);
            else if (bi == 3) core = (t >= 31);
            else if (bi == 4) core = (t >= 27);
            else if (bi == 5) core = (t >= 27 && t <= 30);
            else if (bi == 6) core = (t < 27 && ((t % 9) == 0 || (t % 9) == 8));
            else if (bi == 7) core = (dora_factor34[t] > 0 || (base.kazoe_suit >= 0 && t < 27 && (t / 9) == base.kazoe_suit));
            if (core) ym_tile_out[3 * 34 + t] = 1.0f;
        }
    }

    int clamped_d = std::max(0, std::min(8, best_d_overall));
    bool viable = (best_d_overall <= 3);
    ym_global_out[0] = static_cast<float>(clamped_d) / 8.0f;
    ym_global_out[1] = viable ? 1.0f : 0.0f;
    ym_global_out[2] = (best_d_overall <= 2) ? 1.0f : 0.0f;
    ym_global_out[3] = (best_d_overall <= 0) ? 1.0f : 0.0f;
    ym_global_out[4] = std::min(1.0f, static_cast<float>(best_uke_overall) / 32.0f);
    for (int k = 0; k < 8; ++k) {
        ym_global_out[5 + k] = std::max(0.0f, std::min(1.0f, static_cast<float>(4 - std::max(0, base.d[k])) / 4.0f));
    }
    ym_global_out[13] = (viable && base.best_idx >= 3) ? 1.0f : 0.0f;
    ym_global_out[14] = (viable && base.best_idx >= 0 && base.best_idx <= 2) ? 1.0f : 0.0f;
    ym_global_out[15] = std::min(1.0f, static_cast<float>(tot_dora) / 8.0f);
}

}  // extern "C"
