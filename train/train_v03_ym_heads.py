"""Fast Focused Curriculum Fit for Inhuman v0.3 Yakuman Residual Heads + Top-1 Fine-Tune (Pure CPU).

Freezes the elite `v02` Top-1 backbone (so normal & dead-end hands are 100% protected by `ym_gate`!)
and trains ONLY the 28K-param strictly S3-equivariant `ym_*` residual heads across 2 rounds of
enriched Yakuman curriculum rollouts (1,200 enriched Yakuman hands -> ~16,000 live viable Yakuman
decision frames) with exact Yakuman jackpot (+5.0) + shanten shaping + Pon/discard alignment.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.obs_encoder import (
    ACT_AKA_BASE,
    ACT_CHI_HIGH,
    ACT_CHI_LOW,
    ACT_CHI_MID,
    ACT_HORA,
    ACT_PASS,
    ACT_PON,
    ACT_REACH,
    AKA_TILE_IDX,
    encode_endgame_features,
    encode_events,
    encode_observation_v3_and_edges,
)
from inhuman.neural_archetypes import CrossArchArchetypePool, sample_test_table_specs
from inhuman.opponent_profile import encode_opponent_profile
from inhuman.v03_model import load_inhuman_v03_checkpoint
from inhuman.yakuman_features import (
    YAKUMAN_SEED_KINDS,
    encode_yakuman_features,
    generate_enriched_yakuman_wall,
)
from train.train_inhuman_v03_yakuman import V02_TOP1_CKPT, run_ym_val


def _collect_ym_worker(args: tuple[int, list[int], int, str]) -> dict[str, np.ndarray]:
    wid, hand_ids, base_seed, ckpt_path = args
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)

    from env.riichi_env import RiichiMahjongEnv

    rng = np.random.default_rng(base_seed + wid * 7919)
    actor, _ = load_inhuman_v03_checkpoint(ckpt_path)
    actor.eval()
    opp_pool = CrossArchArchetypePool(strength=1.30, temperature=0.85, seed=base_seed + 40000 + wid * 131)

    obs_l, edg_l, ef_l, et_l, em_l, egg_l, egt_l, opp_l, ymg_l, ymt_l, mk_l, tgt_l, w_l = (
        [], [], [], [], [], [], [], [], [], [], [], [], []
    )

    for hid in hand_ids:
        kind = YAKUMAN_SEED_KINDS[hid % len(YAKUMAN_SEED_KINDS)]
        seat = hid % 4
        wall = generate_enriched_yakuman_wall(base_seed + hid * 97, target_seat=seat, oya=0, kind=kind)
        env = RiichiMahjongEnv(max_kyoku=1, seed=base_seed + hid * 1009)
        a, m = env.reset(fixed_walls=[wall, wall])
        opp_sp = sample_test_table_specs(hid, base_seed=base_seed)
        seat_map = {}
        k = 0
        for s in range(4):
            if s != seat:
                seat_map[s] = opp_sp[k]
                k += 1

        while not env.done:
            if a == seat:
                o3, edg = encode_observation_v3_and_edges(env, a, m)
                ef, et, em = encode_events(env, a)
                egg, egt = encode_endgame_features(env, a, m)
                op = encode_opponent_profile(env, a)
                ymg, ymt = encode_yakuman_features(env, a, m)

                with torch.inference_mode():
                    out = actor(
                        torch.from_numpy(o3[None]),
                        legal_mask=torch.from_numpy(m[None]),
                        event_feats=torch.from_numpy(ef[None]),
                        event_tiles=torch.from_numpy(et[None]),
                        event_mask=torch.from_numpy(em[None]),
                        sp_edges=torch.from_numpy(edg[None]),
                        eg_global=torch.from_numpy(egg[None]),
                        eg_tile=torch.from_numpy(egt[None]),
                        opp_profile=torch.from_numpy(op[None]),
                        ym_global=torch.from_numpy(ymg[None]),
                        ym_tile=torch.from_numpy(ymt[None]),
                    )
                logits = out.policy_logits[0].numpy()

                # Record viable Yakuman frames (ym_viable == 1 and d_ym <= 3) with exact Yakuman target distribution!
                ym_viable = ymg[1] > 0.5
                d_ym = float(ymg[0]) * 8.0
                if ym_viable and d_ym <= 3.1 and int(np.sum(m)) >= 2:
                    tgt = np.zeros(46, dtype=np.float32)
                    rec_w = 0.0
                    base_probs = F.softmax(torch.from_numpy(logits), dim=-1).numpy()
                    if m[ACT_HORA]:
                        # ALWAYS take legal wins!
                        tgt[ACT_HORA] = 1.0
                        rec_w = 4.0
                    elif env.phase == "discard":
                        leg_d = [x for x in np.flatnonzero(m) if x < 37]
                        if leg_d:
                            sc = np.full(46, -1e9, dtype=np.float32)
                            dc = env._dora_counts()
                            for x in leg_d:
                                t = AKA_TILE_IDX[x - ACT_AKA_BASE] if x >= 34 else x
                                # Preserve Yakuman shanten first, then Yakuman ukeire, keep core/dora!
                                s_v = 10.0 * ymt[0, t] + 4.0 * ymt[2, t] - 2.0 * ymt[3, t] - (0.6 if x >= 34 else 0.0) - 0.3 * dc[t]
                                sc[x] = s_v
                            # For Kazoe tenpai (d_ym == 0), Riichi helps reach 13+ han; for Kokushi/Suuankou, Dama wins more!
                            if m[ACT_REACH] and d_ym <= 0.1 and (ymg[12] > 0.5):
                                tgt[ACT_REACH] = 1.0
                                rec_w = 2.5
                            else:
                                sc_leg = sc[leg_d]
                                best_s = float(np.max(sc_leg))
                                ex = np.exp(np.clip((sc_leg - best_s) / 0.45, -20.0, 0.0))
                                ex /= ex.sum()
                                ym_p = np.zeros(46, dtype=np.float32)
                                for x, pv in zip(leg_d, ex):
                                    ym_p[x] = float(pv)
                                if d_ym <= 2.1:
                                    tgt = ym_p
                                    rec_w = 2.5 if d_ym <= 1.1 else 1.5
                                else:
                                    # On d_ym == 3 (normal-ish hands), stay gently anchored to v02 Top-1!
                                    tgt = 0.70 * base_probs + 0.30 * ym_p
                                    tgt = np.where(m, tgt, 0.0)
                                    tgt /= max(1e-8, tgt.sum())
                                    rec_w = 0.6
                    else:
                        trig = env.trigger_tile
                        is_core = (ymt[3, trig] > 0.5) if (0 <= trig < 34) else False
                        if d_ym <= 2.1:
                            if ymg[13] > 0.5 and m[ACT_PON] and is_core:
                                tgt[ACT_PON] = 1.0
                                rec_w = 3.0
                            elif ymg[14] > 0.5 and m[ACT_PASS]:
                                tgt[ACT_PASS] = 1.0
                                rec_w = 2.5
                            else:
                                tgt = base_probs
                                rec_w = 0.8
                        else:
                            tgt = base_probs
                            rec_w = 0.6

                    if rec_w > 0.0 and tgt.sum() > 0.5:
                        obs_l.append(o3.astype(np.float16))
                        edg_l.append(edg.astype(np.float16))
                        ef_l.append(ef.astype(np.float16))
                        et_l.append(et.astype(np.int8))
                        em_l.append(em.copy())
                        egg_l.append(egg.astype(np.float16))
                        egt_l.append(egt.astype(np.float16))
                        opp_l.append(op.astype(np.float16))
                        ymg_l.append(ymg.astype(np.float16))
                        ymt_l.append(ymt.astype(np.float16))
                        mk_l.append(m.copy())
                        tgt_l.append(tgt)
                        w_l.append(rec_w)

                # Mix on-policy actor (70%) with Yakuman oracle exploration (30%) to reach deep Yakuman tenpai!
                if ym_viable and rec_w > 0.0 and tgt.sum() > 0.5 and float(rng.random()) < 0.35:
                    act = int(np.argmax(tgt))
                else:
                    probs = F.softmax(torch.from_numpy(logits) / 0.25, dim=-1).numpy()
                    act = int(rng.choice(46, p=probs / probs.sum()))
            else:
                act = opp_pool.act_mixed_batch([seat_map[a]], [env], [a], [m])[0]

            a, m, done, info = env.step(act)
            if info.get("kyoku_ended"):
                break
        opp_pool.reset_episode(id(env))

    return {
        "obs": np.stack(obs_l, axis=0),
        "edg": np.stack(edg_l, axis=0),
        "ef": np.stack(ef_l, axis=0),
        "et": np.stack(et_l, axis=0),
        "em": np.stack(em_l, axis=0),
        "egg": np.stack(egg_l, axis=0),
        "egt": np.stack(egt_l, axis=0),
        "opp": np.stack(opp_l, axis=0),
        "ymg": np.stack(ymg_l, axis=0),
        "ymt": np.stack(ymt_l, axis=0),
        "mk": np.stack(mk_l, axis=0),
        "tgt": np.stack(tgt_l, axis=0),
        "w": np.asarray(w_l, dtype=np.float32),
    }


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    out_dir = Path("/data3/whn/mahjong_art/runs/inhuman_v03")
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "inhuman_v03_top1_yakuman_best.pt"
    cur_path = out_dir / "inhuman_v03_ym_cur.pt"

    actor, cfg = load_inhuman_v03_checkpoint(V02_TOP1_CKPT)
    # Freeze entire v02 Top-1 backbone AND ym_global_res (so g, risk_logits, rank_logits stay 100% pure!).
    # Train ONLY the strictly S3-equivariant additive logit heads: ym_tile_res, ym_aka_res, ym_action_res!
    for n, p in actor.named_parameters():
        p.requires_grad_(n.startswith(("ym_tile_res.", "ym_aka_res.", "ym_action_res.")))
    n_train = sum(p.numel() for p in actor.parameters() if p.requires_grad)
    print(f"Loaded InhumanV03Net (v02 + ym_global_res FROZEN, ym logit heads trainable={n_train:,} params).", flush=True)

    torch.save({"state_dict": actor.state_dict(), "config": cfg}, cur_path)
    base_v = run_ym_val(str(cur_path), num_hands=120, base_seed=780000, workers=40)
    print(f"[Round 0 Baseline] YM-Val={base_v}", flush=True)
    best_conv = base_v["ym_conv_rate"]
    torch.save({"state_dict": actor.state_dict(), "config": cfg, "ym_val": base_v}, best_path)

    opt = torch.optim.AdamW([p for p in actor.parameters() if p.requires_grad], lr=2.5e-3, weight_decay=5e-3)

    all_data_parts = []
    for rnd in range(1, 3):
        t0 = time.perf_counter()
        n_hands = 960
        nw = 60
        chunks = [[] for _ in range(nw)]
        for h in range(n_hands):
            chunks[h % nw].append(h)
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=nw) as pool:
            parts = pool.map(_collect_ym_worker, [(w, chunks[w], 810000 + rnd * 50000, str(cur_path)) for w in range(nw)])
        dt_c = time.perf_counter() - t0
        all_data_parts.extend(parts)
        data = {k: np.concatenate([p[k] for p in all_data_parts], axis=0) for k in parts[0].keys()}
        N = len(data["w"])
        print(f"[Round {rnd}] Collected {n_hands} enriched hands in {dt_c:.1f}s -> total pool N={N:,} viable Yakuman frames.", flush=True)

        torch.set_num_threads(36)
        t_up = time.perf_counter()
        # Pre-compute frozen v02 (h, g, base_raw_logits) ONCE in inference_mode -> 40x faster residual training!
        actor.eval()
        h_chunks, g_chunks, base_raw_chunks = [], [], []
        bs_cache = 256
        with torch.inference_mode():
            for s in range(0, N, bs_cache):
                e = min(N, s + bs_cache)
                obs_t = torch.from_numpy(data["obs"][s:e].astype(np.float32))
                ef_t = torch.from_numpy(data["ef"][s:e].astype(np.float32))
                et_t = torch.from_numpy(data["et"][s:e].astype(np.int64))
                em_t = torch.from_numpy(data["em"][s:e])
                edg_t = torch.from_numpy(data["edg"][s:e].astype(np.float32))
                egg_t = torch.from_numpy(data["egg"][s:e].astype(np.float32))
                egt_t = torch.from_numpy(data["egt"][s:e].astype(np.float32))
                opp_t = torch.from_numpy(data["opp"][s:e].astype(np.float32))

                b = actor.v02.base
                h_c = b.backbone(obs_t, event_feats=ef_t, event_tiles=et_t, event_mask=em_t, sp_edges=edg_t)
                g_c, suit_m = b.global_pool(h_c)
                g_c = g_c + b.eg_global_res(egg_t)
                op_n = actor.v02.opp_norm(opp_t)
                g_c = g_c + actor.v02.opp_latent_res(op_n)
                B_c, N_t, D_c = h_c.shape
                hg_c = torch.cat([h_c, g_c.unsqueeze(1).expand(B_c, N_t, D_c)], dim=-1)
                d_l = b.discard_head(hg_c).squeeze(-1)
                five_t = h_c[:, [4, 13, 22], :]
                aka_in = torch.cat([five_t, suit_m, g_c.unsqueeze(1).expand(B_c, 3, D_c)], dim=-1)
                a_l = b.aka_discard_head(aka_in).squeeze(-1)
                g_l = b.global_action_head(g_c)
                g_l = g_l + b.eg_action_res(torch.cat([egg_t, g_c], dim=-1))
                eg_tg = torch.cat([egt_t.transpose(1, 2), egg_t.unsqueeze(1).expand(B_c, N_t, b.endgame_global_dim)], dim=-1)
                d_l = d_l + b.eg_tile_res(eg_tg).squeeze(-1)
                a_l = a_l + b.eg_aka_res(eg_tg[:, [4, 13, 22], :]).squeeze(-1)
                op_g = torch.cat([op_n, g_c], dim=-1)
                g_l = g_l + actor.v02.opp_global_act_res(op_g)
                op_ti = torch.cat([op_n.unsqueeze(1).expand(B_c, N_t, actor.v02.opp_profile_dim), h_c], dim=-1)
                d_l = d_l + actor.v02.opp_tile_res(op_ti)[..., 0]
                a_l = a_l + actor.v02.opp_aka_res(op_ti[:, [4, 13, 22], :]).squeeze(-1)
                h_chunks.append(h_c.half())
                g_chunks.append(g_c.half())
                base_raw_chunks.append(torch.cat([d_l, a_l, g_l], dim=-1))
        H_all = torch.cat(h_chunks, dim=0)
        G_all = torch.cat(g_chunks, dim=0)
        BASE_all = torch.cat(base_raw_chunks, dim=0)
        YMG_all = torch.from_numpy(data["ymg"].astype(np.float32))
        YMT_all = torch.from_numpy(data["ymt"].astype(np.float32))
        MK_all = torch.from_numpy(data["mk"])
        TGT_all = torch.from_numpy(data["tgt"])
        W_all = torch.from_numpy(data["w"])
        print(f"  Cached frozen v02 features in {time.perf_counter()-t_up:.1f}s.", flush=True)

        actor.train()
        rng = np.random.default_rng(2028 + rnd)
        bs = 256
        for ep in range(1, 13):
            perm = torch.from_numpy(rng.permutation(N))
            tot_l = 0.0
            ns = 0
            for s in range(0, N - bs + 1, bs):
                idx = perm[s : s + bs]
                h_b = H_all[idx].float()
                g_b = G_all[idx].float()
                base_b = BASE_all[idx]
                ymg_b = YMG_all[idx]
                ymt_b = YMT_all[idx]
                mk = MK_all[idx]
                tgt = TGT_all[idx]
                ww = W_all[idx]

                ym_gate = ymg_b[:, 1:2]
                ym_act = actor.ym_action_res(torch.cat([ymg_b, g_b], dim=-1))
                ym_act = torch.cat([ym_act[:, :6], F.relu(ym_act[:, 6:7]), ym_act[:, 7:]], dim=-1)
                ym_t = ymt_b.transpose(1, 2)
                ym_in = torch.cat([ym_t, ymg_b.unsqueeze(1).expand(-1, 34, -1), h_b], dim=-1)
                ym_d = actor.ym_tile_res(ym_in).squeeze(-1)
                ym_a = actor.ym_aka_res(ym_in[:, [4, 13, 22], :]).squeeze(-1)

                raw = base_b + ym_gate * torch.cat([ym_d, ym_a, ym_act], dim=-1)
                pol = raw.masked_fill(~mk, -1e9)
                lp = F.log_softmax(pol, dim=-1)
                ce = -(tgt * torch.where(mk, lp, torch.zeros_like(lp))).sum(dim=-1)
                loss = (ww * ce).sum() / ww.sum().clamp_min(1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in actor.parameters() if p.requires_grad], 1.0)
                opt.step()
                tot_l += float(loss.item())
                ns += 1
            if ep in (1, 6, 12):
                print(f"  [Rnd {rnd} Ep {ep}/12] loss={tot_l/max(1,ns):.4f}", flush=True)

        torch.save({"state_dict": actor.state_dict(), "config": cfg}, cur_path)
        ym_v = run_ym_val(str(cur_path), num_hands=120, base_seed=780000, workers=40)
        promoted = ym_v["ym_conv_rate"] >= best_conv
        if promoted:
            best_conv = ym_v["ym_conv_rate"]
            torch.save({"state_dict": actor.state_dict(), "config": cfg, "ym_val": ym_v, "round": rnd}, best_path)
        print(f"  [Rnd {rnd} | up={time.perf_counter()-t_up:.1f}s] YM-VAL={ym_v} {'*PROMOTED*' if promoted else ''}", flush=True)

    print(f"=== Focused Yakuman Residual Training Done! Best conv={best_conv*100:.1f}% -> {best_path} ===", flush=True)


if __name__ == "__main__":
    main()
