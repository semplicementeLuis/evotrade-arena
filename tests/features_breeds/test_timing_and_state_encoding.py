"""Tests for agent state encoding, TimingGenes enforcement, and logit sanitization (R2-03)."""

from __future__ import annotations

import warnings

import numpy as np
import torch

from evotrade.breeds.base import (
    F_STATE,
    encode_agent_state,
    encode_agent_states_batch,
    enforce_timing_decision,
    postprocess_decision_scalar,
    postprocess_decisions_batch,
)
from evotrade.core.types import AccountState, AgentDecision, OrderType, PositionSide, TimingGenes


def test_encode_agent_state_and_batch_parity() -> None:
    tg1 = TimingGenes(cooldown_candles=5, min_hold_candles=2, max_hold_candles=20)
    tg2 = TimingGenes(cooldown_candles=0, min_hold_candles=1, max_hold_candles=10)

    acc_flat = AccountState(wallet_balance=100.0, equity=100.0, cooldown_remaining=3)
    acc_long = AccountState(
        wallet_balance=100.0,
        equity=102.0,
        position_side=PositionSide.LONG,
        position_qty=0.1,
        entry_price=1000.0,
        sl_price=980.0,
        tp_price=1040.0,
        hold_candles=5,
    )
    acc_zero_wb = AccountState(
        wallet_balance=0.0,
        equity=0.0,
        position_side=PositionSide.SHORT,
        position_qty=0.1,
        entry_price=1000.0,
        sl_price=None,
        tp_price=None,
        hold_candles=10,
    )

    s1 = encode_agent_state(acc_flat, tg1, current_price=1010.0, causal_atr=10.0)
    s2 = encode_agent_state(acc_long, tg1, current_price=1010.0, causal_atr=10.0)
    s3 = encode_agent_state(acc_zero_wb, tg2, current_price=1010.0, causal_atr=0.0)

    for s in (s1, s2, s3):
        assert s.shape == (F_STATE,)
        assert s.dtype == np.float32
        assert np.all(np.isfinite(s))

    assert s1[0] == 0.0 and np.isclose(s1[3], 0.6)
    assert s2[0] == 1.0 and np.isclose(s2[2], 0.25)
    assert np.isclose(s2[4], 3.0)  # (1010 - 980) / 10
    assert np.isclose(s2[5], 3.0)  # (1040 - 1010) / 10

    batch_t = encode_agent_states_batch(
        [acc_flat, acc_long, acc_zero_wb],
        [tg1, tg1, tg2],
        current_price=1010.0,
        causal_atr=10.0,
        device="cpu",
    )
    assert batch_t.shape == (3, F_STATE)
    assert batch_t.dtype == torch.float32
    np.testing.assert_allclose(batch_t.numpy(), np.stack([s1, s2, s3], axis=0), atol=1e-6)


def test_timing_gate_scalar_batch_and_nan_sanitization() -> None:
    tg = TimingGenes(cooldown_candles=3, min_hold_candles=4, max_hold_candles=8)
    tg_eq = TimingGenes(cooldown_candles=0, min_hold_candles=1, max_hold_candles=1)

    # 1) FLAT with cooldown_remaining > 0 -> forced FLAT
    st_cooldown = np.array([0.0, 0.0, 0.0, 0.5, 0.0, 0.0], dtype=np.float32)
    d_cd = postprocess_decision_scalar(1, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, st_cooldown, tg)
    assert d_cd.direction == PositionSide.FLAT and d_cd.size_pct == 0.0

    # 2) LONG with hold < min_hold -> forced LONG even if agent asks FLAT or SHORT
    st_min_hold = np.array([1.0, 0.01, 2.0 / 8.0, 0.0, 1.0, 2.0], dtype=np.float32)
    d_mh = postprocess_decision_scalar(-1, 0.5, -1.0, 0.0, 0.0, 0.0, 0.0, st_min_hold, tg)
    assert d_mh.direction == PositionSide.LONG and d_mh.size_pct >= 0.1

    # 3) SHORT with hold >= max_hold -> forced FLAT (even when min_hold == max_hold == 1)
    st_max_hold = np.array([-1.0, 0.01, 1.0, 0.0, 1.0, 2.0], dtype=np.float32)
    d_max = postprocess_decision_scalar(-1, 0.5, 1.0, 1.0, 1.0, 0.0, 0.0, st_max_hold, tg_eq)
    assert d_max.direction == PositionSide.FLAT and d_max.order_type == OrderType.MARKET

    # 4) NaN/Inf logits are safely clamped/sanitized
    st_clean = np.zeros(F_STATE, dtype=np.float32)
    d_nan = postprocess_decision_scalar(
        1,
        float("nan"),
        float("inf"),
        float("-inf"),
        float("nan"),
        float("nan"),
        float("inf"),
        st_clean,
        tg,
    )
    assert d_nan.direction == PositionSide.LONG
    assert (
        np.isfinite(d_nan.size_pct)
        and np.isfinite(d_nan.sl_atr_mult)
        and np.isfinite(d_nan.tp_atr_mult)
    )

    # Batched parity with scalar
    states_t = torch.from_numpy(np.stack([st_cooldown, st_min_hold, st_max_hold, st_clean], axis=0))
    ratios_t = torch.tensor(
        [
            tg.min_hold_candles / tg.max_hold_candles,
            tg.min_hold_candles / tg.max_hold_candles,
            tg_eq.min_hold_candles / tg_eq.max_hold_candles,
            tg.min_hold_candles / tg.max_hold_candles,
        ],
        dtype=torch.float32,
    )
    bd = postprocess_decisions_batch(
        raw_dir=torch.tensor([1, -1, -1, 1], dtype=torch.int8),
        raw_size_logit=torch.tensor([1.0, 0.5, 0.5, float("nan")], dtype=torch.float32),
        raw_order_logit=torch.tensor([-1.0, -1.0, 1.0, float("inf")], dtype=torch.float32),
        raw_limit_logit=torch.tensor([0.0, 0.0, 1.0, float("-inf")], dtype=torch.float32),
        raw_post_logit=torch.tensor([0.0, 0.0, 1.0, float("nan")], dtype=torch.float32),
        raw_sl_logit=torch.tensor([0.0, 0.0, 0.0, float("nan")], dtype=torch.float32),
        raw_tp_logit=torch.tensor([0.0, 0.0, 0.0, float("inf")], dtype=torch.float32),
        agent_states=states_t,
        min_hold_ratios=ratios_t,
    )
    for i, sc in enumerate((d_cd, d_mh, d_max, d_nan)):
        assert int(bd.direction[i].item()) == int(sc.direction)
        assert np.isclose(float(bd.size_pct[i].item()), sc.size_pct, atol=1e-5)
        assert np.isclose(float(bd.sl_atr_mult[i].item()), sc.sl_atr_mult, atol=1e-5)
        assert np.isclose(float(bd.tp_atr_mult[i].item()), sc.tp_atr_mult, atol=1e-5)


def test_enforce_timing_decision_helper() -> None:
    tg = TimingGenes(cooldown_candles=2, min_hold_candles=3, max_hold_candles=5)
    long_dec = AgentDecision(direction=PositionSide.LONG, size_pct=0.5)
    flat_dec = AgentDecision(direction=PositionSide.FLAT, size_pct=0.0)

    assert (
        enforce_timing_decision(long_dec, AccountState(cooldown_remaining=1), tg).direction
        == PositionSide.FLAT
    )
    assert (
        enforce_timing_decision(
            flat_dec, AccountState(position_side=PositionSide.SHORT, hold_candles=2), tg
        ).direction
        == PositionSide.SHORT
    )
    assert (
        enforce_timing_decision(
            long_dec, AccountState(position_side=PositionSide.LONG, hold_candles=5), tg
        ).direction
        == PositionSide.FLAT
    )


def test_hold_norm_float32_boundary_parity_across_all_6_breeds() -> None:
    from evotrade.breeds import create_agent, create_evaluator, random_genome
    from evotrade.core.types import DEFAULT_PAIR_CONSTRAINTS, BreedType
    from evotrade.features import F_MKT

    constraints = DEFAULT_PAIR_CONSTRAINTS["BTC/USDT"]
    win = np.zeros((32, F_MKT), dtype=np.float32)

    tg_1m = TimingGenes(cooldown_candles=0, min_hold_candles=1, max_hold_candles=1_000_000)
    tg_lock = TimingGenes(
        cooldown_candles=0, min_hold_candles=1_000_000, max_hold_candles=1_000_000
    )

    acc_before = AccountState(
        position_side=PositionSide.LONG,
        position_qty=0.01,
        entry_price=50_000.0,
        hold_candles=999_999,
    )
    acc_at_max = AccountState(
        position_side=PositionSide.LONG,
        position_qty=0.01,
        entry_price=50_000.0,
        hold_candles=1_000_000,
    )
    st_before = encode_agent_state(acc_before, tg_1m, current_price=50_000.0, causal_atr=100.0)
    st_adv = np.array([1.0, 0.0, np.float32(1.0 - 1e-6), 0.0, 0.0, 0.0], dtype=np.float32)
    st_at_max = encode_agent_state(acc_at_max, tg_1m, current_price=50_000.0, causal_atr=100.0)

    for breed in BreedType:
        g = random_genome(breed, seed=1)
        g["timing"] = {
            "cooldown_candles": 0,
            "min_hold_candles": 1,
            "max_hold_candles": 1_000_000,
        }
        ag = create_agent(breed, f"hold_parity_{breed.value}", genome=g)
        ev = create_evaluator(breed, device="cpu")
        for st in (st_before, st_adv, st_at_max):
            d = ag.decide(win, st, constraints)
            bd = ev.evaluate_batch(
                [ag], torch.from_numpy(win), torch.from_numpy(st).unsqueeze(0), constraints
            )
            assert int(d.direction) == int(bd.direction[0].item())
            if st is st_at_max:
                assert int(d.direction) == int(PositionSide.FLAT)

        # When min_hold == max_hold == 1_000_000 and hold == 999_999, hold lock must stay LONG
        g_lock = random_genome(breed, seed=2)
        g_lock["timing"] = {
            "cooldown_candles": 0,
            "min_hold_candles": tg_lock.min_hold_candles,
            "max_hold_candles": tg_lock.max_hold_candles,
        }
        ag_lock = create_agent(breed, f"hold_lock_{breed.value}", genome=g_lock)
        d_lock = ag_lock.decide(win, st_before, constraints)
        bd_lock = ev.evaluate_batch(
            [ag_lock],
            torch.from_numpy(win),
            torch.from_numpy(st_before).unsqueeze(0),
            constraints,
        )
        assert int(d_lock.direction) == int(bd_lock.direction[0].item()) == int(PositionSide.LONG)


def test_encode_agent_state_and_batch_scale_invariance_and_nonfinite() -> None:
    tg = TimingGenes(cooldown_candles=4, min_hold_candles=2, max_hold_candles=10)
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])

    # 1) Price scale invariance from sub-dollar (1e-6) up to 1e7
    ref_long = AccountState(
        wallet_balance=100.0,
        equity=100.1,
        position_side=PositionSide.LONG,
        position_qty=1.0,
        entry_price=99.9,
        sl_price=99.8,
        tp_price=100.4,
        hold_candles=3,
    )
    ref_short = AccountState(
        wallet_balance=100.0,
        equity=100.1,
        position_side=PositionSide.SHORT,
        position_qty=1.0,
        entry_price=100.1,
        sl_price=100.2,
        tp_price=99.6,
        hold_candles=4,
    )
    ref_zero_atr_off = AccountState(
        wallet_balance=100.0,
        equity=100.0,
        position_side=PositionSide.LONG,
        position_qty=1.0,
        entry_price=100.0,
        sl_price=99.8,
        tp_price=100.4,
        hold_candles=1,
    )
    ref_zero_atr_eq = AccountState(
        wallet_balance=100.0,
        equity=100.0,
        position_side=PositionSide.LONG,
        position_qty=1.0,
        entry_price=100.0,
        sl_price=100.0,
        tp_price=100.0,
        hold_candles=1,
    )

    s_ref_long = encode_agent_state(ref_long, tg, current_price=100.0, causal_atr=0.1)
    s_ref_short = encode_agent_state(ref_short, tg, current_price=100.0, causal_atr=0.1)
    s_ref_z_off = encode_agent_state(ref_zero_atr_off, tg, current_price=100.0, causal_atr=0.0)
    s_ref_z_eq = encode_agent_state(ref_zero_atr_eq, tg, current_price=100.0, causal_atr=0.0)
    assert np.allclose(s_ref_long[4:], [2.0, 4.0], atol=1e-6)
    assert np.allclose(s_ref_short[4:], [2.0, 4.0], atol=1e-6)

    for price_scale in (1e-8, 1e-6, 1e-3, 1.0, 1e5):
        px = 100.0 * price_scale
        atr = 0.1 * price_scale
        acc_long = AccountState(
            wallet_balance=100.0,
            equity=100.1,
            position_side=PositionSide.LONG,
            position_qty=1.0 / price_scale,
            entry_price=99.9 * price_scale,
            sl_price=99.8 * price_scale,
            tp_price=100.4 * price_scale,
            hold_candles=3,
        )
        acc_short = AccountState(
            wallet_balance=100.0,
            equity=100.1,
            position_side=PositionSide.SHORT,
            position_qty=1.0 / price_scale,
            entry_price=100.1 * price_scale,
            sl_price=100.2 * price_scale,
            tp_price=99.6 * price_scale,
            hold_candles=4,
        )
        acc_z_off = AccountState(
            wallet_balance=100.0,
            equity=100.0,
            position_side=PositionSide.LONG,
            position_qty=1.0 / price_scale,
            entry_price=100.0 * price_scale,
            sl_price=99.8 * price_scale,
            tp_price=100.4 * price_scale,
            hold_candles=1,
        )
        acc_z_eq = AccountState(
            wallet_balance=100.0,
            equity=100.0,
            position_side=PositionSide.LONG,
            position_qty=1.0 / price_scale,
            entry_price=100.0 * price_scale,
            sl_price=100.0 * price_scale,
            tp_price=100.0 * price_scale,
            hold_candles=1,
        )

        np.testing.assert_allclose(
            encode_agent_state(acc_long, tg, current_price=px, causal_atr=atr),
            s_ref_long,
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            encode_agent_state(acc_short, tg, current_price=px, causal_atr=atr),
            s_ref_short,
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            encode_agent_state(acc_z_off, tg, current_price=px, causal_atr=0.0),
            s_ref_z_off,
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            encode_agent_state(acc_z_eq, tg, current_price=px, causal_atr=0.0),
            s_ref_z_eq,
            rtol=1e-5,
            atol=1e-5,
        )

        for dev in devices:
            b_ref = encode_agent_states_batch(
                [ref_long, ref_short], [tg, tg], current_price=100.0, causal_atr=0.1, device=dev
            )
            b_scaled = encode_agent_states_batch(
                [acc_long, acc_short], [tg, tg], current_price=px, causal_atr=atr, device=dev
            )
            torch.testing.assert_close(b_scaled.cpu(), b_ref.cpu(), rtol=1e-5, atol=1e-5)

    # 2) Capital scale invariance below eps=1e-8 (wb=1e-9)
    cap_ref = AccountState(
        wallet_balance=100.0,
        equity=101.0,
        position_side=PositionSide.LONG,
        position_qty=1.0,
        entry_price=99.0,
        sl_price=98.0,
        tp_price=104.0,
        hold_candles=2,
    )
    cap_micro = AccountState(
        wallet_balance=1e-9,
        equity=1.01e-9,
        position_side=PositionSide.LONG,
        position_qty=1e-11,
        entry_price=99.0,
        sl_price=98.0,
        tp_price=104.0,
        hold_candles=2,
    )
    s_cap_ref = encode_agent_state(cap_ref, tg, current_price=100.0, causal_atr=1.0)
    s_cap_micro = encode_agent_state(cap_micro, tg, current_price=100.0, causal_atr=1.0)
    np.testing.assert_allclose(s_cap_micro, s_cap_ref, rtol=1e-5, atol=1e-5)
    for dev in devices:
        b_cap_ref = encode_agent_states_batch(
            [cap_ref], [tg], current_price=100.0, causal_atr=1.0, device=dev
        )
        b_cap_micro = encode_agent_states_batch(
            [cap_micro], [tg], current_price=100.0, causal_atr=1.0, device=dev
        )
        torch.testing.assert_close(b_cap_micro.cpu(), b_cap_ref.cpu(), rtol=1e-5, atol=1e-5)

    # 3) Non-finite inputs produce finite float32 output with zero RuntimeWarnings
    acc_bad = AccountState(
        wallet_balance=float("nan"),
        equity=float("-inf"),
        position_side=PositionSide.LONG,
        position_qty=float("inf"),
        entry_price=float("nan"),
        sl_price=float("inf"),
        tp_price=float("-inf"),
        hold_candles=2,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        s_bad = encode_agent_state(acc_bad, tg, current_price=float("nan"), causal_atr=float("inf"))
        b_bad = encode_agent_states_batch(
            [acc_bad], [tg], current_price=float("nan"), causal_atr=float("inf"), device="cpu"
        )
    assert len(caught) == 0
    assert s_bad.shape == (F_STATE,) and s_bad.dtype == np.float32
    assert np.all(np.isfinite(s_bad))
    assert b_bad.shape == (1, F_STATE) and torch.all(torch.isfinite(b_bad))
