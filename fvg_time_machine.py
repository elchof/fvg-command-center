import glob
import io
import zipfile
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

# ==============================================================================
# 1. CONFIGURACIÓN BASE (FVG 15M + 50% CE + MFE + VARIANTES EN TIME MACHINE)
# ==============================================================================
CONFIG = {
    "default_ticker": "NQ=F",
    "live_period": "10d",
    "interval_15m": "15m",
    "zip_pattern": "HISTDATA_COM_ASCII_*_M1*.zip",
    "resample_rule": "15min",
    "train_ratio": 0.70,            # 70% Train | 30% Unseen
    "entry_depth": 0.50,            # Entrada al 50% (CE / Midpoint del FVG)
    "max_wait_candles": 20,         # Máximo 20 velas de 15m para retesteo
    "rr_ratio": 2.0,                # TP fijo base 1:2 (para estado en vivo)
    "exit_mode": "PARTIAL_2R_TRAILING",        # "FIXED_RR" | "PARTIAL_2R_4R" | "PARTIAL_2R_TRAILING"
    "partial_tp_r": 2.0,            # Cierra 50% en 2R y mueve SL del resto a BE
    "partial_runner_tp_r": 4.0,     # TP del 50% restante en PARTIAL_2R_4R
    "trail_lookback": 3,            # Últimas 3 velas para trailing
    "trail_atr_period": 14,         # Periodo ATR para trailing
    "trail_atr_mult": 0.10,         # Multiplicador ATR (0.10 * ATR)
    "min_fvg_pct": 0.0006,          # Hueco mínimo lógico: 0.06%
    "min_displacement_ratio": 0.35, # Hueco >= 35% del cuerpo de v2
    "sl_buffer_pct": 0.0001,        # Margen mínimo detrás de v1
    "cost_per_trade_r": 0.04,       # Coste (comisión + slippage) en R
    "initial_capital": 10000.0,
    "risk_per_trade_pct": 0.01,
    "mc_simulations": 10000,
    "mc_horizon_trades": 100,
    "run_variant_comparison": True, # Compara variantes automáticamente en Time Machine
}


@dataclass
class Trade:
    symbol: str
    split: str
    variant: str
    direction: str
    session: str
    fvg_time: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    sl_price: float
    tp_price: float
    outcome: str
    r_gross: float
    r_net: float
    candles_waited: int
    duration_candles: int
    mfe_r: float = 0.0
    reached_1r: bool = False
    reached_2r: bool = False
    reached_3r: bool = False
    reached_4r: bool = False


@dataclass
class SetupStatus:
    state: str              # "ENTRY_ACTIVA" o "ESPERANDO_RETESTEO"
    direction: str
    session: str
    fvg_time: pd.Timestamp
    entry_price: float
    sl_price: float
    tp_price: float
    candles_elapsed: int
    candles_left: int
    expires_at: pd.Timestamp
    detail: str


# ==============================================================================
# 2. UTILIDADES DE SESIÓN, ATR Y DETECCIÓN DE FVG
# ==============================================================================
def get_session_ny(ts: pd.Timestamp) -> Optional[str]:
    t = ts.time()
    if pd.Timestamp("02:00").time() <= t <= pd.Timestamp("05:00").time():
        return "LONDON"
    if pd.Timestamp("08:30").time() <= t <= pd.Timestamp("11:30").time():
        return "NY"
    return None


def compute_atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    high = df["High"].values.astype(float)
    low = df["Low"].values.astype(float)
    close = df["Close"].values.astype(float)
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum(
        high - low,
        np.maximum(np.abs(high - prev_close), np.abs(low - prev_close))
    )
    return pd.Series(tr).rolling(period, min_periods=1).mean().values


def detect_fvg_at_index(df: pd.DataFrame, idx: int, cfg: dict) -> Optional[dict]:
    if idx < 2 or idx >= len(df):
        return None

    session = get_session_ny(df.index[idx])
    if session is None:
        return None

    h1, l1 = float(df["High"].iloc[idx - 2]), float(df["Low"].iloc[idx - 2])
    o2, c2 = float(df["Open"].iloc[idx - 1]), float(df["Close"].iloc[idx - 1])
    h3, l3 = float(df["High"].iloc[idx]), float(df["Low"].iloc[idx])

    body_v2 = abs(c2 - o2)
    if body_v2 == 0:
        return None

    depth = cfg["entry_depth"]
    rr = cfg["rr_ratio"]
    buf = cfg["sl_buffer_pct"]

    if l3 > h1 and c2 > o2:
        gap = l3 - h1
        if (gap / c2 >= cfg["min_fvg_pct"]) and (gap / body_v2 >= cfg["min_displacement_ratio"]):
            entry = l3 - (gap * depth)
            sl = l1 * (1.0 - buf)
            risk = entry - sl
            if risk <= 0:
                return None
            return {
                "direction": "LONG",
                "session": session,
                "fvg_time": df.index[idx],
                "entry": entry,
                "sl": sl,
                "tp": entry + (risk * rr),
            }

    if h3 < l1 and c2 < o2:
        gap = l1 - h3
        if (gap / c2 >= cfg["min_fvg_pct"]) and (gap / body_v2 >= cfg["min_displacement_ratio"]):
            entry = h3 + (gap * depth)
            sl = h1 * (1.0 + buf)
            risk = sl - entry
            if risk <= 0:
                return None
            return {
                "direction": "SHORT",
                "session": session,
                "fvg_time": df.index[idx],
                "entry": entry,
                "sl": sl,
                "tp": entry - (risk * rr),
            }

    return None


# ==============================================================================
# 3. DATOS EN VIVO (YFINANCE) Y DETECCIÓN DE ENTRY ACTUAL
# ==============================================================================
def load_live_15m(ticker: str, period: str, interval: str) -> Optional[pd.DataFrame]:
    try:
        df = yf.download(ticker, period=period, interval=interval, progress=False)
        if df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        df = df.tz_convert("America/New_York")
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    except Exception:
        return None


def check_current_setup(df_live: pd.DataFrame, cfg: dict) -> Optional[SetupStatus]:
    n = len(df_live)
    last_idx = n - 1
    max_wait = cfg["max_wait_candles"]
    bar_delta = df_live.index[-1] - df_live.index[-2] if n >= 2 else pd.Timedelta(minutes=15)

    start_search = max(2, last_idx - max_wait)
    active_entry: Optional[SetupStatus] = None
    waiting_retest: Optional[SetupStatus] = None

    for i in range(start_search, last_idx + 1):
        fvg = detect_fvg_at_index(df_live, i, cfg)
        if fvg is None:
            continue

        candles_elapsed = last_idx - i
        if candles_elapsed > max_wait:
            continue

        candles_left = max_wait - candles_elapsed
        expires_at = df_live.index[i] + (bar_delta * max_wait)
        direction = fvg["direction"]
        entry = fvg["entry"]
        sl = fvg["sl"]
        tp = fvg["tp"]

        filled_at: Optional[int] = None
        invalidated_before_fill = False

        for j in range(i + 1, last_idx + 1):
            lj = float(df_live["Low"].iloc[j])
            hj = float(df_live["High"].iloc[j])

            if filled_at is None:
                if direction == "LONG":
                    if lj <= sl:
                        invalidated_before_fill = True
                        break
                    if lj <= entry:
                        filled_at = j
                else:
                    if hj >= sl:
                        invalidated_before_fill = True
                        break
                    if hj >= entry:
                        filled_at = j

            if filled_at is not None:
                if direction == "LONG":
                    hit_sl = lj <= sl
                    hit_tp = hj >= tp
                else:
                    hit_sl = hj >= sl
                    hit_tp = lj <= tp

                if hit_sl or hit_tp:
                    filled_at = -999
                    break

        if invalidated_before_fill or filled_at == -999:
            continue

        if filled_at is not None:
            active_entry = SetupStatus(
                state="ENTRY_ACTIVA",
                direction=direction,
                session=fvg["session"],
                fvg_time=fvg["fvg_time"],
                entry_price=round(entry, 2),
                sl_price=round(sl, 2),
                tp_price=round(tp, 2),
                candles_elapsed=candles_elapsed,
                candles_left=candles_left,
                expires_at=expires_at,
                detail="El precio ya tocó el 50% (CE) del FVG y la operación está abierta."
            )
        else:
            waiting_retest = SetupStatus(
                state="ESPERANDO_RETESTEO",
                direction=direction,
                session=fvg["session"],
                fvg_time=fvg["fvg_time"],
                entry_price=round(entry, 2),
                sl_price=round(sl, 2),
                tp_price=round(tp, 2),
                candles_elapsed=candles_elapsed,
                candles_left=candles_left,
                expires_at=expires_at,
                detail=f"Orden límite pendiente en el 50% (CE). Quedan {candles_left} velas de 15m."
            )

    return active_entry if active_entry is not None else waiting_retest


# ==============================================================================
# 4. MÁQUINA DEL TIEMPO (HISTDATA .ZIP + BACKTEST 70/30 + MFE + VARIANTES)
# ==============================================================================
def find_matching_zips(symbol: str, pattern: str) -> List[str]:
    all_zips = sorted(glob.glob(pattern))
    if not all_zips:
        return []

    clean_sym = symbol.upper().replace("=F", "").replace("=X", "").replace("-", "").replace("/", "").strip()
    if clean_sym:
        matched = [z for z in all_zips if clean_sym in z.upper()]
        if matched:
            return matched

    return all_zips


def load_histdata_zips_to_15m(zip_files: List[str], rule: str) -> Optional[pd.DataFrame]:
    if not zip_files:
        return None

    frames = []
    for zpath in zip_files:
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in zf.namelist():
                if member.lower().endswith((".csv", ".txt")):
                    text = zf.read(member).decode("utf-8", errors="ignore")
                    if not text.strip():
                        continue
                    sep = ";" if ";" in text.splitlines()[0] else ","
                    ncols = len(text.splitlines()[0].split(sep))
                    df_m1 = pd.read_csv(
                        io.StringIO(text),
                        sep=sep,
                        header=None,
                        names=["DateTimeStr", "Open", "High", "Low", "Close", "Volume"][:ncols],
                    )
                    frames.append(df_m1)

    if not frames:
        return None

    df_all_m1 = pd.concat(frames, ignore_index=True)
    df_all_m1["Datetime"] = pd.to_datetime(
        df_all_m1["DateTimeStr"].astype(str).str.strip(), format="%Y%m%d %H%M%S", errors="coerce"
    )
    for col in ["Open", "High", "Low", "Close"]:
        df_all_m1[col] = pd.to_numeric(df_all_m1[col], errors="coerce")

    df_all_m1 = df_all_m1.dropna(subset=["Datetime", "Open", "High", "Low", "Close"])
    df_all_m1 = df_all_m1.set_index("Datetime").sort_index()
    df_all_m1 = df_all_m1[~df_all_m1.index.duplicated(keep="first")]
    df_all_m1.index = df_all_m1.index.tz_localize("Etc/GMT+5").tz_convert("America/New_York")

    return df_all_m1.resample(rule).agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }).dropna()


def run_backtest_segment(
    df: pd.DataFrame,
    symbol: str,
    split_label: str,
    cfg: dict,
    variant_label: str = "A_1_2_FIJO"
) -> List[Trade]:
    highs = df["High"].values.astype(float)
    lows = df["Low"].values.astype(float)
    opens = df["Open"].values.astype(float)
    closes = df["Close"].values.astype(float)
    times = df.index
    atr_arr = compute_atr(df, cfg.get("trail_atr_period", 14))
    exit_mode = cfg.get("exit_mode", "FIXED_RR")

    trades: List[Trade] = []
    n = len(df)
    i = 2

    while i < n - 1:
        v3_time = times[i]
        session = get_session_ny(v3_time)
        if session is None:
            i += 1
            continue

        h1, l1 = highs[i - 2], lows[i - 2]
        o2, c2 = opens[i - 1], closes[i - 1]
        h3, l3 = highs[i], lows[i]
        body_v2 = abs(c2 - o2)

        if body_v2 == 0:
            i += 1
            continue

        direction = None
        entry_price = 0.0
        sl_price = 0.0

        if l3 > h1 and c2 > o2:
            gap = l3 - h1
            if (gap / c2 >= cfg["min_fvg_pct"]) and (gap / body_v2 >= cfg["min_displacement_ratio"]):
                direction = "LONG"
                entry_price = l3 - (gap * cfg["entry_depth"])
                sl_price = l1 * (1.0 - cfg["sl_buffer_pct"])
        elif h3 < l1 and c2 < o2:
            gap = l1 - h3
            if (gap / c2 >= cfg["min_fvg_pct"]) and (gap / body_v2 >= cfg["min_displacement_ratio"]):
                direction = "SHORT"
                entry_price = h3 + (gap * cfg["entry_depth"])
                sl_price = h1 * (1.0 + cfg["sl_buffer_pct"])

        if direction is None:
            i += 1
            continue

        risk = abs(entry_price - sl_price)
        if risk <= 0:
            i += 1
            continue

        tp_price = (
            entry_price + (risk * cfg["rr_ratio"])
            if direction == "LONG"
            else entry_price - (risk * cfg["rr_ratio"])
        )

        filled_idx: Optional[int] = None
        max_search_idx = min(n - 1, i + cfg["max_wait_candles"])

        for j in range(i + 1, max_search_idx + 1):
            if direction == "LONG":
                if lows[j] <= sl_price:
                    break
                if lows[j] <= entry_price:
                    filled_idx = j
                    break
            else:
                if highs[j] >= sl_price:
                    break
                if highs[j] >= entry_price:
                    filled_idx = j
                    break

        if filled_idx is None:
            i += 1
            continue

        best_price = entry_price
        mfe_r = 0.0
        reached_1r = False
        reached_2r = False
        reached_3r = False
        reached_4r = False

        partial_taken = False
        active_sl = sl_price
        p_tp_r = cfg.get("partial_tp_r", 2.0)
        p_run_r = cfg.get("partial_runner_tp_r", 4.0)

        tp_2r_price = entry_price + risk * p_tp_r if direction == "LONG" else entry_price - risk * p_tp_r
        runner_tp = entry_price + risk * p_run_r if direction == "LONG" else entry_price - risk * p_run_r

        outcome = None
        exit_idx = None
        r_gross = 0.0

        for k in range(filled_idx, n):
            high_k = highs[k]
            low_k = lows[k]

            if direction == "LONG":
                best_price = max(best_price, high_k)
                favorable = best_price - entry_price
            else:
                best_price = min(best_price, low_k)
                favorable = entry_price - best_price

            mfe_r = max(mfe_r, favorable / risk)
            if mfe_r >= 1.0:
                reached_1r = True
            if mfe_r >= 2.0:
                reached_2r = True
            if mfe_r >= 3.0:
                reached_3r = True
            if mfe_r >= 4.0:
                reached_4r = True

            if exit_mode == "FIXED_RR":
                hit_sl = (low_k <= sl_price) if direction == "LONG" else (high_k >= sl_price)
                hit_tp = (high_k >= tp_price) if direction == "LONG" else (low_k <= tp_price)
                if hit_sl:
                    outcome, exit_idx, r_gross = "SL", k, -1.0
                    break
                elif hit_tp:
                    outcome, exit_idx, r_gross = "TP", k, cfg["rr_ratio"]
                    break

            elif exit_mode == "PARTIAL_2R_4R":
                if not partial_taken:
                    hit_sl = (low_k <= active_sl) if direction == "LONG" else (high_k >= active_sl)
                    hit_2r = (high_k >= tp_2r_price) if direction == "LONG" else (low_k <= tp_2r_price)
                    if hit_sl:
                        outcome, exit_idx, r_gross = "SL", k, -1.0
                        break
                    if hit_2r:
                        partial_taken = True
                        active_sl = entry_price
                        hit_4r = (high_k >= runner_tp) if direction == "LONG" else (low_k <= runner_tp)
                        if hit_4r:
                            outcome, exit_idx = "TP_FULL", k
                            r_gross = 0.5 * p_tp_r + 0.5 * p_run_r
                            break
                else:
                    hit_be = (low_k <= active_sl) if direction == "LONG" else (high_k >= active_sl)
                    hit_4r = (high_k >= runner_tp) if direction == "LONG" else (low_k <= runner_tp)
                    if hit_be:
                        outcome, exit_idx = "PARTIAL_BE", k
                        r_gross = 0.5 * p_tp_r
                        break
                    if hit_4r:
                        outcome, exit_idx = "TP_FULL", k
                        r_gross = 0.5 * p_tp_r + 0.5 * p_run_r
                        break

            elif exit_mode == "PARTIAL_2R_TRAILING":
                lookback = cfg.get("trail_lookback", 3)
                atr_mult = cfg.get("trail_atr_mult", 0.10)
                atr_k = atr_arr[k]
                win_start = max(0, k - lookback + 1)

                if not partial_taken:
                    hit_sl = (low_k <= active_sl) if direction == "LONG" else (high_k >= active_sl)
                    hit_2r = (high_k >= tp_2r_price) if direction == "LONG" else (low_k <= tp_2r_price)
                    if hit_sl:
                        outcome, exit_idx, r_gross = "SL", k, -1.0
                        break
                    if hit_2r:
                        partial_taken = True
                        active_sl = entry_price
                        if direction == "LONG":
                            trail_cand = np.max(highs[win_start:k + 1]) - atr_mult * atr_k
                            active_sl = max(active_sl, trail_cand)
                        else:
                            trail_cand = np.min(lows[win_start:k + 1]) + atr_mult * atr_k
                            active_sl = min(active_sl, trail_cand)
                else:
                    if direction == "LONG":
                        trail_cand = np.max(highs[win_start:k + 1]) - atr_mult * atr_k
                        active_sl = max(active_sl, trail_cand)
                        if low_k <= active_sl:
                            outcome, exit_idx = "TRAIL_EXIT", k
                            r_gross = 0.5 * p_tp_r + 0.5 * ((active_sl - entry_price) / risk)
                            break
                    else:
                        trail_cand = np.min(lows[win_start:k + 1]) + atr_mult * atr_k
                        active_sl = min(active_sl, trail_cand)
                        if high_k >= active_sl:
                            outcome, exit_idx = "TRAIL_EXIT", k
                            r_gross = 0.5 * p_tp_r + 0.5 * ((entry_price - active_sl) / risk)
                            break

        if outcome is not None and exit_idx is not None:
            r_net = r_gross - cfg["cost_per_trade_r"]

            trades.append(Trade(
                symbol=symbol,
                split=split_label,
                variant=variant_label,
                direction=direction,
                session=session,
                fvg_time=v3_time,
                entry_time=times[filled_idx],
                exit_time=times[exit_idx],
                entry_price=round(entry_price, 5),
                sl_price=round(sl_price, 5),
                tp_price=round(tp_price, 5),
                outcome=outcome,
                r_gross=round(r_gross, 4),
                r_net=round(r_net, 4),
                candles_waited=filled_idx - i,
                duration_candles=exit_idx - filled_idx,
                mfe_r=round(mfe_r, 3),
                reached_1r=reached_1r,
                reached_2r=reached_2r,
                reached_3r=reached_3r,
                reached_4r=reached_4r,
            ))
            i = exit_idx + 1
        else:
            i += 1

    return trades


def compute_metrics_dict(trades: List[Trade], init_cap: float = 10000.0, risk_pct: float = 0.01) -> dict:
    if not trades:
        return {}
    df_t = pd.DataFrame([t.__dict__ for t in trades])
    total = len(df_t)
    wins = df_t[df_t["r_net"] > 0]
    losses = df_t[df_t["r_net"] <= 0]

    win_rate = len(wins) / total * 100.0
    exp_r = df_t["r_net"].mean()
    total_r = df_t["r_net"].sum()
    gross_win = wins["r_net"].sum() if len(wins) > 0 else 0.0
    gross_loss = abs(losses["r_net"].sum()) if len(losses) > 0 else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else float("inf")

    eq = init_cap * np.cumprod(1.0 + df_t["r_net"].values * risk_pct)
    eq = np.insert(eq, 0, init_cap)
    peak = np.maximum.accumulate(eq)
    max_dd = ((peak - eq) / peak).max() * 100.0

    r1 = df_t["reached_1r"].mean() * 100.0
    r2 = df_t["reached_2r"].mean() * 100.0
    r3 = df_t["reached_3r"].mean() * 100.0
    r4 = df_t["reached_4r"].mean() * 100.0
    rev_2r_sl = ((df_t["reached_2r"]) & (df_t["r_net"] < 0)).mean() * 100.0

    return {
        "trades": total,
        "win_rate": win_rate,
        "exp_r": exp_r,
        "total_r": total_r,
        "pf": pf,
        "max_dd": max_dd,
        "mfe_med": df_t["mfe_r"].median(),
        "r1": r1,
        "r2": r2,
        "r3": r3,
        "r4": r4,
        "rev_2r_sl": rev_2r_sl,
    }


def summarize_segment(name: str, trades: List[Trade]):
    if not trades:
        print(f"{name}: Sin operaciones.")
        return
    m = compute_metrics_dict(trades)
    print(
        f"[{name}] Trades: {m['trades']} | WR: {m['win_rate']:.1f}% | Exp: {m['exp_r']:+.3f}R | "
        f"PF: {m['pf']:.2f} | MaxDD: {m['max_dd']:.1f}% | "
        f"Reach 1R/2R/3R/4R: {m['r1']:.1f}%/{m['r2']:.1f}%/{m['r3']:.1f}%/{m['r4']:.1f}% | "
        f"2R->SL: {m['rev_2r_sl']:.1f}%"
    )


def run_variant_benchmark(df_train: pd.DataFrame, df_unseen: pd.DataFrame, symbol: str, base_cfg: dict) -> List[Trade]:
    variants = [
        ("A_1_2_FIJO",      {"exit_mode": "PARTIAL_2R_TRAILING", "rr_ratio": 2.0}),
        ("B_1_3_FIJO",      {"exit_mode": "PARTIAL_2R_TRAILING", "rr_ratio": 3.0}),
        ("C_1_4_FIJO",      {"exit_mode": "PARTIAL_2R_TRAILING", "rr_ratio": 4.0}),
        ("D_50_2R_50_4R",   {"exit_mode": "PARTIAL_2R_4R", "partial_tp_r": 2.0, "partial_runner_tp_r": 4.0}),
        ("E_50_2R_TRAIL",   {"exit_mode": "PARTIAL_2R_TRAILING", "partial_tp_r": 2.0}),
    ]

    print("=" * 105)
    print("📊 COMPARATIVA DE VARIANTES EN MÁQUINA DEL TIEMPO (MFE + EXPECTANCY NETA + DRAWDOWN)")
    print("-" * 105)
    header = (
        f"{'Variante':<16} | {'Split':<6} | {'Trades':>6} | {'WR%':>6} | {'Exp(R)':>8} | "
        f"{'Tot(R)':>8} | {'PF':>5} | {'MaxDD%':>7} | {'2R/3R/4R %':<17}"
    )
    print(header)
    print("-" * 105)

    all_variant_trades: List[Trade] = []
    base_unseen_exp = None
    best_candidate = None

    for v_name, overrides in variants:
        v_cfg = {**base_cfg, **overrides}
        tr_train = run_backtest_segment(df_train, symbol, "TRAIN", v_cfg, variant_label=v_name)
        tr_unseen = run_backtest_segment(df_unseen, symbol, "UNSEEN", v_cfg, variant_label=v_name)
        all_variant_trades.extend(tr_train + tr_unseen)

        for sp_label, tr_list in [("TRAIN", tr_train), ("UNSEEN", tr_unseen)]:
            m = compute_metrics_dict(tr_list, base_cfg["initial_capital"], base_cfg["risk_per_trade_pct"])
            if not m:
                continue
            reach_str = f"{m['r2']:.0f}/{m['r3']:.0f}/{m['r4']:.0f}"
            print(
                f"{v_name:<16} | {sp_label:<6} | {m['trades']:>6} | {m['win_rate']:>5.1f}% | "
                f"{m['exp_r']:>+7.3f}R | {m['total_r']:>+7.1f}R | {m['pf']:>5.2f} | "
                f"{m['max_dd']:>6.1f}% | {reach_str:<17}"
            )
            if sp_label == "UNSEEN":
                if v_name == "A_1_2_FIJO":
                    base_unseen_exp = m["exp_r"]
                    base_unseen_dd = m["max_dd"]
                elif base_unseen_exp is not None:
                    tr_m = compute_metrics_dict(tr_train, base_cfg["initial_capital"], base_cfg["risk_per_trade_pct"])
                    if tr_m and tr_m["exp_r"] > 0 and m["exp_r"] > base_unseen_exp and m["max_dd"] <= base_unseen_dd * 1.15:
                        if best_candidate is None or m["exp_r"] > best_candidate[1]["exp_r"]:
                            best_candidate = (v_name, m)

    print("-" * 105)
    if best_candidate is not None:
        print(
            f"✅ RECOMENDACIÓN TIME MACHINE: '{best_candidate[0]}' supera a 1:2 en UNSEEN "
            f"(Exp: {best_candidate[1]['exp_r']:+.3f}R vs {base_unseen_exp:+.3f}R, MaxDD: {best_candidate[1]['max_dd']:.1f}%)."
        )
    else:
        print("🛡️ RECOMENDACIÓN TIME MACHINE: Mantener 'A_1_2_FIJO' (ninguna variante supera a 1:2 en UNSEEN sin inflar el DD).")

    return all_variant_trades


def print_command_center_for_active_entry(r_samples: np.ndarray, cfg: dict):
    if len(r_samples) < 10:
        print("⚠️ No hay suficiente histórico de trades para calcular el Command Center.")
        return

    rng = np.random.default_rng(seed=42)
    n_sims = cfg["mc_simulations"]
    horizon = cfg["mc_horizon_trades"]
    init_cap = cfg["initial_capital"]
    risk_pct = cfg["risk_per_trade_pct"]

    sampled = rng.choice(r_samples, size=(n_sims, horizon), replace=True)
    is_tp = (sampled > 0).astype(np.float64)

    tp_pct = is_tp.mean(axis=1) * 100.0
    sl_pct = 100.0 - tp_pct

    eq = init_cap * np.cumprod(1.0 + sampled * risk_pct, axis=1)
    eq = np.hstack([np.full((n_sims, 1), init_cap), eq])
    peak = np.maximum.accumulate(eq, axis=1)
    dd = ((peak - eq) / peak).max(axis=1) * 100.0

    print("-" * 76)
    print(f"🎛️  COMMAND CENTER ({n_sims:,} x {horizon} TRADES)")
    print("-" * 76)
    print(f"Prob. media tocar TP  : {tp_pct.mean():.2f}%  (IC 90%: {np.percentile(tp_pct, 5):.1f}% - {np.percentile(tp_pct, 95):.1f}%)")
    print(f"Prob. media tocar SL  : {sl_pct.mean():.2f}%  (IC 90%: {np.percentile(sl_pct, 5):.1f}% - {np.percentile(sl_pct, 95):.1f}%)")
    print(f"Prob. acabar beneficio: {(eq[:, -1] > init_cap).mean() * 100:.2f}%  |  Prob. DD >= 20%: {(dd >= 20.0).mean() * 100:.2f}%")
    print(f"Pesimista (P5)        : ${np.percentile(eq[:, -1], 5):,.2f}  | Max DD P95: {np.percentile(dd, 95):.2f}%")
    print(f"Mediano   (P50)       : ${np.percentile(eq[:, -1], 50):,.2f}  | Max DD P50: {np.percentile(dd, 50):.2f}%")
    print(f"Optimista (P95)       : ${np.percentile(eq[:, -1], 95):,.2f}  | Max DD P5 : {np.percentile(dd, 5):.2f}%")


# ==============================================================================
# 5. FLUJO PRINCIPAL
# ==============================================================================
def run_all(cfg: dict):
    user_input = input(f"Introduce el símbolo en vivo (Enter para '{cfg['default_ticker']}'): ").strip().upper()
    symbol = user_input if user_input else cfg["default_ticker"]

    # 1) Revisar estado actual con yfinance
    df_live = load_live_15m(symbol, cfg["live_period"], cfg["interval_15m"])
    setup: Optional[SetupStatus] = None

    print("=" * 76)
    if df_live is not None and len(df_live) >= 3:
        last_ts = df_live.index[-1]
        last_close = float(df_live["Close"].iloc[-1])
        setup = check_current_setup(df_live, cfg)

        print(f"📡 ESTADO ACTUAL ({symbol} | 15m) — Vela: {last_ts} | Precio: {last_close:.2f}")
        print("-" * 76)
        if setup is None:
            print("NO HAY ENTRY NI SETUP ACTIVO EN ESTE MOMENTO.")
        elif setup.state == "ENTRY_ACTIVA":
            print(f"▶ ENTRY ACTIVA ({setup.direction} | Sesión {setup.session} | FVG: {setup.fvg_time})")
            print(f"  Entry (50% CE) : {setup.entry_price:.2f}")
            print(f"  Stop Loss      : {setup.sl_price:.2f}")
            print(f"  Take Profit    : {setup.tp_price:.2f} (1:2)")
            print(f"  Nota           : {setup.detail}")
        else:
            print(f"⏳ ESPERANDO RETESTEO ({setup.direction} | Sesión {setup.session} | FVG: {setup.fvg_time})")
            print(f"  Entry (50% CE) : {setup.entry_price:.2f}")
            print(f"  Stop Loss      : {setup.sl_price:.2f}")
            print(f"  Take Profit    : {setup.tp_price:.2f} (1:2)")
            print(f"  Nota           : {setup.detail}")
    else:
        print(f"⚠️ No se pudieron obtener datos en vivo para '{symbol}'.")

    # 2) Máquina del tiempo si hay archivos .zip de HistData presentes
    zip_files = find_matching_zips(symbol, cfg["zip_pattern"])
    df_hist = load_histdata_zips_to_15m(zip_files, cfg["resample_rule"])

    trades_unseen: List[Trade] = []
    if df_hist is not None and len(df_hist) >= 100:
        split_idx = int(len(df_hist) * cfg["train_ratio"])
        df_train = df_hist.iloc[:split_idx]
        df_unseen = df_hist.iloc[split_idx:]

        trades_train = run_backtest_segment(df_train, symbol, "TRAIN", cfg, variant_label="A_1_2_FIJO")
        trades_unseen = run_backtest_segment(df_unseen, symbol, "UNSEEN", cfg, variant_label="A_1_2_FIJO")

        print("=" * 76)
        print(f"⏱️  MÁQUINA DEL TIEMPO BASE 1:2 ({len(zip_files)} zip(s) | {len(df_hist):,} velas 15m)")
        print("-" * 76)
        summarize_segment("TRAMO 70% (TRAIN) ", trades_train)
        summarize_segment("TRAMO 30% (UNSEEN)", trades_unseen)

        all_trades = trades_train + trades_unseen
        if all_trades:
            safe_sym = symbol.replace("=", "_").replace("/", "_")
            out_csv = f"backtest_fvg_{safe_sym}_split.csv"
            pd.DataFrame([t.__dict__ for t in all_trades]).to_csv(out_csv, index=False)
            print(f"📁 Guardado base 1:2 (con MFE): {out_csv}")

        if cfg.get("run_variant_comparison", True):
            variant_trades = run_variant_benchmark(df_train, df_unseen, symbol, cfg)
            if variant_trades:
                safe_sym = symbol.replace("=", "_").replace("/", "_")
                out_var_csv = f"backtest_fvg_{safe_sym}_variants.csv"
                pd.DataFrame([t.__dict__ for t in variant_trades]).to_csv(out_var_csv, index=False)
                print(f"📁 Guardado comparativa variantes: {out_var_csv}")
    else:
        print("=" * 76)
        print("ℹ️ Sin archivos .zip de HistData en la carpeta: se omite Máquina del Tiempo.")

    # 3) Command Center solo si hay ENTRY ACTIVA
    if setup is not None and setup.state == "ENTRY_ACTIVA":
        if trades_unseen:
            r_samples = np.array([t.r_net for t in trades_unseen], dtype=np.float64)
        elif df_live is not None and len(df_live) >= 50:
            live_trades = run_backtest_segment(df_live, symbol, "LIVE", cfg)
            r_samples = np.array([t.r_net for t in live_trades], dtype=np.float64)
        else:
            r_samples = np.array([], dtype=np.float64)

        print_command_center_for_active_entry(r_samples, cfg)

    print("=" * 76)


if __name__ == "__main__":
    run_all(CONFIG)

