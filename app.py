import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import os
import json

from indicators import add_all_indicators
from strategy import (
    soxl_s1_stable_strategy,
    soxl_s2_rsi_strategy,
    soxl_s3_trend_strategy,
    soxl_s5_macd_reversal_strategy,
    soxl_s19_surge_strategy,
    soxl_s23_drop_rebound_strategy,
    soxl_s24_trend_rebound_strategy,
    run_backtest,
)

pio.templates.default = "plotly_white"

PARAMS_FILE = "strategy_params.json"


def load_params():
    if os.path.exists(PARAMS_FILE):
        with open(PARAMS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_params_to_file(params):
    with open(PARAMS_FILE, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)


def get_param(key: str, default):
    """session_state에서 파라미터 값을 가져옵니다. 없으면 기본값을 사용합니다."""
    return st.session_state.get(key, default)


def apply_korean_font(fig):
    fig.update_layout(font=dict(family="Noto Sans KR, Arial, sans-serif"))
    return fig


st.set_page_config(
    page_title="주식 기술적 분석 및 백테스팅 대시보드",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;700&display=swap');
    html, body, [class*="css"]  {
        font-family: 'Noto Sans KR', sans-serif !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📈 주식 기술적 분석 및 매매 전략 대시보드")
st.markdown("5분봉 OHLCV 데이터 기반 시각화 및 백테스팅 분석 (S1 안정형 · S2 RSI 과매도 · S3 상승 전환 통합)")

with st.sidebar:
    st.header("⚡ 분석 설정")

    default_path = "/home/jodok79/stock/soxl-20230103-20261204.ohlcv-5m.csv"
    csv_path = st.text_input("CSV 파일 경로", value=default_path)

    st.subheader("필터")
    use_date_filter = st.checkbox("날짜 범위 필터링", value=False)

    st.subheader("기술적 지표")
    show_ma = st.checkbox("이동평균선 (MA)", value=True)
    show_bollinger = st.checkbox("볼린저 밴드", value=True)
    show_rsi = st.checkbox("RSI", value=True)
    show_macd = st.checkbox("MACD", value=True)

    st.subheader("백테스팅 전략")
    strategy_choice = st.selectbox(
        "전략 선택",
        [
            "SOXL S1 안정형 (Ver0.7)",
            "SOXL S2 RSI 과매도 (최적화)",
            "SOXL S3 상승 전환 (최적화)",
            "SOXL S5 MACD 급락 반등 (스윙)",
            "SOXL S19 MA1920 급등·수렴 (스윙)",
            "SOXL S23 저점 이탈 반등 (스윙)",
            "SOXL S24 상승 추세 저점 갱신 반등 (스윙)",
        ],
    )
    initial_capital = st.number_input("초기 자본 ($)", value=5000, step=1000)
    commission = st.number_input("편도 수수료 (소수점)", value=0.0005, step=0.0005, format="%.4f")

    # S1 파라미터
    if strategy_choice == "SOXL S1 안정형 (Ver0.7)":
        with st.expander("🛠️ S1 안정형 파라미터", expanded=False):
            s1_ma50_gap = st.number_input("MA50 이격 하락률 (%)", value=get_param("S1_ma50_gap", 2.0), key="S1_ma50_gap", min_value=0.1, step=0.5) / 100
            s1_ma240_gap = st.number_input("MA240 이격 하락률 (%)", value=get_param("S1_ma240_gap", 6.0), key="S1_ma240_gap", min_value=0.5, step=1.0) / 100
            s1_pvlow_reb = st.number_input("피벗저점 반등률 (%)", value=get_param("S1_pvlow_reb", 3.0), key="S1_pvlow_reb", min_value=0.1, step=0.5) / 100
            s1_tp_pct = st.number_input("S1 익절 (%)", value=get_param("S1_tp_pct", 15.0), key="S1_tp_pct", min_value=1.0, step=1.0) / 100
            s1_sl_pct = st.number_input("S1 손절 (%)", value=get_param("S1_sl_pct", 20.0), key="S1_sl_pct", min_value=1.0, step=1.0) / 100
            s1_req_p240 = st.checkbox("240익절 수익 구간 한정", value=get_param("S1_req_p240", True), key="S1_req_p240")
    else:
        s1_ma50_gap = get_param("S1_ma50_gap", 0.02)
        s1_ma240_gap = get_param("S1_ma240_gap", 0.06)
        s1_pvlow_reb = get_param("S1_pvlow_reb", 0.03)
        s1_tp_pct = get_param("S1_tp_pct", 0.15)
        s1_sl_pct = get_param("S1_sl_pct", 0.20)
        s1_req_p240 = get_param("S1_req_p240", True)

    # S2 파라미터
    if strategy_choice == "SOXL S2 RSI 과매도 (최적화)":
        with st.expander("🛠️ S2 RSI 과매도 파라미터", expanded=False):
            s2_rsi_thresh = st.number_input("1단계 RSI 기준 (<)", value=get_param("S2_rsi_thresh", 11.0), key="S2_rsi_thresh", min_value=5.0, max_value=30.0, step=1.0)
            s2_tp_pct = st.number_input("S2 익절 (%)", value=get_param("S2_tp_pct", 5.0), key="S2_tp_pct", min_value=1.0, step=1.0) / 100
            s2_sl_pct = st.number_input("S2 손절 (%)", value=get_param("S2_sl_pct", 5.0), key="S2_sl_pct", min_value=1.0, step=1.0) / 100
            s2_1bar_stop = st.checkbox("1봉 즉시 손절 사용", value=get_param("S2_1bar_stop", True), key="S2_1bar_stop")
    else:
        s2_rsi_thresh = get_param("S2_rsi_thresh", 11.0)
        s2_tp_pct = get_param("S2_tp_pct", 0.05)
        s2_sl_pct = get_param("S2_sl_pct", 0.05)
        s2_1bar_stop = get_param("S2_1bar_stop", True)

    # S3 파라미터
    if strategy_choice == "SOXL S3 상승 전환 (최적화)":
        with st.expander("🛠️ S3 상승 전환 파라미터", expanded=False):
            s3_sl_pct = st.number_input("S3 무조건 손절 (%)", value=get_param("S3_sl_pct", 7.0), key="S3_sl_pct", min_value=1.0, max_value=20.0, step=1.0) / 100
    else:
        s3_sl_pct = get_param("S3_sl_pct", 0.07)

    # S5 파라미터
    if strategy_choice == "SOXL S5 MACD 급락 반등 (스윙)":
        with st.expander("🛠️ S5 MACD 급락 반등 파라미터", expanded=False):
            s5_macd_thresh = st.number_input("MACD 급락 임계 (곱 / close <)", value=get_param("S5_macd_thresh", -0.02), key="S5_macd_thresh", min_value=-0.10, max_value=0.0, step=0.01, format="%.2f")
            s5_stoch_d = st.number_input("Stoch D 과매도 기준 (≤)", value=get_param("S5_stoch_d", 35.0), key="S5_stoch_d", min_value=10.0, max_value=50.0, step=5.0)
            s5_pvlow_bars = st.number_input("피벗 로우 경과 봉수 (≤)", value=get_param("S5_pvlow_bars", 50), key="S5_pvlow_bars", min_value=10, max_value=200, step=10)
            s5_pvlow_drop = st.number_input("피벗 로우 대비 하락률 (%)", value=get_param("S5_pvlow_drop", 5.0), key="S5_pvlow_drop", min_value=1.0, max_value=20.0, step=1.0) / 100
            s5_tp = st.number_input("S5 목표가 익절 (%)", value=get_param("S5_tp", 25.0), key="S5_tp", min_value=5.0, max_value=50.0, step=5.0) / 100
            s5_sl = st.number_input("S5 손절 (%)", value=get_param("S5_sl", 7.0), key="S5_sl", min_value=1.0, max_value=20.0, step=1.0) / 100
            s5_protect = st.number_input("S5 수익반납 기준 (%)", value=get_param("S5_protect", 10.0), key="S5_protect", min_value=3.0, max_value=20.0, step=1.0) / 100
            s5_early = st.number_input("S5 단기손절 범위 (봉)", value=get_param("S5_early", 2), key="S5_early", min_value=1, max_value=10, step=1)
    else:
        s5_macd_thresh = get_param("S5_macd_thresh", -0.02)
        s5_stoch_d = get_param("S5_stoch_d", 35.0)
        s5_pvlow_bars = get_param("S5_pvlow_bars", 50)
        s5_pvlow_drop = get_param("S5_pvlow_drop", 0.05)
        s5_tp = get_param("S5_tp", 0.25)
        s5_sl = get_param("S5_sl", 0.07)
        s5_protect = get_param("S5_protect", 0.10)
        s5_early = get_param("S5_early", 2)

    # S19 파라미터
    if strategy_choice == "SOXL S19 MA1920 급등·수렴 (스윙)":
        with st.expander("🛠️ S19 MA1920 급등·수렴 파라미터", expanded=False):
            s19_tp_short = st.number_input("S19 단기 익절 (%)", value=get_param("S19_tp_short", 1.5), key="S19_tp_short", min_value=0.5, max_value=5.0, step=0.5) / 100
            s19_tp_long = st.number_input("S19 장기 익절 (%)", value=get_param("S19_tp_long", 12.0), key="S19_tp_long", min_value=5.0, max_value=30.0, step=1.0) / 100
            s19_sl = st.number_input("S19 손절 (%)", value=get_param("S19_sl", 3.0), key="S19_sl", min_value=1.0, max_value=10.0, step=0.5) / 100
            s19_short_dur = st.number_input("S19 단기/장기 구분 봉수", value=get_param("S19_short_dur", 10), key="S19_short_dur", min_value=5, max_value=30, step=1)
    else:
        s19_tp_short = get_param("S19_tp_short", 0.015)
        s19_tp_long = get_param("S19_tp_long", 0.12)
        s19_sl = get_param("S19_sl", 0.03)
        s19_short_dur = get_param("S19_short_dur", 10)

    # S23 파라미터
    if strategy_choice == "SOXL S23 저점 이탈 반등 (스윙)":
        with st.expander("🛠️ S23 저점 이탈 반등 파라미터", expanded=False):
            s23_tp = st.number_input("S23 목표 익절 (%)", value=get_param("S23_tp", 3.5), key="S23_tp", min_value=1.0, max_value=10.0, step=0.5) / 100
            s23_sl = st.number_input("S23 손절 (%)", value=get_param("S23_sl", 3.0), key="S23_sl", min_value=1.0, max_value=10.0, step=0.5) / 100
            s23_rebound = st.number_input("S23 반등 평 확인 (%)", value=get_param("S23_rebound", 0.5), key="S23_rebound", min_value=0.1, max_value=2.0, step=0.1) / 100
            s23_max_dur_3pct = st.number_input("S23 3% 조건부 최대 봉수", value=get_param("S23_max_dur_3pct", 30), key="S23_max_dur_3pct", min_value=10, max_value=100, step=5)
    else:
        s23_tp = get_param("S23_tp", 0.035)
        s23_sl = get_param("S23_sl", 0.03)
        s23_rebound = get_param("S23_rebound", 0.005)
        s23_max_dur_3pct = get_param("S23_max_dur_3pct", 30)

    # S24 파라미터
    if strategy_choice == "SOXL S24 상승 추세 저점 갱신 반등 (스윙)":
        with st.expander("🛠️ S24 상승 추세 저점 갱신 반등 파라미터", expanded=False):
            s24_tp = st.number_input("S24 목표 익절 (%)", value=get_param("S24_tp", 25.0), key="S24_tp", min_value=5.0, max_value=50.0, step=5.0) / 100
            s24_sl = st.number_input("S24 손절 (%)", value=get_param("S24_sl", 15.0), key="S24_sl", min_value=5.0, max_value=30.0, step=5.0) / 100
            s24_rebound = st.number_input("S24 반등 평 확인 (%)", value=get_param("S24_rebound", 1.0), key="S24_rebound", min_value=0.1, max_value=5.0, step=0.5) / 100
            s24_max_dur_5pct = st.number_input("S24 5% 조건부 최대 봉수", value=get_param("S24_max_dur_5pct", 50), key="S24_max_dur_5pct", min_value=10, max_value=100, step=5)
            s24_max_dur_3pct = st.number_input("S24 3% 조건부 최대 봉수", value=get_param("S24_max_dur_3pct", 30), key="S24_max_dur_3pct", min_value=10, max_value=100, step=5)
    else:
        s24_tp = get_param("S24_tp", 0.25)
        s24_sl = get_param("S24_sl", 0.15)
        s24_rebound = get_param("S24_rebound", 0.01)
        s24_max_dur_5pct = get_param("S24_max_dur_5pct", 50)
        s24_max_dur_3pct = get_param("S24_max_dur_3pct", 30)

    # 파라미터 저장/불러오기
    st.divider()
    st.subheader("파라미터 관리")
    col_save, col_load, col_reset = st.columns(3)

    with col_save:
        if st.button("💾 저장", use_container_width=True):
            params_to_save = {}
            if strategy_choice == "SOXL S1 안정형 (Ver0.7)":
                params_to_save["S1"] = {
                    "ma50_gap": round(s1_ma50_gap, 4),
                    "ma240_gap": round(s1_ma240_gap, 4),
                    "pvlow_reb": round(s1_pvlow_reb, 4),
                    "tp_pct": round(s1_tp_pct, 4),
                    "sl_pct": round(s1_sl_pct, 4),
                    "req_p240": bool(s1_req_p240),
                }
            elif strategy_choice == "SOXL S2 RSI 과매도 (최적화)":
                params_to_save["S2"] = {
                    "rsi_thresh": round(s2_rsi_thresh, 2),
                    "tp_pct": round(s2_tp_pct, 4),
                    "sl_pct": round(s2_sl_pct, 4),
                    "1bar_stop": bool(s2_1bar_stop),
                }
            elif strategy_choice == "SOXL S3 상승 전환 (최적화)":
                params_to_save["S3"] = {
                    "sl_pct": round(s3_sl_pct, 4),
                }
            elif strategy_choice == "SOXL S5 MACD 급락 반등 (스윙)":
                params_to_save["S5"] = {
                    "macd_thresh": round(s5_macd_thresh, 4),
                    "stoch_d": round(s5_stoch_d, 2),
                    "pvlow_bars": int(s5_pvlow_bars),
                    "pvlow_drop": round(s5_pvlow_drop, 4),
                    "tp": round(s5_tp, 4),
                    "sl": round(s5_sl, 4),
                    "protect": round(s5_protect, 4),
                    "early": int(s5_early),
                }
            elif strategy_choice == "SOXL S19 MA1920 급등·수렴 (스윙)":
                params_to_save["S19"] = {
                    "tp_short": round(s19_tp_short, 4),
                    "tp_long": round(s19_tp_long, 4),
                    "sl": round(s19_sl, 4),
                    "short_dur": int(s19_short_dur),
                }
            elif strategy_choice == "SOXL S23 저점 이탈 반등 (스윙)":
                params_to_save["S23"] = {
                    "tp": round(s23_tp, 4),
                    "sl": round(s23_sl, 4),
                    "rebound": round(s23_rebound, 4),
                    "max_dur_3pct": int(s23_max_dur_3pct),
                }
            elif strategy_choice == "SOXL S24 상승 추세 저점 갱신 반등 (스윙)":
                params_to_save["S24"] = {
                    "tp": round(s24_tp, 4),
                    "sl": round(s24_sl, 4),
                    "rebound": round(s24_rebound, 4),
                    "max_dur_5pct": int(s24_max_dur_5pct),
                    "max_dur_3pct": int(s24_max_dur_3pct),
                }

            saved = load_params()
            saved.update(params_to_save)
            save_params_to_file(saved)
            st.success("파라미터가 저장되었습니다!")

    with col_load:
        if st.button("🔄 불러오기", use_container_width=True):
            saved = load_params()
            if not saved:
                st.warning("저장된 파라미터가 없습니다.")
            else:
                for strat_key, vals in saved.items():
                    for pkey, pval in vals.items():
                        st.session_state[f"{strat_key}_{pkey}"] = pval
                st.success("파라미터를 불러왔습니다! 적용을 위해 페이지가 새로고침됩니다.")
                st.rerun()

    with col_reset:
        if st.button("🔄 초기화", use_container_width=True):
            for key in list(st.session_state.keys()):
                if key.startswith(("S1_", "S2_", "S3_", "S5_", "S19_", "S23_", "S24_")):
                    del st.session_state[key]
            if os.path.exists(PARAMS_FILE):
                os.remove(PARAMS_FILE)
            st.success("파라미터가 초기화되었습니다! 적용을 위해 페이지가 새로고침됩니다.")
            st.rerun()

def load_and_prepare_data(path: str):
    """CSV를 로드하고 전체 구간에 대해 지표를 사전 계산하여 워밍업 손실을 방지합니다."""
    df = pd.read_csv(path)
    df["ts_event"] = pd.to_datetime(df["ts_event"], utc=True)
    df = df.sort_values("ts_event").reset_index(drop=True)
    df = add_all_indicators(df)
    return df


if not os.path.exists(csv_path):
    st.error(f"파일을 찾을 수 없습니다: {csv_path}")
    st.stop()

# 지표 수정 후 캐시 초기화를 위한 버튼
if st.sidebar.button("❗ 지표 캐시 초기화"):
    st.cache_data.clear()
    st.rerun()

full_df = load_and_prepare_data(csv_path)
symbol_name = str(full_df["symbol"].iloc[0]) if "symbol" in full_df.columns and not full_df.empty else "STOCK"

# 날짜 필터링 (기본: 최근 3년 — MA1920 워밍업 구간 확보)
min_date = full_df["ts_event"].min()
max_date = full_df["ts_event"].max()
default_start = max(min_date, max_date - pd.Timedelta(days=365 * 3))

if use_date_filter:
    date_range = st.sidebar.date_input(
        "날짜 범위",
        [default_start.date(), max_date.date()],
        min_value=min_date.date(),
        max_value=max_date.date(),
    )
    if len(date_range) == 2:
        start_ts = pd.Timestamp(date_range[0], tz="UTC")
        end_ts = pd.Timestamp(date_range[1], tz="UTC") + pd.Timedelta(days=1)
        df = full_df[(full_df["ts_event"] >= start_ts) & (full_df["ts_event"] < end_ts)].reset_index(drop=True)
    else:
        df = full_df[full_df["ts_event"] >= default_start].reset_index(drop=True)
else:
    df = full_df.copy()

if df.empty:
    st.warning("선택한 날짜 범위에 데이터가 없습니다. 날짜 범위를 다시 설정해 주세요.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["📉 주가 차트", "📊 기술적 분석", "💰 백테스팅 & 전략"])

# 탭 1: 주가 차트
with tab1:
    st.subheader(f"{symbol_name} 캔들스틱 차트")

    col1, col2, col3, col4, col5 = st.columns(5)
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest
    change = latest["close"] - prev["close"]
    change_pct = change / prev["close"] * 100 if prev["close"] != 0 else 0

    latest_date = latest["ts_event"].date()
    day_df = df[df["ts_event"].dt.date == latest_date]

    col1.metric("현재가", f"${latest['close']:.2f}", f"{change:+.2f} ({change_pct:+.2f}%)")
    col2.metric("고가 (당일)", f"${day_df['high'].max():.2f}")
    col3.metric("저가 (당일)", f"${day_df['low'].min():.2f}")
    col4.metric("거래량 (당일)", f"{int(day_df['volume'].sum()):,}")
    col5.metric("데이터 개수", f"{len(df):,} 바")

    plot_df = df.tail(2000) if len(df) > 5000 else df
    if len(df) > 5000:
        st.caption(f"⚡ 빠른 차트 렌더링을 위해 최근 2,000개 봉을 표시합니다. (전체 {len(df):,}개 봉은 백테스팅에 모두 반영됨)")

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=plot_df["ts_event"],
            open=plot_df["open"],
            high=plot_df["high"],
            low=plot_df["low"],
            close=plot_df["close"],
            name=symbol_name,
        )
    )

    if show_ma:
        fig.add_trace(go.Scatter(x=plot_df["ts_event"], y=plot_df["MA50"], mode="lines", name="MA50", line=dict(color="blue", width=1)))
        fig.add_trace(go.Scatter(x=plot_df["ts_event"], y=plot_df["MA240"], mode="lines", name="MA240", line=dict(color="orange", width=1.2)))
        fig.add_trace(go.Scatter(x=plot_df["ts_event"], y=plot_df["MA480"], mode="lines", name="MA480", line=dict(color="red", width=1.2)))

    if show_bollinger:
        fig.add_trace(go.Scatter(x=plot_df["ts_event"], y=plot_df["BB_Upper"], mode="lines", name="BB Upper", line=dict(color="rgba(0,128,0,0.5)", width=1)))
        fig.add_trace(go.Scatter(x=plot_df["ts_event"], y=plot_df["BB_Lower"], mode="lines", name="BB Lower", line=dict(color="rgba(0,128,0,0.5)", width=1), fill="tonexty", fillcolor="rgba(0,128,0,0.05)"))

    fig.update_layout(
        title=f"{symbol_name} 캔들스틱 차트",
        xaxis_title="시간",
        yaxis_title="가격 ($)",
        xaxis_rangeslider_visible=False,
        height=600,
        template="plotly_white",
    )
    apply_korean_font(fig)
    st.plotly_chart(fig, use_container_width=True)

# 탭 2: 기술적 분석
with tab2:
    st.subheader("기술적 지표 분석")
    ind_df = df.tail(2000) if len(df) > 5000 else df

    if show_rsi:
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=ind_df["ts_event"], y=ind_df["RSI"], mode="lines", name="RSI", line=dict(color="blue", width=1)))
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="과매수 (70)")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="과매도 (30)")
        fig_rsi.update_layout(title="RSI (Relative Strength Index)", xaxis_title="시간", yaxis_title="RSI", height=300, template="plotly_white")
        apply_korean_font(fig_rsi)
        st.plotly_chart(fig_rsi, use_container_width=True)

    if show_macd:
        fig_macd = go.Figure()
        fig_macd.add_trace(go.Scatter(x=ind_df["ts_event"], y=ind_df["MACD"], mode="lines", name="MACD", line=dict(color="blue", width=1)))
        fig_macd.add_trace(go.Scatter(x=ind_df["ts_event"], y=ind_df["MACD_Signal"], mode="lines", name="Signal", line=dict(color="red", width=1)))
        colors = ["green" if val >= 0 else "red" for val in ind_df["MACD_Hist"].fillna(0)]
        fig_macd.add_trace(go.Bar(x=ind_df["ts_event"], y=ind_df["MACD_Hist"], name="Histogram", marker_color=colors))
        fig_macd.update_layout(title="MACD", xaxis_title="시간", yaxis_title="MACD", height=300, template="plotly_white")
        apply_korean_font(fig_macd)
        st.plotly_chart(fig_macd, use_container_width=True)

    if show_bollinger:
        fig_bb = go.Figure()
        fig_bb.add_trace(go.Scatter(x=ind_df["ts_event"], y=ind_df["close"], mode="lines", name="Close", line=dict(color="black", width=1)))
        fig_bb.add_trace(go.Scatter(x=ind_df["ts_event"], y=ind_df["BB_Upper"], mode="lines", name="Upper", line=dict(color="green", width=1)))
        fig_bb.add_trace(go.Scatter(x=ind_df["ts_event"], y=ind_df["BB_Lower"], mode="lines", name="Lower", line=dict(color="green", width=1), fill="tonexty", fillcolor="rgba(0,128,0,0.05)"))
        fig_bb.add_trace(go.Scatter(x=ind_df["ts_event"], y=ind_df["BB_Middle"], mode="lines", name="Middle", line=dict(color="orange", width=1)))
        fig_bb.update_layout(title="Bollinger Bands", xaxis_title="시간", yaxis_title="가격 ($)", height=350, template="plotly_white")
        apply_korean_font(fig_bb)
        st.plotly_chart(fig_bb, use_container_width=True)

    fig_vol = go.Figure()
    fig_vol.add_trace(go.Bar(x=ind_df["ts_event"], y=ind_df["volume"], name="거래량", marker_color="steelblue"))
    fig_vol.update_layout(title="거래량", xaxis_title="시간", yaxis_title="Volume", height=250, template="plotly_white")
    apply_korean_font(fig_vol)
    st.plotly_chart(fig_vol, use_container_width=True)

# 탭 3: 백테스팅 & 전략
with tab3:
    st.subheader("매매 전략 백테스팅 결과")

    strategies = {
        "SOXL S1 안정형 (Ver0.7)": lambda d: soxl_s1_stable_strategy(
            d,
            ma50_gap=s1_ma50_gap,
            ma240_gap=s1_ma240_gap,
            pvlow_reb=s1_pvlow_reb,
            tp_pct=s1_tp_pct,
            sl_pct=s1_sl_pct,
            req_profit_240=s1_req_p240,
        ),
        "SOXL S2 RSI 과매도 (최적화)": lambda d: soxl_s2_rsi_strategy(
            d,
            rsi_thresh=s2_rsi_thresh,
            tp_pct=s2_tp_pct,
            sl_pct=s2_sl_pct,
            use_1bar_stop=s2_1bar_stop,
        ),
        "SOXL S3 상승 전환 (최적화)": lambda d: soxl_s3_trend_strategy(
            d,
            sl_pct=s3_sl_pct,
        ),
        "SOXL S5 MACD 급락 반등 (스윙)": lambda d: soxl_s5_macd_reversal_strategy(
            d,
            macd_thresh=s5_macd_thresh,
            stoch_d_max=s5_stoch_d,
            pvlow_max_bars=s5_pvlow_bars,
            pvlow_drop_pct=s5_pvlow_drop,
            tp_pct=s5_tp,
            sl_pct=s5_sl,
            profit_protect_pct=s5_protect,
            early_stop_bars=s5_early,
        ),
        "SOXL S19 MA1920 급등·수렴 (스윙)": lambda d: soxl_s19_surge_strategy(
            d,
            tp_short_pct=s19_tp_short,
            tp_long_pct=s19_tp_long,
            sl_pct=s19_sl,
            short_dur=s19_short_dur,
        ),
        "SOXL S23 저점 이탈 반등 (스윙)": lambda d: soxl_s23_drop_rebound_strategy(
            d,
            tp_pct=s23_tp,
            sl_pct=s23_sl,
            rebound_pct=s23_rebound,
            max_dur_for_3pct=s23_max_dur_3pct,
        ),
        "SOXL S24 상승 추세 저점 갱신 반등 (스윙)": lambda d: soxl_s24_trend_rebound_strategy(
            d,
            tp_pct=s24_tp,
            sl_pct=s24_sl,
            rebound_pct=s24_rebound,
            max_dur_for_5pct=s24_max_dur_5pct,
            max_dur_for_3pct=s24_max_dur_3pct,
        ),
    }

    strat_fn = strategies[strategy_choice]
    strat_df = strat_fn(df)
    result = run_backtest(strat_df, initial_capital, commission)

    # DEBUG: 거래 내역 출력
    if strategy_choice.startswith("SOXL S5"):
        import hashlib, inspect, strategy as _strat_mod
        src = inspect.getsource(_strat_mod.soxl_s5_macd_reversal_strategy)
        src_hash = hashlib.md5(src.encode()).hexdigest()[:8]
        st.sidebar.warning(f"⚠️ S5 코드 해시: {src_hash}")
        st.sidebar.info(f"📊 데이터 크기: {df.shape} | 거래: {result.num_trades}건")
        with st.expander("🐛 DEBUG: S5 거래 내역"):
            st.write(f"strategy.py 경로: {_strat_mod.__file__}")
            st.write(f"S5 함수 코드 해시: {src_hash}")
            st.write(f"데이터 크기: {df.shape}")
            st.write(f"거래 횟수: {result.num_trades}")
            for t in result.trades:
                st.write(f"{t['entry_time']} ~ {t['exit_time']} | {t['reason']} | {t['pnl_pct']:.2f}%")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("총 수익률", f"{result.total_return:.2f}%")
    col2.metric("연간 수익률", f"{result.annual_return:.2f}%")
    col3.metric("샤프 비율", f"{result.sharpe_ratio:.2f}")
    col4.metric("최대 드로우다운", f"{result.max_drawdown:.2f}%")

    col5, col6, col7, col8 = st.columns(4)
    pf_str = "∞" if result.profit_factor == float("inf") else f"{result.profit_factor:.2f}"
    col5.metric("총 거래 횟수", result.num_trades)
    col6.metric("승률", f"{result.win_rate:.1f}%")
    col7.metric("평균 수익률/Trade", f"{result.avg_trade_return:.2f}%")
    col8.metric("프로핏팩터", pf_str)

    step = max(1, len(df) // 2000)
    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(x=df["ts_event"].iloc[::step], y=result.equity_curve.iloc[::step], mode="lines", name=strategy_choice, line=dict(color="blue", width=2)))
    fig_eq.update_layout(title=f"{strategy_choice} 자본곡선", xaxis_title="시간", yaxis_title="포트폴리오 가치 ($)", height=450, template="plotly_white")
    apply_korean_font(fig_eq)
    st.plotly_chart(fig_eq, use_container_width=True)

    fig_signal = go.Figure()
    fig_signal.add_trace(go.Scatter(x=df["ts_event"].iloc[::step], y=df["close"].iloc[::step], mode="lines", name=symbol_name, line=dict(color="#1f77b4", width=1.2)))

    buy_signals = strat_df[strat_df["position"] == 2]
    sell_signals = strat_df[strat_df["position"] == -2]

    fig_signal.add_trace(go.Scatter(x=buy_signals["ts_event"], y=buy_signals["low"] * 0.995, mode="markers", name="매수", marker=dict(color="green", size=11, symbol="triangle-up")))
    fig_signal.add_trace(go.Scatter(x=sell_signals["ts_event"], y=sell_signals["high"] * 1.005, mode="markers", name="매도", marker=dict(color="red", size=11, symbol="triangle-down")))
    fig_signal.update_layout(title=f"{strategy_choice} 매매 신호", xaxis_title="시간", yaxis_title="가격 ($)", height=500, template="plotly_white")
    apply_korean_font(fig_signal)
    st.plotly_chart(fig_signal, use_container_width=True)

    st.subheader("거래 내역")
    if result.trades:
        trades_df = pd.DataFrame(result.trades)
        st.dataframe(trades_df, use_container_width=True)

        fig_pnl = go.Figure()
        colors = ["green" if x > 0 else "red" for x in trades_df["pnl_pct"]]
        fig_pnl.add_trace(go.Bar(x=trades_df.index + 1, y=trades_df["pnl_pct"], marker_color=colors, name="PnL %"))
        fig_pnl.update_layout(title="거래당 수익률 (%)", xaxis_title="거래 번호", yaxis_title="PnL (%)", height=300, template="plotly_white")
        apply_korean_font(fig_pnl)
        st.plotly_chart(fig_pnl, use_container_width=True)
    else:
        st.info("선택한 기간 및 전략에서 거래 내역이 없습니다.")

    # 전략별 진입/청산 조건 설명
    strategy_docs = {
        "SOXL S1 안정형 (Ver0.7)": {
            "진입": [
                "RSI(14) 과매도 (≤ 30)",
                "RSI 스토캠튰크 과매도 (≤ 20)",
                "MACD 신호선 양전환 (MACD > Signal)",
                "붕막 양봉 (근접 음봉 반전)"
            ],
            "청산": [
                "목표가 지정가 익절 (Ver0.7 기준)",
                "수익반납 (고점 이후 도람 시)",
                "RSI 과매수 초과 (≥ 70) + 역배열 확인",
                "MACD 음전환 및 5% 손절"
            ]
        },
        "SOXL S2 RSI 과매도 (최적화)": {
            "진입": [
                "RSI(14) 과매도 (≤ 25)",
                "RSI 스토캠튰크 과매도 (≤ 20)",
                "MACD 신호선 양전환",
                "붕막 양봉 (근접 음봉 반전)"
            ],
            "청산": [
                "RSI 과매수 초과 (≥ 70) + 역배열 확인",
                "RSI 스토캠튰크 과매수 초과",
                "MACD 음전환",
                "5% 손절"
            ]
        },
        "SOXL S3 상승 전환 (최적화)": {
            "진입": [
                "240선 상향 도람 (crossover)",
                "MACD 신호선 양전환",
                "960선 상승 기울기",
                "5봉 상승 추세",
                "양봉 바 확인"
            ],
            "청산": [
                "240선 하향 도람 (crossunder)",
                "도람시 5% 손절",
                "수익반납 (고점 이후 도람)"
            ]
        },
        "SOXL S5 MACD 급락 반등 (스윙)": {
            "진입": [
                "전체 역배열 (MA50 < MA240 < MA480 < MA960 < MA1920)",
                "MACD/close ≤ -2% (급락 확인)",
                "MACD 비율 최소값 다음 반등",
                "스토캠스틱 D 과매도 (≤ 35)",
                "PvLow 5% 추가 하락 (≤ 50봉 이내)",
                "양봉 진입"
            ],
            "청산": [
                "지정가 익절: +25%",
                "수익반납: +10% 이상 후 MA50 하향 도람",
                "단기손절: 2봉 미만 고가 < 평단가",
                "손절: -7%"
            ]
        },
        "SOXL S19 MA1920 급등·수렴 (스윙)": {
            "진입": [
                "직전 봉 종가 < MA1920 (도람 전)",
                "현재 봉 종가 > 직전 봉 종가 * 1.02 (+2% 급등)",
                "현재 봉 종가 > MA1920 (상향 도람)",
                "MA1920 기울기 > 0 (30봉 양수 기울기)",
                "MA50/MA240/MA480 수렴: 평 < 10% (MA240 기준)",
                "MA240/MA480/MA960 수렴: 평 < 15% (MA480 기준)"
            ],
            "청산": [
                "단기 지정가: 10봉 이내 +1.5% (ex19)",
                "장기 지정가: 10봉 이상 +12.0% (take 12%)",
                "손절: -3.0% (봉 마감 기준)",
                "S19익절: 연속 양봉 + 하락 반전 캔들",
                "급락: 시가 < 직전 봉 종가 * 0.96 (-4% 갱 하락)"
            ]
        },
        "SOXL S23 저점 이탈 반등 (스윙)": {
            "진입": [
                "저점 이탈 상태 ON: close < MA1920 & low < 최근 30개 pvLow 최저",
                "3연속 양봉 (close > open 3봉 연속)",
                "반등 평 확인: close > low[2] * 1.005 (+0.5%)"
            ],
            "청산": [
                "TP(+3.5%): 진입가 * 1.035 도람 시 장중 즉시",
                "손절(-3.0%): close <= 진입가 * 0.97",
                "S23익절: 2봉 전 양봉 + 1봉 전 양봉 + 하락 반전 패턴",
                "S23cross: close > MA480 상향 도람 & slope_1920 < -0.05",
                "S23 3%익절: 30봉 이내 & high > 진입가 * 1.03 & RSI_MA > 50"
            ]
        },
        "SOXL S24 상승 추세 저점 갱신 반등 (스윙)": {
            "진입": [
                "① 저점 이탈: close < MA1920 & low < 최근 30개 pvLow 최저 & 피벗로우 개수 > 5",
                "② 진입 대기: 2연속 양봉 + close > low[2]*1.01 + MA1920 > MA1920[1000] + close > pvLow",
                "③ 최종 진입: 대기 5봉 초과 + 4연속 양봉 + close > pvLow"
            ],
            "청산": [
                "TP(+25.0%): 진입가 * 1.25 도람 시 장중 즉시",
                "손절(-15.0%): close <= 진입가 * 0.85",
                "S24 5%익절: 50봉 이내 & high > 진입가 * 1.05",
                "S24cross: close > MA480 상향 도람 & slope_1920 < -0.05",
                "S24 3%익절: 30봉 이내 & high > 진입가 * 1.03 & RSI_MA > 50"
            ]
        }
    }

    if strategy_choice in strategy_docs:
        with st.expander(f"📋 {strategy_choice} 진입/청산 조건"):
            doc = strategy_docs[strategy_choice]
            st.markdown("**진입 조건**")
            for item in doc["진입"]:
                st.markdown(f"- {item}")
            st.markdown("**청산 조건**")
            for item in doc["청산"]:
                st.markdown(f"- {item}")

st.sidebar.markdown("---")
# 코드 버전 표시 (최신 수정 시간)
import hashlib
code_hash = hashlib.md5(open(__file__, 'rb').read()).hexdigest()[:8]
st.sidebar.info(f"✅ 데이터: {symbol_name} 5분봉 OHLCV\n\n🛠️ 코드 버전: {code_hash}\n\n🚀 Streamlit 기반 시각화 & 백테스틁 대시보드")
