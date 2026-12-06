import numpy as np
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import os


from indicators import add_all_indicators
from strategy import (
    soxl_s1_stable_strategy,
    soxl_s2_rsi_strategy,
    soxl_s3_trend_strategy,
    run_backtest,
)


# Plotly 기본 템플릿 및 한글 폰트 설정
pio.templates.default = "plotly_white"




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
st.markdown("5분봉 OHLCV 데이터 기반 시각화 및 백테스팅 분석 (SOXL Ver0.7 안정형 포함)")


# 사이드바 설정
with st.sidebar:
    st.header("⚡ 분석 설정")


    st.subheader("데이터 선택")
    symbol_option = st.selectbox("심볼 선택", ["SOXL (5분봉)", "QQQ (5분봉)", "직접 입력"])
    if symbol_option == "SOXL (5분봉)":
        default_path = "/home/jodok79/stock/soxl-itch-20221105-20261204.ohlcv-5m.csv"
    elif symbol_option == "QQQ (5분봉)":
        default_path = "/home/jodok79/stock/qqq-local.csv"
    else:
        default_path = "/home/jodok79/stock/soxl-itch-20221105-20261204.ohlcv-5m.csv"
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
            "SOXL 안정형 (Ver0.7 S1)",
            "SOXL RSI 과매도 (Ver0.7 S2)",
            "SOXL 상승 전환 (Ver0.7 S3)",
        ],
    )
    initial_capital = st.number_input("초기 자본 ($)", value=5000, step=1000)
    commission = st.number_input("편도 수수료 (소수점)", value=0.0005, step=0.0005, format="%.4f")


    if strategy_choice == "SOXL 안정형 (Ver0.7 S1)":
        with st.expander("🛠️ SOXL 안정형 파라미터 설정", expanded=True):
            s1_ma50_gap = st.number_input("MA50 이각 하락률 (%)", value=2.0, min_value=0.1, step=0.5) / 100
            s1_ma240_gap = st.number_input("MA240 이각 하락률 (%)", value=6.0, min_value=0.5, step=1.0) / 100
            s1_pvlow_reb = st.number_input("피벗저점 반등률 (%)", value=3.0, min_value=0.1, step=0.5) / 100
            s1_tp_pct = st.number_input("S1 익절 (%)", value=15.0, min_value=1.0, step=1.0) / 100
            s1_sl_pct = st.number_input("S1 손절 (%)", value=20.0, min_value=1.0, step=1.0) / 100
            s1_req_p240 = st.checkbox("240익절 수익 구간 한정 (close > 평단가)", value=True)
    else:
        s1_ma50_gap, s1_ma240_gap, s1_pvlow_reb, s1_tp_pct, s1_sl_pct, s1_req_p240 = 0.02, 0.06, 0.03, 0.15, 0.20, True

    if strategy_choice == "SOXL RSI 과매도 (Ver0.7 S2)":
        with st.expander("🛠️ SOXL S2 파라미터 설정", expanded=True):
            s2_rsi_low = st.number_input("RSI 과매도 기준", value=11.0, min_value=5.0, max_value=30.0, step=1.0)
            s2_rsi_break = st.number_input("RSI 도파 기준", value=30.0, min_value=20.0, max_value=50.0, step=1.0)
            s2_pullback_bars = st.number_input("눈림목 봉 수", value=5, min_value=1, max_value=20, step=1)
            s2_pullback_pct = st.number_input("눈림목 하락률 (%)", value=3.0, min_value=1.0, max_value=10.0, step=0.5) / 100
            s2_tp_pct = st.number_input("S2 지정가 익절 (%)", value=3.0, min_value=1.0, max_value=10.0, step=0.5) / 100
            s2_sl_pct = st.number_input("S2 지정가 손절 (%)", value=5.0, min_value=1.0, max_value=10.0, step=0.5) / 100
    else:
        s2_rsi_low, s2_rsi_break, s2_pullback_bars, s2_pullback_pct, s2_tp_pct, s2_sl_pct = 11.0, 30.0, 5, 0.03, 0.03, 0.05

    if strategy_choice == "SOXL 상승 전환 (Ver0.7 S3)":
        with st.expander("🛠️ SOXL S3 파라미터 설정", expanded=True):
            s3_tp_pct = st.number_input("S3 익절 (%)", value=3.0, min_value=1.0, max_value=10.0, step=0.5) / 100
            s3_sl_pct = st.number_input("S3 손절 (%)", value=7.0, min_value=1.0, max_value=15.0, step=0.5) / 100
    else:
        s3_tp_pct, s3_sl_pct = 0.03, 0.07




@st.cache_data
def load_and_prepare_data(path: str):
    """CSV를 로드하고 전체 구간에 대해 지표를 사전 계산하여 워밍업 손실을 방지합니다."""
    df = pd.read_csv(path)
    df["ts_event"] = pd.to_datetime(df["ts_event"])
    df = df.sort_values("ts_event").reset_index(drop=True)
    df = add_all_indicators(df)
    return df




if not os.path.exists(csv_path):
    st.error(f"파일을 찾을 수 없습니다: {csv_path}")
    st.stop()


full_df = load_and_prepare_data(csv_path)
symbol_name = str(full_df["symbol"].iloc[0]) if "symbol" in full_df.columns and not full_df.empty else "STOCK"


# 날짜 필터링 (기본: 백테스팅 기간 2023-01-03 ~ 2026-12-04)
min_date = full_df["ts_event"].min()
max_date = full_df["ts_event"].max()
bt_start = pd.Timestamp("2023-01-03", tz=min_date.tz)
bt_end = pd.Timestamp("2026-12-04", tz=min_date.tz) + pd.Timedelta(days=1)

if use_date_filter:
    date_range = st.sidebar.date_input(
        "날짜 범위",
        [bt_start.date(), pd.Timestamp("2026-12-04").date()],
        min_value=min_date.date(),
        max_value=max_date.date(),
    )
    if len(date_range) == 2:
        start_ts = pd.Timestamp(date_range[0], tz=min_date.tz)
        end_ts = pd.Timestamp(date_range[1], tz=min_date.tz) + pd.Timedelta(days=1)
        df = full_df[(full_df["ts_event"] >= start_ts) & (full_df["ts_event"] <= end_ts)].reset_index(drop=True)
    else:
        df = full_df[(full_df["ts_event"] >= bt_start) & (full_df["ts_event"] <= bt_end)].reset_index(drop=True)
else:
    df = full_df[(full_df["ts_event"] >= bt_start) & (full_df["ts_event"] <= bt_end)].reset_index(drop=True)


if df.empty:
    st.warning("선택한 날짜 범위에 데이터가 없습니다. 날짜 범위를 다시 설정해 주세요.")
    st.stop()


# 탭 구성
tab1, tab2, tab3 = st.tabs(["📉 주가 차트", "📊 기술적 분석", "💰 백테스팅 & 전략"])


# 탭 1: 주가 차트
with tab1:
    st.subheader(f"{symbol_name} 캔들스틱 차트")


    col1, col2, col3, col4, col5 = st.columns(5)
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest
    change = latest["close"] - prev["close"]
    change_pct = change / prev["close"] * 100 if prev["close"] != 0 else 0


    # 마지막 거래일 기준 당일 고가/저가/거래량 집계
    latest_date = latest["ts_event"].date()
    day_df = df[df["ts_event"].dt.date == latest_date]


    col1.metric("현재가", f"${latest['close']:.2f}", f"{change:+.2f} ({change_pct:+.2f}%)")
    col2.metric("고가 (당일)", f"${day_df['high'].max():.2f}")
    col3.metric("저가 (당일)", f"${day_df['low'].min():.2f}")
    col4.metric("거래량 (당일)", f"{int(day_df['volume'].sum()):,}")
    col5.metric("데이터 개수", f"{len(df):,} 바")


    # 차트 렌더링 부하 방지 (봉이 5,000개 초과 시 최근 2,000봉만 캔들 표시 옵션)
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



# 탑 3: 백테스팅 & 전략 (SOXL 안정형 전용)
with tab3:
    st.subheader("매매 전략 백테스팅 결과")


    if strategy_choice == "SOXL 안정형 (Ver0.7 S1)":
        with st.expander("📖 S1 전략 설명 (진입/청산 조건)", expanded=False):
            st.markdown("""
            **진입 조건**
            1. **역배열 확인**: MA50 < MA240 < MA480
            2. **과매도 감지**: Slow Stoch(240,80,80) K ≤ 20 및 D ≤ 20
            3. **이각 하락**: 종가 ≤ MA50 × (1 − 이각률) 및 ≤ MA240 × (1 − 이각률)
            4. **양봉 확인**: 2연속 양봉 (close > open 2회)
            5. **피벗 저점 반등**: 종가 > 직전 피벗저점(20,20) × (1 + 반등률)

            **청산 조건**
            - **익절**: 평단가 대비 +15% 도달 시
            - **손절**: 평단가 대비 −20% 도달 시
            - **240익절**: high > MA240 이며 (수익 구간 한정 시) close > 평단가
            """)
    elif strategy_choice == "SOXL RSI 과매도 (Ver0.7 S2)":
        with st.expander("📖 S2 전략 설명 (RSI 과매도 4단계 바닥 확인)", expanded=False):
            st.markdown("""
            **진입 조건 (4단계 순차 통과)**
            1. **규단적 과매돀 감지**: RSI(14) < 11 Ά close < MA1920 Ά MA10 < MA50 < MA240 < MA960 (역배열)
            2. **1차 반등 확인**: 저점(low) 유지 + 전체 추가 유도권 > MA10 → `low > MA10`
            3. **2차 눈림목 카운트**: `high < MA10` 봉 수 누적(6봉 이상), 최근 10봉 최고가 기록
            4. **최종 매수 진입**: 직전 종가 < 반등 고점 × 0.97 Ά `close > MA10` Ά `RSI > 30`

            **청산 조건 (우선순위)**
            1. **1봉 즉시 손절**: 진입 다음 봉 고가가 평단가를 넘지 못한 경우 봉 마감 체결
            2. **지정가 익절 (+3%)**: 장중 `high` ≥ 평단가 × 1.03 시 즉시 체결
            3. **지정가 손절 (−5%)**: 장중 `low` ≤ 평단가 × 0.95 시 즉시 체결
            """)
    else:
        with st.expander("📖 S3 전략 설명 (상승 전환 추세 추종)", expanded=False):
            st.markdown("""
            **진입 조건 (5가지 동시 충졸)**
            1. **장기 추세 필터**: MA1920 기울기(slope_1920) > 0 (장기 우상향)
            2. **중단기 정배열 초입**: MA50 > MA240 > MA480 Ά MA480 하락 중 (상승 전환 초기)
            3. **눈림목 가격 위치**: MA240 < close < MA50 (240선 지지 구간)
            4. **모멀텀 반등 확인**: S3_K 상승 전환 + **2연속 양봉**
            5. **중복 진입 방지**: 미보유 상태에서만 진입

            **청산 조건 (우선순위)**
            1. **수익 이탈**: 20봉 이상 보유 Ά close ≥ 평단가 × 1.03 Ά MA50 하락 Ά low < MA240
            2. **무조건 손절**: close ≤ 평단가 × 0.93 (−7%)
            3. **50선 하락 이탈**: 보유 중 50선 아래 피벗저점 2회 이상 + close < MA50 + close > MA1920
            4. **흡보장 익절**: 0 < slope_1920 < 0.05 Ά close ≥ 평단가 × 1.03
            5. **단기 익절**: 진입 후 10봉 이내 `high` ≥ 평단가 × 1.03 시 지정가 체결
            """)


    if strategy_choice == "SOXL 안정형 (Ver0.7 S1)":
        strat_df = soxl_s1_stable_strategy(
            df,
            ma50_gap=s1_ma50_gap,
            ma240_gap=s1_ma240_gap,
            pvlow_reb=s1_pvlow_reb,
            tp_pct=s1_tp_pct,
            sl_pct=s1_sl_pct,
            req_profit_240=s1_req_p240,
        )
        strategy_label = "SOXL 안정형"
    elif strategy_choice == "SOXL RSI 과매도 (Ver0.7 S2)":
        strat_df = soxl_s2_rsi_strategy(
            df,
            rsi_low=s2_rsi_low,
            rsi_break=s2_rsi_break,
            pullback_bars=s2_pullback_bars,
            pullback_pct=s2_pullback_pct,
            tp_pct=s2_tp_pct,
            sl_pct=s2_sl_pct,
        )
        strategy_label = "SOXL RSI 과매도"
    else:
        strat_df = soxl_s3_trend_strategy(
            df,
            tp_pct=s3_tp_pct,
            sl_pct=s3_sl_pct,
        )
        strategy_label = "SOXL 상승 전환"
    result = run_backtest(strat_df, initial_capital, commission)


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
    fig_eq.add_trace(go.Scatter(x=df["ts_event"].iloc[::step], y=result.equity_curve.iloc[::step], mode="lines", name=strategy_label, line=dict(color="blue", width=2)))
    fig_eq.update_layout(title=f"{strategy_label} 자본곱선", xaxis_title="시간", yaxis_title="포트폴리오 가치 ($)", height=450, template="plotly_white")
    apply_korean_font(fig_eq)
    st.plotly_chart(fig_eq, use_container_width=True)


    # 매매 신호 차트
    fig_signal = go.Figure()
    fig_signal.add_trace(go.Scatter(x=df["ts_event"].iloc[::step], y=df["close"].iloc[::step], mode="lines", name=symbol_name, line=dict(color="#1f77b4", width=1.2)))


    # 첫 봉 진입도 마커로 표시하기 위해 prepend=-1 로 diff 계산
    sig_vals = strat_df["signal"].values
    pos_marker = np.diff(sig_vals, prepend=-1)
    strat_df["position_marker"] = pos_marker


    buy_signals = strat_df[strat_df["position_marker"] == 2]
    sell_signals = strat_df[strat_df["position_marker"] == -2]


    fig_signal.add_trace(go.Scatter(x=buy_signals["ts_event"], y=buy_signals["low"] * 0.995, mode="markers", name="매수", marker=dict(color="green", size=11, symbol="triangle-up")))
    fig_signal.add_trace(go.Scatter(x=sell_signals["ts_event"], y=sell_signals["high"] * 1.005, mode="markers", name="매도", marker=dict(color="red", size=11, symbol="triangle-down")))
    fig_signal.update_layout(title=f"{strategy_label} 매매 신호", xaxis_title="시간", yaxis_title="가격 ($)", height=500, template="plotly_white")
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


st.sidebar.markdown("---")
st.sidebar.info(f"✅ 데이터: {symbol_name} 5분봉 OHLCV\n\n🚀 Streamlit 기반 시각화 & 백테스팅 대시보드")

