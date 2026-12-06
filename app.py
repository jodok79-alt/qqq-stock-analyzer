import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
import numpy as np
import os

# Plotly 기본 한글 폰트 설정
pio.templates.default = "plotly_white"

def apply_korean_font(fig):
    fig.update_layout(font=dict(family="Noto Sans KR, Arial, sans-serif"))
    return fig

from indicators import add_all_indicators
from strategy import (
    ma_crossover_strategy,
    rsi_strategy,
    bollinger_reversal_strategy,
    macd_strategy,
    run_backtest,
    buy_and_hold_backtest,
)

# Google Fonts + Plotly 한글 폰트 설정
st.set_page_config(
    page_title="QQQ 주식 분석 대시보드",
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

st.title("📈 QQQ 주식 기술적 분석 및 매매 전략 대시보드")
st.markdown("5분 등락유 QQQ 데이터 (2022.11 ~ 2026.12) 기반 시각화 및 백테스팅 분석")

# ☀️ 사이드바 설정
with st.sidebar:
    st.header("⚡ 분석 설정")
    
    # 데이터 파일 경로
    default_path = "/home/jodok79/stock/qqq-local.csv"
    csv_path = st.text_input("CSV 파일 경로", value=default_path)
    
    # 날짜 범위 필터
    st.subheader("필터")
    use_date_filter = st.checkbox("날짜 범위 필터링", value=False)
    
    # 기술적 지표 설정
    st.subheader("기술적 지표")
    show_ma = st.checkbox("이동평균선 (MA)", value=True)
    show_bollinger = st.checkbox("볼린저 밴드", value=True)
    show_rsi = st.checkbox("RSI", value=True)
    show_macd = st.checkbox("MACD", value=True)
    
    # 백테스팅 설정
    st.subheader("백테스팅 전략")
    strategy_choice = st.selectbox(
        "전략 선택",
        ["MA 교차", "RSI 반등", "볼린저 반등", "MACD 크로스", "모든 전략 비교"],
    )
    initial_capital = st.number_input("초기 자본 ($)", value=100000, step=10000)
    commission = st.number_input("수수료 (소수점)", value=0.001, step=0.0005, format="%.4f")


@st.cache_data
def load_data(path: str):
    df = pd.read_csv(path)
    df["ts_event"] = pd.to_datetime(df["ts_event"])
    df = df.sort_values("ts_event").reset_index(drop=True)
    return df


# 데이터 로드
if not os.path.exists(csv_path):
    st.error(f"파일을 찾을 수 없습니다: {csv_path}")
    st.stop()

df = load_data(csv_path)

# 날짜 필터링 (기본: 최근 3개월)
min_date = df["ts_event"].min()
max_date = df["ts_event"].max()
default_start = max_date - pd.Timedelta(days=90)
if use_date_filter:
    date_range = st.sidebar.date_input("날짜 범위", [default_start.date(), max_date.date()], min_value=min_date.date(), max_value=max_date.date())
    if len(date_range) == 2:
        start_ts = pd.Timestamp(date_range[0], tz=min_date.tz)
        end_ts = pd.Timestamp(date_range[1], tz=min_date.tz) + pd.Timedelta(days=1)
        df = df[(df["ts_event"] >= start_ts) & (df["ts_event"] <= end_ts)].reset_index(drop=True)
else:
    df = df[df["ts_event"] >= default_start].reset_index(drop=True)

# 시작일 기준 지수 계산
df = add_all_indicators(df)

# 탭 구성
tab1, tab2, tab3 = st.tabs(["📉 주가 차트", "📊 기술적 분석", "💰 백테스팅 & 전략"])

# 탭 1: 주가 차트
with tab1:
    st.subheader("QQQ 케낀스틱 차트")
    
    # 주가 데이터 요약
    col1, col2, col3, col4, col5 = st.columns(5)
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest
    change = latest["close"] - prev["close"]
    change_pct = change / prev["close"] * 100 if prev["close"] != 0 else 0
    
    col1.metric("현재가", f"${latest['close']:.2f}", f"{change:+.2f} ({change_pct:+.2f}%)")
    col2.metric("고가 (당일)", f"${latest['high']:.2f}")
    col3.metric("저가 (당일)", f"${latest['low']:.2f}")
    col4.metric("거래량", f"{latest['volume']:,}")
    col5.metric("데이터 개수", f"{len(df):,} 바")
    
    # 케낀스틱 차트
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=df["ts_event"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="QQQ",
        )
    )
    
    if show_ma:
        fig.add_trace(go.Scatter(x=df["ts_event"], y=df["MA20"], mode="lines", name="MA20", line=dict(color="orange", width=1)))
        fig.add_trace(go.Scatter(x=df["ts_event"], y=df["MA50"], mode="lines", name="MA50", line=dict(color="blue", width=1)))
        fig.add_trace(go.Scatter(x=df["ts_event"], y=df["MA200"], mode="lines", name="MA200", line=dict(color="purple", width=1)))
    
    if show_bollinger:
        fig.add_trace(go.Scatter(x=df["ts_event"], y=df["BB_Upper"], mode="lines", name="BB Upper", line=dict(color="rgba(0,128,0,0.5)", width=1), showlegend=True))
        fig.add_trace(go.Scatter(x=df["ts_event"], y=df["BB_Lower"], mode="lines", name="BB Lower", line=dict(color="rgba(0,128,0,0.5)", width=1), fill="tonexty", fillcolor="rgba(0,128,0,0.05)", showlegend=True))
    
    fig.update_layout(
        title="QQQ 케낀스틱 차트",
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
    
    if show_rsi:
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=df["ts_event"], y=df["RSI"], mode="lines", name="RSI", line=dict(color="blue", width=1)))
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="과매수 (70)")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="과매도 (30)")
        fig_rsi.update_layout(title="RSI (Relative Strength Index)", xaxis_title="시간", yaxis_title="RSI", height=300, template="plotly_white")
        apply_korean_font(fig_rsi)
        st.plotly_chart(fig_rsi, use_container_width=True)
    
    if show_macd:
        fig_macd = go.Figure()
        fig_macd.add_trace(go.Scatter(x=df["ts_event"], y=df["MACD"], mode="lines", name="MACD", line=dict(color="blue", width=1)))
        fig_macd.add_trace(go.Scatter(x=df["ts_event"], y=df["MACD_Signal"], mode="lines", name="Signal", line=dict(color="red", width=1)))
        colors = ["green" if val >= 0 else "red" for val in df["MACD_Hist"]]
        fig_macd.add_trace(go.Bar(x=df["ts_event"], y=df["MACD_Hist"], name="Histogram", marker_color=colors))
        fig_macd.update_layout(title="MACD", xaxis_title="시간", yaxis_title="MACD", height=300, template="plotly_white")
        apply_korean_font(fig_macd)
        st.plotly_chart(fig_macd, use_container_width=True)
    
    if show_bollinger:
        fig_bb = go.Figure()
        fig_bb.add_trace(go.Scatter(x=df["ts_event"], y=df["close"], mode="lines", name="Close", line=dict(color="black", width=1)))
        fig_bb.add_trace(go.Scatter(x=df["ts_event"], y=df["BB_Upper"], mode="lines", name="Upper", line=dict(color="green", width=1)))
        fig_bb.add_trace(go.Scatter(x=df["ts_event"], y=df["BB_Lower"], mode="lines", name="Lower", line=dict(color="green", width=1), fill="tonexty", fillcolor="rgba(0,128,0,0.05)"))
        fig_bb.add_trace(go.Scatter(x=df["ts_event"], y=df["BB_Middle"], mode="lines", name="Middle", line=dict(color="orange", width=1)))
        fig_bb.update_layout(title="Bollinger Bands", xaxis_title="시간", yaxis_title="가격 ($)", height=350, template="plotly_white")
        apply_korean_font(fig_bb)
        st.plotly_chart(fig_bb, use_container_width=True)
    
    # 거래량 분석
    fig_vol = go.Figure()
    fig_vol.add_trace(go.Bar(x=df["ts_event"], y=df["volume"], name="거래량", marker_color="steelblue"))
    fig_vol.update_layout(title="거래량", xaxis_title="시간", yaxis_title="Volume", height=250, template="plotly_white")
    apply_korean_font(fig_vol)
    st.plotly_chart(fig_vol, use_container_width=True)

# 탭 3: 백테스팅 & 전략
with tab3:
    st.subheader("매매 전략 백테스팅 결과")
    
    strategies = {
        "MA 교차": lambda d: ma_crossover_strategy(d, 20, 50),
        "RSI 반등": lambda d: rsi_strategy(d, 14, 70, 30),
        "볼린저 반등": lambda d: bollinger_reversal_strategy(d, 20, 2.0),
        "MACD 크로스": lambda d: macd_strategy(d, 12, 26, 9),
    }
    
    if strategy_choice == "모든 전략 비교":
        results = {}
        for name, strat_fn in strategies.items():
            strat_df = strat_fn(df)
            result = run_backtest(strat_df, initial_capital, commission)
            results[name] = result
        
        bh_result = buy_and_hold_backtest(df, initial_capital)
        results["버스앤홀드"] = bh_result
        
        # 결과 요약 테이블
        summary_data = []
        for name, res in results.items():
            summary_data.append({
                "전략": name,
                "총 수익률 (%)": f"{res.total_return:.2f}",
                "연간 수익률 (%)": f"{res.annual_return:.2f}",
                "샤프 비율": f"{res.sharpe_ratio:.2f}",
                "최대 드로우다운 (%)": f"{res.max_drawdown:.2f}",
                "총 거래 횟수": res.num_trades,
                "승률 (%)": f"{res.win_rate:.1f}",
                "평균 수익률/Trade (%)": f"{res.avg_trade_return:.3f}",
                "프로픽팩터": f"{res.profit_factor:.2f}",
            })
        
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, use_container_width=True)
        
        # 자본골선 비교
        fig_eq = go.Figure()
        colors = ["blue", "green", "orange", "purple", "red"]
        for i, (name, res) in enumerate(results.items()):
            fig_eq.add_trace(go.Scatter(x=df["ts_event"], y=res.equity_curve, mode="lines", name=name, line=dict(color=colors[i % len(colors)], width=1.5)))
        fig_eq.update_layout(title="자본골선 비교", xaxis_title="시간", yaxis_title="포트폴리오 가치 ($)", height=500, template="plotly_white")
        apply_korean_font(fig_eq)
        st.plotly_chart(fig_eq, use_container_width=True)
        
        # 각 전략별 거래 내역 선택 킭
        st.subheader("각 전략별 상세 거래 내역")
        for name, res in results.items():
            if name == "버스앤홀드":
                continue
            with st.expander(f"{name} 거래 내역"):
                if res.trades:
                    trades_df = pd.DataFrame(res.trades)
                    st.dataframe(trades_df, use_container_width=True)
                else:
                    st.info("거래 내역이 없습니다.")
    
    else:
        # 단일 전략 실행
        strat_fn = strategies[strategy_choice]
        strat_df = strat_fn(df)
        result = run_backtest(strat_df, initial_capital, commission)
        bh_result = buy_and_hold_backtest(df, initial_capital)
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("총 수익률", f"{result.total_return:.2f}%", f"버스앤홀드: {bh_result.total_return:.2f}%")
        col2.metric("연간 수익률", f"{result.annual_return:.2f}%")
        col3.metric("샤프 비율", f"{result.sharpe_ratio:.2f}")
        col4.metric("최대 드로우다운", f"{result.max_drawdown:.2f}%")
        
        col5, col6, col7, col8 = st.columns(4)
        col5.metric("총 거래 횟수", result.num_trades)
        col6.metric("승률", f"{result.win_rate:.1f}%")
        col7.metric("평균 수익률/Trade", f"{result.avg_trade_return:.3f}%")
        col8.metric("프로픽팩터", f"{result.profit_factor:.2f}")
        
        # 자본골선
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(x=df["ts_event"], y=result.equity_curve, mode="lines", name=strategy_choice, line=dict(color="blue", width=2)))
        fig_eq.add_trace(go.Scatter(x=df["ts_event"], y=bh_result.equity_curve, mode="lines", name="버스앤홀드", line=dict(color="gray", width=1.5, dash="dash")))
        fig_eq.update_layout(title=f"{strategy_choice} vs 버스앤홀드 자본골선", xaxis_title="시간", yaxis_title="포트폴리오 가치 ($)", height=450, template="plotly_white")
        apply_korean_font(fig_eq)
        st.plotly_chart(fig_eq, use_container_width=True)
        
        # 신호 차트
        fig_signal = go.Figure()
        fig_signal.add_trace(go.Candlestick(x=df["ts_event"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="QQQ"))
        
        # 매수/매도 신호 마커
        buy_signals = strat_df[strat_df["position"] == 2]   # 0 -> 1
        sell_signals = strat_df[strat_df["position"] == -2] # 0 -> -1 또는 1 -> -1
        
        fig_signal.add_trace(go.Scatter(x=buy_signals["ts_event"], y=buy_signals["low"]*0.998, mode="markers", name="매수", marker=dict(color="green", size=10, symbol="triangle-up")))
        fig_signal.add_trace(go.Scatter(x=sell_signals["ts_event"], y=sell_signals["high"]*1.002, mode="markers", name="매도", marker=dict(color="red", size=10, symbol="triangle-down")))
        fig_signal.update_layout(title=f"{strategy_choice} 매매 신호", xaxis_rangeslider_visible=False, height=500, template="plotly_white")
        apply_korean_font(fig_signal)
        st.plotly_chart(fig_signal, use_container_width=True)
        
        # 거래 내역
        st.subheader("거래 내역")
        if result.trades:
            trades_df = pd.DataFrame(result.trades)
            st.dataframe(trades_df, use_container_width=True)
            
            # PnL 히스토그램
            fig_pnl = go.Figure()
            colors = ["green" if x > 0 else "red" for x in trades_df["pnl_pct"]]
            fig_pnl.add_trace(go.Bar(x=trades_df.index, y=trades_df["pnl_pct"], marker_color=colors, name="PnL %"))
            fig_pnl.update_layout(title="거래당 수익률 (%)", xaxis_title="거래 번호", yaxis_title="PnL (%)", height=300, template="plotly_white")
            apply_korean_font(fig_pnl)
            st.plotly_chart(fig_pnl, use_container_width=True)
        else:
            st.info("선택한 기간 및 전략에서 거래 내역이 없습니다.")

st.sidebar.markdown("---")
st.sidebar.info("✅ 데이터: QQQ 5분 OHLCV (2022.11 - 2026.12)\\n\\n🚀 Streamlit 기반 시각화 대시보드")
