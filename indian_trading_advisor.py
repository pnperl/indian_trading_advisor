import os
import math
import time
import json
import datetime
import requests
import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ==========================================
# 0. FALLBACK FUNCTIONS (NO OUTSIDE DEPENDENCIES)
# ==========================================
def normal_cdf(x):
    """Standard normal cumulative distribution function (CDF) approximation."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def normal_pdf(x):
    """Standard normal probability density function (PDF)."""
    return math.exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)

# ==========================================
# 1. THEMATIC STYLING & CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Indian Trading Skills - AI Dashboard",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark/Modern Custom CSS Inject
st.markdown("""
<style>
    .reportview-container {
        background: #0f172a;
    }
    .metric-card {
        background-color: #1e293b;
        border-radius: 8px;
        padding: 15px;
        border: 1px solid #334155;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #1e293b;
        border-radius: 4px 4px 0px 0px;
        gap: 4px;
        padding: 10px 16px;
        color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        background-color: #3b82f6;
        color: white !important;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. GEMINI AI CLIENT WITH EXPONENTIAL BACKOFF
# ==========================================
def call_gemini_api(api_key, user_prompt, system_prompt=""):
    """
    Sends request to Gemini API (gemini-2.5-flash-preview-09-2025)
    implementing exponential backoff as required.
    """
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-09-2025:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}

    payload = {
        "contents": [{
            "parts": [{"text": user_prompt}]
        }]
    }

    if system_prompt:
        payload["systemInstruction"] = {
            "parts": [{"text": system_prompt}]
        }

    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=30)
            if response.status_code == 200:
                result = response.json()
                text = result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                return text, None
            elif response.status_code == 429:
                # Rate limit hit, apply exponential backoff
                sleep_time = 2 ** attempt
                time.sleep(sleep_time)
            else:
                return None, f"API Error {response.status_code}: {response.text}"
        except Exception as e:
            time.sleep(2 ** attempt)
            if attempt == max_retries - 1:
                return None, f"Exception: {str(e)}"

    return None, "API Request failed after multiple retries due to rate limits."

# ==========================================
# 3. BLACK-SCHOLES DERIVATIVE VALUATION ENGINE
# ==========================================
class BlackScholes:
    @staticmethod
    def price_and_greeks(S, K, T, r, sigma, option_type="call"):
        """
        Calculates Black-Scholes price and Greeks.
        T is time in years. r is risk-free rate decimal (e.g., 0.065 for 6.5%).
        sigma is annualized volatility decimal (e.g., 0.20 for 20%).
        """
        # Handle boundary cases
        if T <= 0:
            T = 1e-5
        if sigma <= 0:
            sigma = 1e-5

        d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)

        # Cumulative and probability densities
        N_d1 = normal_cdf(d1)
        N_d2 = normal_cdf(d2)
        n_d1 = normal_pdf(d1)

        # Option Pricing
        if option_type.lower() == "call":
            price = S * N_d1 - K * math.exp(-r * T) * N_d2
            delta = N_d1
            theta = -(S * n_d1 * sigma) / (2 * math.sqrt(T)) - r * K * math.exp(-r * T) * N_d2
            rho = K * T * math.exp(-r * T) * N_d2
        else:
            price = K * math.exp(-r * T) * normal_cdf(-d2) - S * normal_cdf(-d1)
            delta = N_d1 - 1.0
            theta = -(S * n_d1 * sigma) / (2 * math.sqrt(T)) + r * K * math.exp(-r * T) * normal_cdf(-d2)
            rho = -K * T * math.exp(-r * T) * normal_cdf(-d2)

        # Gamma and Vega are identical for Calls and Puts
        gamma = n_d1 / (S * sigma * math.sqrt(T))
        vega = S * math.sqrt(T) * n_d1

        # Convert Theta and Vega to standard daily/percentage terms
        theta_daily = theta / 365.0
        vega_1pct = vega / 100.0
        rho_1pct = rho / 100.0

        return {
            "price": max(0.01, price),
            "delta": delta,
            "gamma": gamma,
            "theta": theta_daily,
            "vega": vega_1pct,
            "rho": rho_1pct
        }

    @staticmethod
    def solve_implied_volatility(S, K, T, r, market_price, option_type="call"):
        """Solves for Implied Volatility using Newton-Raphson method."""
        sigma = 0.20  # Initial guess
        max_iter = 100
        tolerance = 1e-5

        for _ in range(max_iter):
            metrics = BlackScholes.price_and_greeks(S, K, T, r, sigma, option_type)
            diff = metrics["price"] - market_price

            # Vega is the derivative with respect to volatility
            vega = metrics["vega"] * 100.0  # Convert back to regular scale

            if abs(vega) < 1e-4:
                break

            sigma_new = sigma - diff / vega
            if abs(sigma_new - sigma) < tolerance:
                return max(0.01, sigma_new)
            sigma = sigma_new

        return sigma

# ==========================================
# 4. VOLATILITY CONTRACTION PATTERN SCREENER (MINERVINI RULES)
# ==========================================
NIFTY_TICKERS = {
    "Nifty 50 Selected": ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "BHARTIARTL", "TATASTEEL", "LTIM", "HINDUNILVR", "ITC", "M&M", "MARUTI", "SUNPHARMA", "SBIN"],
    "Auto-Breakouts & Midcaps": ["HAL", "BHEL", "BEL", "TATAELXSI", "COFORGE", "DIXON", "TRENT", "ZOMATO", "JIOFIN", "KPITTECH", "IRFC", "RVNL"]
}

def fetch_and_evaluate_vcp(ticker_name):
    """
    Downloads historical daily prices for a given NSE ticker
    and screens it against Mark Minervini's 8 Trend Template rules.
    """
    symbol = f"{ticker_name}.NS"
    try:
        # Get 1.5 years of data to support 200 SMA lookbacks
        data = yf.download(symbol, period="18m", progress=False)
        if data.empty or len(data) < 220:
            return None, "Insufficient data"

        df = data.copy()
        df['Close_val'] = df['Close']
        df['Volume_val'] = df['Volume']

        close_series = df['Close_val'].values
        volume_series = df['Volume_val'].values

        current_price = float(close_series[-1])

        # Calculate Simple Moving Averages
        df['SMA_50'] = df['Close_val'].rolling(window=50).mean()
        df['SMA_150'] = df['Close_val'].rolling(window=150).mean()
        df['SMA_200'] = df['Close_val'].rolling(window=200).mean()

        sma_50 = float(df['SMA_50'].iloc[-1])
        sma_150 = float(df['SMA_150'].iloc[-1])
        sma_200 = float(df['SMA_200'].iloc[-1])

        # Check SMA 200 Slope (Is trending up for last 20 days)
        sma_200_20days_ago = float(df['SMA_200'].iloc[-20])
        sma_200_slope_up = sma_200 > sma_200_20days_ago

        # Get 52-week High/Low
        low_52w = float(df['Close_val'].iloc[-252:].min())
        high_52w = float(df['Close_val'].iloc[-252:].max())

        # Evaluate 8 Trend Template Rules
        r1 = current_price > sma_150 and current_price > sma_200
        r2 = sma_150 > sma_200
        r3 = sma_200_slope_up
        r4 = sma_50 > sma_150 and sma_50 > sma_200
        r5 = current_price > sma_50
        r6 = current_price >= (low_52w * 1.30)  # At least 30% above 52-week low
        r7 = current_price >= (high_52w * 0.75) # Within 25% of 52-week high

        # Relative Strength (Proxy: Stock 6m Performance vs Nifty 50 6m)
        stock_6m_ret = (current_price / float(close_series[-126])) - 1.0
        r8 = stock_6m_ret > 0.05  # Outperforming flat baseline

        rules_passed = sum([r1, r2, r3, r4, r5, r6, r7, r8])

        # Calculate VCP specific variables
        # Volume Dry-up: Average volume of last 5 days vs 50 days (lower is better during contraction)
        vol_5 = float(df['Volume_val'].iloc[-5:].mean())
        vol_50 = float(df['Volume_val'].iloc[-50:].mean())
        volume_dryup_ratio = vol_5 / vol_50 if vol_50 > 0 else 1.0

        # Volatility Contraction: Std Dev of prices over 10 days vs 40 days
        std_10 = float(df['Close_val'].iloc[-10:].std())
        std_40 = float(df['Close_val'].iloc[-40:].std())
        volatility_contraction = std_10 / std_40 if std_40 > 0 else 1.0

        # Pivot Proximity: how close are we to the 20-day high (setup breakout level)
        recent_20_high = float(df['Close_val'].iloc[-20:].max())
        pivot_proximity = abs((recent_20_high - current_price) / recent_20_high) * 100

        # Scoring Composite
        # We reward high Trend Template pass rates, low Volatility Contraction ratios, low volume ratios, and close pivot proximity
        vcp_score = (rules_passed / 8 * 30) + \
                    (max(0, 1.0 - volatility_contraction) * 30) + \
                    (max(0, 1.0 - volume_dryup_ratio) * 20) + \
                    (max(0, 20 - pivot_proximity) / 20 * 20)

        result = {
            "Ticker": ticker_name,
            "Price": round(current_price, 2),
            "Rules Passed": f"{rules_passed}/8",
            "52W High": round(high_52w, 2),
            "52W Low": round(low_52w, 2),
            "SMA 50": round(sma_50, 2),
            "SMA 200": round(sma_200, 2),
            "Volume Dry-up Ratio": round(volume_dryup_ratio, 2),
            "Contraction Ratio": round(volatility_contraction, 2),
            "Pivot Proximity %": round(pivot_proximity, 2),
            "Composite VCP Score": round(vcp_score, 1),
            "Verdict": "🔥 HIGH TENSION SETUP" if (rules_passed >= 7 and volume_dryup_ratio < 0.8 and pivot_proximity < 4) else ("👍 Strong Trend" if rules_passed >= 6 else "❌ Consolidating/Weak")
        }
        return result, None
    except Exception as e:
        return None, str(e)

# ==========================================
# 5. MACRO SCENARIO SENSITIVITY DATABASE
# ==========================================
MACRO_SENSITIVITY = {
    "RBI Policy Rate Hike (+25/50 bps)": {
        "probabilities": [0.15, 0.60, 0.25], # Bull, Base, Bear
        "sectors": {
            "Banking/BFSI": -1.5, "IT Sector": 0.5, "Auto/Vehicles": -2.0, "Pharma": 0.0,
            "FMCG": -0.5, "Infra/Capex": -1.8, "Metals": -1.0, "Oil & Gas": -0.2, "Realty": -2.5, "Power": -0.8
        },
        "description": "Rate hikes elevate borrowing costs. Drags highly leveraged sectors like Real Estate & Auto, while Banks can maintain spreads initially but may face credit growth deceleration.",
        "playbook": "Shift allocations to defensive giants (FMCG, Pharma) and look for selective short entries in high-debt Realty/Infra players."
    },
    "RBI Policy Rate Cut (-25/50 bps)": {
        "probabilities": [0.65, 0.30, 0.05],
        "sectors": {
            "Banking/BFSI": 2.2, "IT Sector": 0.8, "Auto/Vehicles": 2.5, "Pharma": 0.5,
            "FMCG": 1.2, "Infra/Capex": 2.0, "Metals": 1.0, "Oil & Gas": 0.5, "Realty": 3.0, "Power": 1.2
        },
        "description": "Liquidity booster. Fuels immediate interest-rate sensitives: Real Estate, Auto, NBFCs, and capital goods.",
        "playbook": "Aggressively enter Realty leaders, Auto OEMs, and Mid-cap Capital goods stocks. Reduce weights in defensive Pharma."
    },
    "Union Budget Capex-Heavy Surprise": {
        "probabilities": [0.70, 0.25, 0.05],
        "sectors": {
            "Banking/BFSI": 1.5, "IT Sector": 0.2, "Auto/Vehicles": 1.0, "Pharma": 0.0,
            "FMCG": 0.5, "Infra/Capex": 3.5, "Metals": 2.2, "Oil & Gas": 0.8, "Realty": 2.0, "Power": 1.8
        },
        "description": "Accelerates long-term national building projects. Substantial fiscal pushes to Railways, Defense, Roads, and Green energy corridors.",
        "playbook": "Long positions in Defense EPC contracting corporations, Public Sector infrastructure lenders, and domestic Cement manufacturers."
    },
    "Crude Oil Spike to $100+": {
        "probabilities": [0.05, 0.40, 0.55],
        "sectors": {
            "Banking/BFSI": -1.2, "IT Sector": 0.0, "Auto/Vehicles": -1.8, "Pharma": -0.2,
            "FMCG": -1.5, "Infra/Capex": -1.0, "Metals": 0.5, "Oil & Gas": 1.5, "Realty": -1.2, "Power": -0.8
        },
        "description": "India imports 80%+ of its crude requirements. High oil prices pressure inflation, devalue the INR, and directly damage margin lines of paints, chemicals, and aviation names.",
        "playbook": "Hedge with upstream Oil & Gas producers (ONGC). Cut allocation in Paints, Tires, and Logistics."
    }
}

# ==========================================
# 6. HEADER & SIDEBAR PANELS
# ==========================================
st.title("🇮🇳 Indian Trading Skills & AI Analytics Terminal")
st.caption("Quantitative Technical VCP Screener, Black-Scholes Derivative Payload Engine, and Gemini AI Trading Analyst")

with st.sidebar:
    st.header("🔑 Authentication & Setup")
    api_key_input = st.text_input("Enter Gemini API Key", type="password", help="Input your Google Gemini API key to activate the intelligent agent.")

    # Check fallback for convenience
    gemini_key = api_key_input if api_key_input else os.getenv("GEMINI_API_KEY", "")

    if gemini_key:
        st.success("Gemini API Key Connected!")
    else:
        st.warning("Please provide an API Key to enable the AI Market Copilot.")

    st.markdown("---")
    st.header("⚙️ Risk & Parameter Configuration")
    acc_size = st.number_input("Account Equity Size (₹)", min_value=10000, max_value=100000000, value=500000, step=50000)
    risk_pct = st.slider("Risk Per Trade (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25)
    max_portfolio_risk = (acc_size * risk_pct) / 100.0

    st.metric(label="Maximum Allowed Capital Risk", value=f"₹{max_portfolio_risk:,.2f}")

    st.markdown("---")
    st.info("""
    **Indian Market Hours Notice:**
    - NSE/BSE Equity & F&O: 09:15 to 15:30 IST.
    - Currency Derivatives: 09:00 to 17:00 IST.
    - Settlement Period: T+1 Rolling Cycle.
    """)

# ==========================================
# 7. MAIN INTERACTIVE DASHBOARD TABS
# ==========================================
tab_screener, tab_options, tab_macro, tab_ai = st.tabs([
    "📈 NSE VCP Technical Screener",
    "🛡️ Options Strategy pricing & Payoffs",
    "🔮 Macro & Event Scenario Analyzer",
    "💬 AI Market Co-pilot"
])

# ------------------------------------------
# TAB 1: VOLATILITY CONTRACTION PATTERN (VCP) SCREENER
# ------------------------------------------
with tab_screener:
    st.header("Mark Minervini's VCP & Trend Template Scanner")
    st.write("Identifies high-momentum Indian stocks undergoing consolidation narrowing before explosive breakout moves.")

    universe_selection = st.selectbox("Select Scanning Universe", ["Nifty 50 Selected", "Auto-Breakouts & Midcaps", "Custom Tickers"])

    if universe_selection == "Custom Tickers":
        custom_tickers_str = st.text_input("Enter NSE Tickers (comma-separated, without .NS)", "RELIANCE,TCS,TATASTEEL,M&M")
        tickers_to_scan = [t.strip().upper() for t in custom_tickers_str.split(",") if t.strip()]
    else:
        tickers_to_scan = NIFTY_TICKERS[universe_selection]

    if st.button("🚀 Start Scan Execution"):
        progress_bar = st.progress(0.0)
        results = []

        for idx, ticker in enumerate(tickers_to_scan):
            progress_val = (idx + 1) / len(tickers_to_scan)
            progress_bar.progress(progress_val)

            res, err = fetch_and_evaluate_vcp(ticker)
            if res:
                results.append(res)

        progress_bar.empty()

        if results:
            df_results = pd.DataFrame(results)
            df_sorted = df_results.sort_values(by="Composite VCP Score", ascending=False)

            st.subheader("📊 VCP Leaderboard & Scores")
            st.dataframe(df_sorted, use_container_width=True)

            # Position Sizing Recommendations based on Risk
            st.subheader("🎯 Position Sizing Recommendations")
            st.write(f"Sizing computed based on maximum portfolio capital risk of **₹{max_portfolio_risk:,.2f}**")

            sizing_data = []
            for r in results:
                price = r["Price"]
                # Assume a standard ATR or technical stop loss of 5% for calculations
                stop_loss_dist = price * 0.05
                shares_to_buy = int(max_portfolio_risk / stop_loss_dist) if stop_loss_dist > 0 else 0
                trade_value = shares_to_buy * price

                sizing_data.append({
                    "Ticker": r["Ticker"],
                    "Stock Price": f"₹{price:,.2f}",
                    "Assumed Stop Loss (5%)": f"₹{(price * 0.95):,.2f}",
                    "Recommended Shares": f"{shares_to_buy:,} units",
                    "Total Exposure Value": f"₹{trade_value:,.2f}",
                    "Max Risk Cap Limit": f"₹{max_portfolio_risk:,.2f}"
                })

            st.table(sizing_data)
        else:
            st.error("Could not download live pricing for any tickers. Please check internet connections or ticker syntax.")

# ------------------------------------------
# TAB 2: OPTIONS STRATEGY PRICING & PAYOFFS
# ------------------------------------------
with tab_options:
    st.header("Black-Scholes Options Greeks & Payne payoff Simulator")

    col_input1, col_input2, col_input3 = st.columns(3)
    with col_input1:
        spot_price = st.number_value = st.number_input("Underlying Asset Price (S)", min_value=10.0, value=24200.0, step=50.0)
        strike_price = st.number_input("Option Strike Price (K)", min_value=10.0, value=24200.0, step=50.0)
    with col_input2:
        days_to_expiry = st.number_input("Days to Expiry (Days)", min_value=1.0, max_value=365.0, value=7.0, step=1.0)
        risk_free_rate = st.number_input("Risk Free Rate (e.g. RBI Repo rate %)", min_value=0.0, max_value=20.0, value=6.5) / 100.0
    with col_input3:
        annual_volatility = st.number_input("Annual Volatility % (IV/HV)", min_value=1.0, max_value=150.0, value=15.0) / 100.0
        option_strategy = st.selectbox("Options Payload Strategy", [
            "Single Contract (Call/Put)",
            "Bull Call Spread",
            "Bear Put Spread",
            "Straddle",
            "Strangle",
            "Iron Condor"
        ])

    time_to_expiry_years = days_to_expiry / 365.0

    # Calculate Base Option Prices
    call_stats = BlackScholes.price_and_greeks(spot_price, strike_price, time_to_expiry_years, risk_free_rate, annual_volatility, "call")
    put_stats = BlackScholes.price_and_greeks(spot_price, strike_price, time_to_expiry_years, risk_free_rate, annual_volatility, "put")

    # Display individual Call/Put details
    col_call, col_put = st.columns(2)
    with col_call:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.subheader("🔵 European CALL Option Details")
        st.write(f"**Fair Theoretical Value:** ₹{call_stats['price']:.2f}")
        st.write(f"**Delta:** {call_stats['delta']:.4f} | **Gamma:** {call_stats['gamma']:.6f}")
        st.write(f"**Theta (Daily):** ₹{call_stats['theta']:.2f} | **Vega (1% change):** ₹{call_stats['vega']:.2f}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_put:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.subheader("🔴 European PUT Option Details")
        st.write(f"**Fair Theoretical Value:** ₹{put_stats['price']:.2f}")
        st.write(f"**Delta:** {put_stats['delta']:.4f} | **Gamma:** {put_stats['gamma']:.6f}")
        st.write(f"**Theta (Daily):** ₹{put_stats['theta']:.2f} | **Vega (1% change):** ₹{put_stats['vega']:.2f}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📈 Strategy Payoff Diagram (Expiry)")

    # Simulate a range of spot prices at expiry (-10% to +10%)
    spot_min = spot_price * 0.90
    spot_max = spot_price * 1.10
    sim_spots = np.linspace(spot_min, spot_max, 100)
    payoffs = []

    if option_strategy == "Single Contract (Call/Put)":
        trade_direction = st.radio("Contract Type", ["Buy Call", "Buy Put", "Sell Call", "Sell Put"])
        premium_paid = call_stats["price"] if "Call" in trade_direction else put_stats["price"]
        for s in sim_spots:
            if trade_direction == "Buy Call":
                payoff = max(0, s - strike_price) - premium_paid
            elif trade_direction == "Sell Call":
                payoff = premium_paid - max(0, s - strike_price)
            elif trade_direction == "Buy Put":
                payoff = max(0, strike_price - s) - premium_paid
            else:
                payoff = premium_paid - max(0, strike_price - s)
            payoffs.append(payoff)

    elif option_strategy == "Bull Call Spread":
        buy_strike = strike_price
        sell_strike = strike_price + 100
        premium_debit = BlackScholes.price_and_greeks(spot_price, buy_strike, time_to_expiry_years, risk_free_rate, annual_volatility, "call")["price"] - \
                        BlackScholes.price_and_greeks(spot_price, sell_strike, time_to_expiry_years, risk_free_rate, annual_volatility, "call")["price"]
        for s in sim_spots:
            val_at_exp = max(0, s - buy_strike) - max(0, s - sell_strike)
            payoffs.append(val_at_exp - premium_debit)

    elif option_strategy == "Bear Put Spread":
        buy_strike = strike_price
        sell_strike = strike_price - 100
        premium_debit = BlackScholes.price_and_greeks(spot_price, buy_strike, time_to_expiry_years, risk_free_rate, annual_volatility, "put")["price"] - \
                        BlackScholes.price_and_greeks(spot_price, sell_strike, time_to_expiry_years, risk_free_rate, annual_volatility, "put")["price"]
        for s in sim_spots:
            val_at_exp = max(0, buy_strike - s) - max(0, sell_strike - s)
            payoffs.append(val_at_exp - premium_debit)

    elif option_strategy == "Straddle":
        premium_total = call_stats["price"] + put_stats["price"]
        for s in sim_spots:
            payoffs.append((max(0, s - strike_price) + max(0, strike_price - s)) - premium_total)

    elif option_strategy == "Strangle":
        put_strike = strike_price - 100
        call_strike = strike_price + 100
        premium_total = BlackScholes.price_and_greeks(spot_price, call_strike, time_to_expiry_years, risk_free_rate, annual_volatility, "call")["price"] + \
                        BlackScholes.price_and_greeks(spot_price, put_strike, time_to_expiry_years, risk_free_rate, annual_volatility, "put")["price"]
        for s in sim_spots:
            payoffs.append((max(0, s - call_strike) + max(0, put_strike - s)) - premium_total)

    elif option_strategy == "Iron Condor":
        # Put Side
        put_buy_strike = strike_price - 200
        put_sell_strike = strike_price - 100
        # Call Side
        call_sell_strike = strike_price + 100
        call_buy_strike = strike_price + 200

        premium_net_credit = (
            BlackScholes.price_and_greeks(spot_price, put_sell_strike, time_to_expiry_years, risk_free_rate, annual_volatility, "put")["price"] -
            BlackScholes.price_and_greeks(spot_price, put_buy_strike, time_to_expiry_years, risk_free_rate, annual_volatility, "put")["price"]
        ) + (
            BlackScholes.price_and_greeks(spot_price, call_sell_strike, time_to_expiry_years, risk_free_rate, annual_volatility, "call")["price"] -
            BlackScholes.price_and_greeks(spot_price, call_buy_strike, time_to_expiry_years, risk_free_rate, annual_volatility, "call")["price"]
        )

        for s in sim_spots:
            put_payoff = max(0, put_buy_strike - s) - max(0, put_sell_strike - s)
            call_payoff = max(0, s - call_buy_strike) - max(0, s - call_sell_strike)
            payoffs.append(put_payoff + call_payoff + premium_net_credit)

    # Draw Plotly Figure
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sim_spots, y=payoffs, mode='lines', name='Strategy Payoff', line=dict(color='#2563eb', width=3)))
    fig.add_hline(y=0, line_dash="dash", line_color="#dc2626")
    fig.add_vline(x=spot_price, line_dash="dot", line_color="#10b981", annotation_text="Current Spot Price")

    fig.update_layout(
        title=f"{option_strategy} Payoff Profile at Expiry",
        xaxis_title="Underlying Asset Price (₹)",
        yaxis_title="Expected Profit / Loss (₹)",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#94a3b8")
    )
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------
# TAB 3: MACRO SCENARIO SENSITIVITY ANALYZER
# ------------------------------------------
with tab_macro:
    st.header("Indian Sector Sensitivity & Event Scenario Analyzer")
    st.write("Simulates macro events and models their probability-weighted directional impacts across 10 core NSE industries.")

    selected_event = st.selectbox("Choose Macro / Event Scenario", list(MACRO_SENSITIVITY.keys()))
    event_details = MACRO_SENSITIVITY[selected_event]

    # Layout columns
    col_lh, col_rh = st.columns([1, 1])

    with col_lh:
        st.subheader("📈 Event Description & Scenario Modeling")
        st.write(event_details["description"])
        st.write(f"**Structural Action Playbook:** {event_details['playbook']}")

        # Display Probabilities of Scenarios
        probs = event_details["probabilities"]
        st.markdown("---")
        st.write("**Simulated Phase Probability Weights:**")
        st.write(f"- 🟢 **Bullish Outcome:** {probs[0]*100:.1f}%")
        st.write(f"- 🟡 **Base Case Outcome:** {probs[1]*100:.1f}%")
        st.write(f"- 🔴 **Bearish Outcome:** {probs[2]*100:.1f}%")

    with col_rh:
        st.subheader("🎯 Estimated Sectoral Performance Impact")
        sectors_dict = event_details["sectors"]

        # Convert dictionary to DataFrame for neat visualization
        df_sectors = pd.DataFrame({
            "Sector / Index": list(sectors_dict.keys()),
            "Sensitivity Score": list(sectors_dict.values())
        }).sort_values(by="Sensitivity Score", ascending=False)

        fig_bars = px.bar(
            df_sectors,
            x="Sensitivity Score",
            y="Sector / Index",
            orientation='h',
            color="Sensitivity Score",
            color_continuous_scale=px.colors.diverging.RdYlGn,
            title="Relative Sector Elasticity Index"
        )
        st.plotly_chart(fig_bars, use_container_width=True)

# ------------------------------------------
# TAB 4: AI MARKET CO-PILOT (INTEGRATING GEMINI)
# ------------------------------------------
with tab_ai:
    st.header("🤖 SEBI-Aware Indian Stock Market Assistant")
    st.write("Talk to the Gemini-powered AI Agent trained specifically with the Indian Stock Trading Skills methodology.")

    # Pre-defined prompts for quick action
    st.markdown("**⚡ Quick Prompt Templates:**")
    quick_col1, quick_col2, quick_col3 = st.columns(3)

    with quick_col1:
        q_btn1 = st.button("Evaluate RELIANCE VCP Setup")
    with quick_col2:
        q_btn2 = st.button("Develop Nifty Iron Condor Strategy")
    with quick_col3:
        q_btn3 = st.button("Analyze Union Budget Impact")

    user_msg = ""
    if q_btn1:
        user_msg = "Please conduct a multi-timeframe analysis of RELIANCE on the NSE. Evaluate the technical SMA structure and check if it satisfies Minervini's VCP pattern rules."
    elif q_btn2:
        user_msg = "Formulate a Weekly Options Income strategy using an Iron Condor for Bank Nifty options. Give the strikes, maximum risk, expected reward, and standard management practices."
    elif q_btn3:
        user_msg = "What is the structural stock portfolio impact of a highly expansionary Union Budget with massive capital expenditure allocations on public-sector infrastructure and defence?"

    input_text = st.text_area("Ask the Co-pilot any Stock Market/F&O Question:", value=user_msg, placeholder="Analyze TATAMOTORS, check option strategy, etc...")

    if st.button("💬 Consult Co-Pilot"):
        if not gemini_key:
            st.error("Please provide a Gemini API Key in the sidebar to activate the AI Co-pilot.")
        elif not input_text:
            st.warning("Please type a question or select a template to generate a response.")
        else:
            with st.spinner("AI Co-pilot is reading stock logs and calculating payoffs..."):
                system_prompt = """
                You are 'Indian Trading Skills Copilot', an elite, SEBI-compliant financial research analyst specializing in the Indian stock and derivatives market (NSE & BSE).
                You strictly apply the quantitative methodologies from the 'indian-trading-skills' repository, including:
                1. Mark Minervini's 8 rules of the Trend Template to evaluate breakouts.
                2. Volatility Contraction Pattern (VCP) assessments (volume dry-up, contraction quality).
                3. Precise Black-Scholes pricing logic and Options Greeks (Delta, Gamma, Vega, Theta).
                4. Systematic multi-timeframe analyses (weekly, daily, hourly).
                5. High-tension risk management rules: strict stop-loss, trailing stops (ATR/Chandelier), and Kelly Criterion position sizing.

                Always display monetary metrics in Indian Rupees (₹/Rs.).
                Ensure that your tone is analytical, realistic, highly objective, and compliant. Include professional disclosures reminding the user to do their own due diligence.
                """

                response, err = call_gemini_api(gemini_key, input_text, system_prompt)

                if err:
                    st.error(f"Failed to fetch advice: {err}")
                else:
                    st.markdown("### 📝 Financial Co-pilot Assessment")
                    st.markdown(response)
                    st.info("⚠️ **Standard SEBI Disclaimer:** Stock trading and derivatives involvement carry significant capital risks. Information provided by AI systems is strictly educational. Consult with SEBI-registered financial advisors before executing financial transactions.")

st.markdown("---")
st.write("🚀 Developed for intelligent Indian stock market analysis.")