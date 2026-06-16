import io
import time
import requests
import pandas as pd

# ============================================================
# 資料來源：stockanalysis.com（全部美金計價，TSM 自動抓美股 ADR）
#
# 估值方法（可解釋、前瞻到明年的「合理價區間」）— 兩者並列 + 綜合訊號：
#   (A) 分析師 12 個月目標價區間（低 / 中 / 高）
#   (B) 基本面：Forward EPS × 成長合理 PE（PEG 概念：成長 g% ⇒ 合理約 g 倍）
#   綜合合理價 = (A 中位數 + B 合理價) 平均；可買價 = 合理價 ×(1 - 安全邊際)
# 取代舊的「歷史 PE 百分位」法（百分位混合了不同估值時期，無法描述明年）。
# ============================================================

# ---- 可調整參數 ----
MARGIN_OF_SAFETY = 0.25   # 安全邊際：現價需低於合理價 25%+ 才算「可買」
PEG_FACTOR = 1.0          # 成長合理 PE = 成長率% × 此係數（1.0 = 經典 PEG）
PE_FLOOR = 10.0           # 合理 PE 下限
PE_CAP = 40.0             # 合理 PE 上限
BAND = 0.20               # 基本面合理價上下各 ±20% 形成區間
GROWTH_MAX_VALID = 150.0  # 成長率超過此值視為不可靠（景氣循環股如 MU），改用分析師端
                          # （PE 已被 PE_CAP 上限保護，故一般高成長股仍可採用基本面）

# 目標股票清單 (共 19 檔)
target_tickers = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO",
    "BRK-B", "LLY", "JPM", "TSM", "ORCL", "ASML", "AMD",
    "ANET", "PLTR", "DELL", "MU", "SNPS"
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


# ------------------------------------------------------------
# 解析小工具
# ------------------------------------------------------------
def _to_float(value):
    """把字串 (可能含逗號、'-'、'n/a'、'%') 轉成 float；無法轉換回 None。"""
    if value is None:
        return None
    s = str(value).strip().replace(",", "").replace("%", "")
    if s in ("", "-", "—", "n/a", "N/A", "nan", "NaN", "Pro", "Upgrade"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _money_to_float(value):
    """把 '$1,750' 之類字串轉成 float。"""
    if value is None:
        return None
    return _to_float(str(value).replace("$", ""))


# ------------------------------------------------------------
# 資料抓取
# ------------------------------------------------------------
def fetch_ratios_table(ticker):
    """抓季度比率表，回傳以列名為 index 的 DataFrame（主要為了取目前股價）；失敗回 None。"""
    slug = ticker.lower().replace("-", ".")
    url = f"https://stockanalysis.com/stocks/{slug}/financials/ratios/?p=quarterly"
    try:
        res = requests.get(url, headers=HEADERS, timeout=20)
        if res.status_code != 200:
            return None
        tables = pd.read_html(io.StringIO(res.text))
        if not tables:
            return None
        df = tables[0]
        return df.set_index(df.columns[0])
    except Exception:
        return None


def fetch_overview(ticker):
    """overview API：取得 forwardPE / peRatio / 評等 / 歷史成長等；失敗回 {}。"""
    api_ticker = ticker.replace("-", ".").upper()
    url = f"https://stockanalysis.com/api/symbol/s/{api_ticker}/overview"
    try:
        res = requests.get(url, headers=HEADERS, timeout=20)
        if res.status_code == 200:
            return res.json().get("data", {}) or {}
    except Exception:
        pass
    return {}


def fetch_forecast(ticker):
    """
    抓 forecast 頁面，回傳分析師目標價(低/中/高) 與 預估 EPS 成長%。
    以「表格內容」定位（不依賴固定索引）。缺值的欄位回 None。
    """
    slug = ticker.lower().replace("-", ".")
    url = f"https://stockanalysis.com/stocks/{slug}/forecast/"
    out = {"target_low": None, "target_median": None, "target_high": None, "eps_growth": None}
    try:
        res = requests.get(url, headers=HEADERS, timeout=20)
        if res.status_code != 200:
            return out
        tables = pd.read_html(io.StringIO(res.text))
    except Exception:
        return out

    for t in tables:
        if isinstance(t.columns, pd.MultiIndex):
            continue  # 我們需要的兩張表都是單層欄位
        cols = [str(c) for c in t.columns]
        first_col = t.columns[0]
        col0_vals = t[first_col].astype(str).tolist()

        # (1) 分析師目標價表：有 Low / High 欄，且有一列叫 'Price'
        if "Low" in cols and "High" in cols and "Price" in col0_vals:
            row = t[t[first_col].astype(str) == "Price"].iloc[0]
            out["target_low"] = _money_to_float(row.get("Low"))
            out["target_high"] = _money_to_float(row.get("High"))
            out["target_median"] = (
                _money_to_float(row.get("Median")) or _money_to_float(row.get("Average"))
            )

        # (2) EPS 成長表：第一欄叫 'EPS Growth'，取 'Avg' 列、最近年度(第2欄)
        if str(first_col) == "EPS Growth":
            sub = t[t[first_col].astype(str) == "Avg"]
            if not sub.empty and t.shape[1] >= 2:
                out["eps_growth"] = _to_float(sub.iloc[0, 1])

    return out


def _current_value(df, row_label):
    """取得比率表某一列在 'Current' 欄的數值。"""
    if df is None or row_label not in df.index:
        return None
    row = df.loc[row_label]
    for col in df.columns:
        level0 = col[0] if isinstance(col, tuple) else col
        if level0 == "Current":
            return _to_float(row[col])
    return None


# ------------------------------------------------------------
# 估值計算
# ------------------------------------------------------------
def _fmt(x):
    return round(x, 2) if isinstance(x, (int, float)) else "n/a"


def get_stock_valuation(ticker):
    df = fetch_ratios_table(ticker)
    overview = fetch_overview(ticker)
    forecast = fetch_forecast(ticker)

    # 目前股價（比率表 Current 欄）
    current_price = _current_value(df, "Last Close Price")
    if not current_price:
        print(f"⚠️ {ticker} 缺乏有效股價，跳過。")
        return None

    # Forward PE（比率表優先，缺則用 overview）
    forward_pe = _current_value(df, "Forward PE")
    if not forward_pe or forward_pe <= 0:
        forward_pe = _to_float(overview.get("forwardPE"))

    # Forward EPS = 股價 / Forward PE
    fwd_eps = current_price / forward_pe if (forward_pe and forward_pe > 0) else None

    # 預估 EPS 成長%（forecast 優先，缺則用 overview 最近一年歷史成長）
    g = forecast.get("eps_growth")
    if g is None:
        chart = overview.get("financialChart") or []
        if chart:
            g = _to_float(chart[-1].get("earningsGrowth"))

    # (B) 基本面合理價：Forward EPS × 成長合理 PE（PEG）
    fund_fair = fund_low = fund_high = None
    justified_pe = None
    if fwd_eps and g is not None and 0 < g <= GROWTH_MAX_VALID:
        justified_pe = min(max(g * PEG_FACTOR, PE_FLOOR), PE_CAP)
        fund_fair = fwd_eps * justified_pe
        fund_low = fund_fair * (1 - BAND)
        fund_high = fund_fair * (1 + BAND)

    # (A) 分析師目標價區間
    t_low = forecast.get("target_low")
    t_med = forecast.get("target_median")
    t_high = forecast.get("target_high")

    # 綜合（兩者並列取平均）
    fair_parts = [x for x in (fund_fair, t_med) if x]
    if not fair_parts:
        print(f"⚠️ {ticker} 缺乏估值依據（無 Forward PE/成長率，也無分析師目標），跳過。")
        return None
    fair = sum(fair_parts) / len(fair_parts)

    low_parts = [x for x in (fund_low, t_low) if x]
    high_parts = [x for x in (fund_high, t_high) if x]
    range_low = sum(low_parts) / len(low_parts) if low_parts else None
    range_high = sum(high_parts) / len(high_parts) if high_parts else None

    buy_price = fair * (1 - MARGIN_OF_SAFETY)
    upside = (fair - current_price) / current_price * 100

    # 綜合訊號
    if current_price < buy_price:
        signal = "🟢 可買 (低於合理價25%+)"
    elif current_price < fair:
        signal = "🔵 接近合理 (可分批/觀望)"
    elif range_high and current_price < range_high:
        signal = "🟡 偏貴"
    else:
        signal = "🔴 過貴"

    # 分析師目標價顯示字串
    if t_low and t_med and t_high:
        analyst_str = f"{t_low:.0f} / {t_med:.0f} / {t_high:.0f}"
    else:
        analyst_str = "n/a"

    return {
        "股票代號": ticker,
        "目前股價": _fmt(current_price),
        "Forward EPS": _fmt(fwd_eps) if fwd_eps else "n/a",
        "預估成長%": (f"{g:.1f}%" if g is not None else "n/a"),
        "基本面合理價": _fmt(fund_fair) if fund_fair else "n/a",
        "分析師目標(低/中/高)": analyst_str,
        "綜合合理價": _fmt(fair),
        "估值區間": (f"{range_low:.0f} ~ {range_high:.0f}"
                     if (range_low and range_high) else "n/a"),
        "可買價(MoS25%)": _fmt(buy_price),
        "距合理價%": f"{upside:+.0f}%",
        "評等": overview.get("analysts", "-"),
        "綜合訊號": signal,
    }


# ------------------------------------------------------------
# 主程式
# ------------------------------------------------------------
if __name__ == "__main__":
    print("==========================================================")
    print(" 📈 前瞻式估值 (分析師目標價 + 成長合理PE) - stockanalysis.com")
    print("==========================================================")

    results = []
    for ticker in target_tickers:
        print(f" 🔄 正在分析: {ticker} ...")
        data = get_stock_valuation(ticker)
        if data:
            results.append(data)
        time.sleep(0.7)  # 禮貌性延遲

    if not results:
        print("❌ 未能成功獲取任何股票的數據。")
        exit(1)

    df = pd.DataFrame(results)
    markdown_table = df.to_markdown(index=False)

    report_filename = "forward_valuation_report.md"
    with open(report_filename, "w", encoding="utf-8") as f:
        f.write("# 📊 前瞻式估值報告（預測明年合理價區間）\n\n")
        f.write("資料來源：`stockanalysis.com`（全部美金計價）。\n\n")
        f.write("## 🧠 這份報告怎麼看（白話說明）\n\n")
        f.write(
            "舊方法用「過去 5 年本益比的百分位」估值，但近年科技股的合理倍數變化太大"
            "（2021 偏高 → 2022 收縮 → AI 行情），把不同時期平均起來其實無法描述明年。"
            "因此改用**兩個前瞻、可解釋的角度**，再給一個綜合判斷：\n\n"
        )
        f.write(
            "- **(A) 分析師目標價（低/中/高）**：40–60 位專業分析師對未來 12 個月的「目標股價」預測，"
            "每週更新。把它當成「市場專家覺得明年值多少」。\n"
        )
        f.write(
            "- **(B) 基本面合理價 = Forward EPS × 成長合理 PE**：用 PEG 概念——"
            "「一家每年成長 g% 的公司，大約值 g 倍本益比」。例如預估成長 20%，合理本益比就抓約 20 倍。"
            f"（本報告用 PEG 係數 {PEG_FACTOR}，本益比上限 {PE_CAP:.0f}、下限 {PE_FLOOR:.0f}）\n"
        )
        f.write(
            f"- **綜合合理價** = (A 中位數 + B 合理價) 取平均。\n"
            f"- **可買價** = 綜合合理價 ×(1 − 安全邊際 {MARGIN_OF_SAFETY:.0%})："
            "預留犯錯空間，現價低於這條線才視為「划算」。\n\n"
        )
        f.write(
            "**訊號燈**：🟢 可買（現價低於合理價 25%+）｜🔵 接近合理（可分批/觀望）｜"
            "🟡 偏貴｜🔴 過貴。`距合理價%` 是現價漲到合理價還有多少空間。\n\n"
        )
        f.write("## 🧭 估值評估一覽表\n\n")
        f.write(markdown_table)
        f.write(
            "\n\n> ⚠️ 備註：景氣循環股（如記憶體 MU）成長率忽高忽低，PEG 不準，"
            "此時基本面欄可能顯示 n/a 而主要採用分析師目標價。"
            "分析師目標價反映市場共識，可能偏樂觀。本報告僅供學習參考，**非投資建議**。\n"
        )

    print("\n=== ✨ 估值計算完成 ===")
    print(markdown_table)
    print(f"\n💾 報告已儲存至: {report_filename}")
