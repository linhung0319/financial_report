import io
import time
import requests
import numpy as np
import pandas as pd

# ============================================================
# 資料來源：stockanalysis.com（全部美金計價，TSM 自動抓美股 ADR）
#
# 估值方法（可解釋、前瞻到明年的「合理價區間」）— 兩者並列 + 綜合訊號：
#   (A) 分析師 12 個月目標價區間（低 / 中 / 高）
#   (B) 基本面：獨立共識 Forward EPS × 合理 PE（對歷史 trailing PE 做「阻尼趨勢回歸」預測明年倍數）
#   綜合合理價 = (A 中位數 + B 合理價) 平均；可買價 = 合理價 ×(1 - 安全邊際)
#
# 兩個關鍵修正（取代舊版）：
#   1. Forward EPS 改抓「預測頁的美元共識 EPS」，不再用「現價 ÷ Forward PE」反推
#      —— 否則基本面合理價會被現價綁住，失去獨立判斷力。
#   2. 合理 PE 改用「歷史 trailing PE 的阻尼趨勢回歸」，取代舊的「成長率 = 合理PE」(PEG)
#      —— PEG 把單一雜訊成長率硬當倍數、又硬切 10/40，會把 META 壓到 10、NVDA 頂到 40。
# ============================================================

# ---- 可調整參數 ----
MARGIN_OF_SAFETY = 0.25      # 安全邊際：現價需低於合理價 25%+ 才算「可買」
PE_FLOOR = 10.0              # 合理 PE 下限
PE_CAP = 40.0               # 合理 PE 上限
BAND = 0.20                 # 基本面合理價上下各 ±20% 形成區間

# 阻尼趨勢回歸參數（決定「合理 PE」）
DAMPING_FACTOR = 0.5        # 預測值 = 趨勢外推 × 此係數 + 歷史中位數 ×(1−此係數)；
                            # 0.5 = 外推與均值各半，抑制「多頭追高」傾向
FORECAST_QUARTERS = 4       # 往未來外推幾季（4 ≈ 明年）
MIN_PE_POINTS = 5           # 有效季數少於此值就不外推，直接用歷史中位數（穩健降級）
PE_WINDOW_QUARTERS = 12     # 回歸只取最近這麼多季（聚焦近期估值區間，避免古早景氣循環干擾）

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
    out = {
        "target_low": None, "target_median": None, "target_high": None,
        "eps_growth": None, "fwd_eps_consensus": None,
    }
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

        # (3) EPS 美元預估表：第一欄叫 'EPS'（非 'EPS Growth'），取 'Avg' 列、
        #     最近一個「有數字」的年度欄（更遠的年度常被網站鎖成 'Pro' → None）。
        if str(first_col) == "EPS":
            sub = t[t[first_col].astype(str) == "Avg"]
            if not sub.empty:
                for j in range(1, t.shape[1]):       # 由近到遠掃描年度欄
                    v = _money_to_float(sub.iloc[0, j])
                    if v is not None and v > 0:
                        out["fwd_eps_consensus"] = v
                        break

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


def _historical_values(df, row_label):
    """取得某一列「所有季度」(排除 Current) 的數值清單；順序為網站原始的『新 → 舊』。"""
    if df is None or row_label not in df.index:
        return []
    row = df.loc[row_label]
    values = []
    for col in df.columns:
        level0 = col[0] if isinstance(col, tuple) else col
        if level0 == "Current":
            continue
        v = _to_float(row[col])
        if v is not None:
            values.append(v)
    return values


def trend_pe(df):
    """
    用歷史 trailing PE 做「阻尼趨勢回歸」，預測明年的合理 PE。

    步驟：取最近 PE_WINDOW_QUARTERS 季的 PE → 反轉成時間順序 → 線性回歸外推
    FORECAST_QUARTERS 季得 pe_trend → 與歷史中位數 pe_anchor 做阻尼平均 → 夾在 PE_FLOOR~PE_CAP。

    回傳 (pe_damped, pe_trend, pe_anchor, n_used)；資料不足時 pe_trend=None（改用中位數）。
    """
    # _historical_values 為『新→舊』，先取最近窗口再過濾極端值
    window = [p for p in _historical_values(df, "PE Ratio")[:PE_WINDOW_QUARTERS]
              if 2.0 < p < 120.0]
    n = len(window)
    if n == 0:
        # 完全沒有落在合理區間的歷史 PE（如 PLTR 長期 >120）→ 退回當前 PE，但同樣夾上下限
        cur = _current_value(df, "PE Ratio")
        if cur is None:
            return (None, None, None, 0)
        return (min(max(cur, PE_FLOOR), PE_CAP), None, cur, 0)

    anchor = float(np.median(window))
    if n < MIN_PE_POINTS:
        # 季數太少，回歸不可靠，直接用中位數（穩健降級）
        return (min(max(anchor, PE_FLOOR), PE_CAP), None, anchor, n)

    series = list(reversed(window))            # 轉成『舊→新』時間順序
    x = np.arange(n)
    slope, intercept = np.polyfit(x, series, 1)
    pe_trend = float(slope * (n - 1 + FORECAST_QUARTERS) + intercept)
    pe_damped = DAMPING_FACTOR * pe_trend + (1 - DAMPING_FACTOR) * anchor
    pe_damped = min(max(pe_damped, PE_FLOOR), PE_CAP)
    return (pe_damped, pe_trend, anchor, n)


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

    # Forward PE（比率表優先，缺則用 overview）— 僅作為缺共識 EPS 時的備援推算用
    forward_pe = _current_value(df, "Forward PE")
    if not forward_pe or forward_pe <= 0:
        forward_pe = _to_float(overview.get("forwardPE"))

    # Forward EPS：優先用「預測頁的獨立共識 EPS（美元）」，
    # 找不到（或單位不一致）才退回舊的「現價 ÷ Forward PE」並標明來源（後者會被現價綁住）。
    fwd_eps = forecast.get("fwd_eps_consensus")
    eps_source = None
    if fwd_eps and fwd_eps > 0:
        # 健全性檢查：共識 EPS 推出的 forward PE 應與市場 Forward PE 同量級。
        # 否則多半是「股別/幣別不一致」（如 TSM ADR 價 vs 母股或台幣 EPS）→ 視為不可信。
        implied_pe = current_price / fwd_eps
        if forward_pe and forward_pe > 0 and not (0.4 * forward_pe <= implied_pe <= 2.5 * forward_pe):
            fwd_eps = None
        else:
            eps_source = "共識預估"
    if not fwd_eps:
        fwd_eps = current_price / forward_pe if (forward_pe and forward_pe > 0) else None
        eps_source = "現價反推(備援)" if fwd_eps else "n/a"

    # 預估 EPS 成長%（forecast 優先，缺則用 overview）— 僅供顯示參考，不再決定倍數
    g = forecast.get("eps_growth")
    if g is None:
        chart = overview.get("financialChart") or []
        if chart:
            g = _to_float(chart[-1].get("earningsGrowth"))

    # 合理 PE：對歷史 trailing PE 做阻尼趨勢回歸（取代舊的 PEG 倍數）
    pe_damped, pe_trend, pe_anchor, pe_n = trend_pe(df)

    # (B) 基本面合理價 = Forward EPS × 合理 PE（阻尼趨勢回歸）
    fund_fair = fund_low = fund_high = None
    if fwd_eps and pe_damped:
        fund_fair = fwd_eps * pe_damped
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
        "EPS來源": eps_source,
        "預估成長%": (f"{g:.1f}%" if g is not None else "n/a"),
        "合理PE(阻尼)": _fmt(pe_damped) if pe_damped else "n/a",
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
    print(" 📈 前瞻式估值 (分析師目標價 + 共識EPS×阻尼趨勢回歸PE) - stockanalysis.com")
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
            "用**兩個前瞻、可解釋的角度**估明年的合理價，再給一個綜合判斷。"
            "（更早的版本用「過去 5 年本益比的『百分位』」，但那種做法把 2021 高估、2022 收縮、"
            "AI 行情等完全不同時期平起平坐地混在一起；本版本改成只看『最近幾季的本益比趨勢』，"
            "並做阻尼處理，較能描述明年。）\n\n"
        )
        f.write(
            "- **(A) 分析師目標價（低/中/高）**：40–60 位專業分析師對未來 12 個月的「目標股價」預測，"
            "每週更新。把它當成「市場專家覺得明年值多少」。\n"
        )
        f.write(
            "- **(B) 基本面合理價 = Forward EPS（共識）× 合理 PE（阻尼趨勢回歸）**：\n"
            "    - **Forward EPS** 直接抓「分析師對明年每股盈餘的美元共識」（不再用現價反推，估值才不會被現價綁住）。\n"
            f"    - **合理 PE** 是看「這家公司過去最近 {PE_WINDOW_QUARTERS} 季的本益比走勢」，"
            f"拉一條趨勢線外推到明年（約 {FORECAST_QUARTERS} 季後），"
            f"再用阻尼係數 {DAMPING_FACTOR} 把它拉回歷史中位數附近（一半趨勢、一半中位數），"
            f"最後夾在 {PE_FLOOR:.0f}~{PE_CAP:.0f} 倍之間。`合理PE(阻尼)` 欄就是這個倍數。\n"
        )
        f.write(
            f"- **綜合合理價** = (A 中位數 + B 合理價) 取平均。\n"
            f"- **可買價** = 綜合合理價 ×(1 − 安全邊際 {MARGIN_OF_SAFETY:.0%})："
            "預留犯錯空間，現價低於這條線才視為「划算」。\n\n"
        )
        f.write(
            "**訊號燈**：🟢 可買（現價低於合理價 25%+）｜🔵 接近合理（可分批/觀望）｜"
            "🟡 偏貴｜🔴 過貴。`距合理價%` 是現價漲到合理價還有多少空間。"
            "`EPS來源` 標明 Forward EPS 是「共識預估」還是缺資料時的「現價反推(備援)」。\n\n"
        )
        f.write("## 🧭 估值評估一覽表\n\n")
        f.write(markdown_table)
        f.write(
            "\n\n> ⚠️ **合理 PE 採『動能式趨勢外推』，在多頭高點會系統性偏高**（趨勢線會把近期的漲勢繼續延伸），"
            "所以請務必搭配分析師目標價與安全邊際一起看，不要單看基本面合理價。\n"
            ">\n"
            "> ⚠️ 其他備註：景氣循環股（如記憶體 MU）本益比忽高忽低，趨勢回歸的雜訊較大；"
            "Forward EPS 若顯示 n/a 或來源為「現價反推(備援)」代表共識資料缺漏，可信度較低。"
            "分析師目標價反映市場共識，可能偏樂觀。本報告僅供學習參考，**非投資建議**。\n"
        )

    print("\n=== ✨ 估值計算完成 ===")
    print(markdown_table)
    print(f"\n💾 報告已儲存至: {report_filename}")
