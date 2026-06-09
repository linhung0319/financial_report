import io
import time
import requests
import pandas as pd
import numpy as np

# ============================================================
# 資料來源：stockanalysis.com 的季度財務比率頁面
#   https://stockanalysis.com/stocks/<ticker>/financials/ratios/?p=quarterly
# 取代原本已停用的 FMP API。
#
# 估值方法（與使用者確認）：
#   1. 目前股價       ← 表格 "Last Close Price" 的 Current 欄
#   2. 當前 Forward PE ← 表格 "Forward PE" 的 Current 欄
#   3. Forward EPS    = 目前股價 / 當前 Forward PE
#   4. 歷史 PE 區間    ← 表格 "PE Ratio"（trailing）各季度值的 20/50/80 百分位
#   5. 便宜/合理/昂貴價 = Forward EPS × 各百分位 PE
# 全部資料皆來自同一個美股來源（美金計價），TSM 會自動抓到美股 ADR。
# ============================================================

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


def fetch_ratios_table(ticker):
    """
    抓取並解析 stockanalysis.com 的季度財務比率表。
    回傳一個以「列名」(例如 'PE Ratio') 為 index 的 DataFrame；失敗則回 None。
    """
    slug = ticker.lower().replace("-", ".")  # 例如 BRK-B -> brk.b
    url = f"https://stockanalysis.com/stocks/{slug}/financials/ratios/?p=quarterly"
    try:
        res = requests.get(url, headers=HEADERS, timeout=20)
        if res.status_code != 200:
            print(f"⚠️ {ticker} 頁面回應 {res.status_code}，跳過。")
            return None
        tables = pd.read_html(io.StringIO(res.text))
        if not tables:
            print(f"⚠️ {ticker} 頁面找不到資料表，跳過。")
            return None
        df = tables[0]
        # 第一欄是列名 (例如 'PE Ratio')，設為 index 方便用列名取值
        return df.set_index(df.columns[0])
    except Exception as e:
        print(f"❌ 抓取 {ticker} 時發生錯誤: {e}")
        return None


def fetch_overview(ticker):
    """
    從 stockanalysis 的 overview API 取得即時摘要 (forwardPE / peRatio 等)。
    主要當作 Forward PE 的備援來源 (外國公司/ADR 的比率表常常缺 'Forward PE' 這一列)。
    回傳 dict；失敗回 {}。
    """
    api_ticker = ticker.replace("-", ".").upper()  # 例如 BRK-B -> BRK.B
    url = f"https://stockanalysis.com/api/symbol/s/{api_ticker}/overview"
    try:
        res = requests.get(url, headers=HEADERS, timeout=20)
        if res.status_code == 200:
            return res.json().get("data", {}) or {}
    except Exception:
        pass
    return {}


def _to_float(value):
    """把表格字串 (可能含逗號、'-'、'n/a'、'%') 轉成 float；無法轉換回 None。"""
    if value is None:
        return None
    s = str(value).strip().replace(",", "").replace("%", "")
    if s in ("", "-", "—", "n/a", "N/A", "nan", "NaN"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _current_value(df, row_label):
    """取得某一列在 'Current' 欄的數值。"""
    if row_label not in df.index:
        return None
    row = df.loc[row_label]
    for col in df.columns:
        # 欄位是 MultiIndex，第一層是期別 ('Current'、'Q3 2026' ...)
        level0 = col[0] if isinstance(col, tuple) else col
        if level0 == "Current":
            return _to_float(row[col])
    return None


def _historical_values(df, row_label):
    """取得某一列「所有季度」(排除 Current) 的數值清單。"""
    if row_label not in df.index:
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


def get_stock_valuation(ticker):
    """依 stockanalysis.com 資料計算單一股票的估值區間。"""
    df = fetch_ratios_table(ticker)
    if df is None:
        return None

    current_price = _current_value(df, "Last Close Price")
    forward_pe = _current_value(df, "Forward PE")
    current_pe = _current_value(df, "PE Ratio")

    # 外國公司/ADR (例如 TSM、BRK.B、ASML) 的比率表常缺 'Forward PE' 這一列，
    # 改用 overview API 的 forwardPE 作為備援。
    if not forward_pe or forward_pe <= 0:
        overview = fetch_overview(ticker)
        forward_pe = _to_float(overview.get("forwardPE")) or forward_pe
        if not current_pe:
            current_pe = _to_float(overview.get("peRatio"))

    if not current_price:
        print(f"⚠️ {ticker} 缺乏有效股價，跳過計算。")
        return None
    if not forward_pe or forward_pe <= 0:
        print(f"⚠️ {ticker} 缺乏有效 Forward PE，無法推算 Forward EPS，跳過。")
        return None

    # Forward EPS = 股價 / 當前 Forward PE
    forward_eps = current_price / forward_pe

    # 建立歷史 PE 區間 (使用 'PE Ratio' 這一排，並清除極端異常值)
    pe_list = [pe for pe in _historical_values(df, "PE Ratio") if 2.0 < pe < 120.0]

    # 若有效季度太少，優雅降級：以當前 PE 為基準展開安全邊際
    if len(pe_list) < 3:
        base_pe = current_pe if (current_pe and 2.0 < current_pe < 120.0) else 25.0
        pe_list = [base_pe * 0.75, base_pe, base_pe * 1.25]

    # 計算 20%、50%、80% 的歷史本益比百分位數
    pe_20 = np.percentile(pe_list, 20)
    pe_50 = np.percentile(pe_list, 50)
    pe_80 = np.percentile(pe_list, 80)

    # 以 Forward EPS 還原出三大估值價位 (便宜、合理、昂貴)
    cheap_price = forward_eps * pe_20
    fair_price = forward_eps * pe_50
    expensive_price = forward_eps * pe_80

    # 判定當前股價所處的位階
    if current_price < cheap_price:
        status = "🟢 偏低 (低於便宜價)"
    elif cheap_price <= current_price < fair_price:
        status = "🔵 合理-偏低區間"
    elif fair_price <= current_price < expensive_price:
        status = "🟡 偏高-合理區間"
    else:
        status = "🔴 偏高 (高於昂貴價)"

    return {
        "股票代號": ticker,
        "目前股價": round(current_price, 2),
        "Forward PE": round(forward_pe, 2),
        "Forward EPS": round(forward_eps, 2),
        "便宜價 (20%)": round(cheap_price, 2),
        "合理價 (50%)": round(fair_price, 2),
        "昂貴價 (80%)": round(expensive_price, 2),
        "目前位階評估": status,
    }


# 主程式進入點
if __name__ == "__main__":
    print("==========================================================")
    print(" 📈 stockanalysis.com 資料源 - Forward EPS 估值自動化程式")
    print("==========================================================")
    print("🚀 開始從 stockanalysis.com 抓取季度本益比並計算估值...")

    results = []
    for ticker in target_tickers:
        print(f" 🔄 正在分析: {ticker} ...")
        stock_data = get_stock_valuation(ticker)
        if stock_data:
            results.append(stock_data)
        time.sleep(0.7)  # 禮貌性延遲，避免被擋

    if not results:
        print("❌ 未能成功獲取任何股票的數據，請確認網路連線或來源網站是否異動。")
        exit(1)

    # 轉換成 Pandas DataFrame 整理
    df = pd.DataFrame(results)

    display_cols = [
        "股票代號", "目前股價", "Forward PE", "Forward EPS",
        "便宜價 (20%)", "合理價 (50%)", "昂貴價 (80%)", "目前位階評估"
    ]
    df_display = df[display_cols]

    # 轉換成標準 Markdown 表格格式
    markdown_table = df_display.to_markdown(index=False)

    # 自動將結果儲存成 Markdown 報告檔案
    report_filename = "stockanalysis_valuation_report.md"
    with open(report_filename, "w", encoding="utf-8") as f:
        f.write("# 📊 stockanalysis.com 資料源 - Forward EPS 估值報告\n\n")
        f.write(
            "本報告資料來自 `https://stockanalysis.com/stocks/<ticker>/financials/ratios/?p=quarterly`，"
            "全部以美金計價。\n\n"
        )
        f.write("**估值方法：**\n\n")
        f.write("- `Forward EPS = 目前股價 ÷ 當前 Forward PE`\n")
        f.write("- 取歷史「PE Ratio」(trailing) 各季度值的 20% / 50% / 80% 百分位\n")
        f.write("- `便宜 / 合理 / 昂貴價 = Forward EPS × 各百分位 PE`\n\n")
        f.write("### 🧭 最新估值評估一覽表\n\n")
        f.write(markdown_table)
        f.write(
            "\n\n*備註：採用 Forward EPS 乘上歷史本益比區間。TSM 為美股 ADR (美金)，"
            "已避免台股單位與歷史拆股誤差。*"
        )

    print("\n=== ✨ 估值計算完成 ===")
    print(markdown_table)
    print(f"\n💾 估值報告已成功儲存至: {report_filename}")
