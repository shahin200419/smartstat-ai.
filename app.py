import requests
import os
from flask import Flask, request, render_template
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import base64
from io import BytesIO

# ضع مفتاحك هنا أو استخدم environment variable
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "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")

app = Flask(__name__, template_folder=".")


# ─── AI CHAT ────────────────────────────────────────────────────────────────

def ask_ai(question, df):
    summary = f"""
Dataset info: {df.shape[0]} rows, {df.shape[1]} columns.
Columns: {', '.join(df.columns.tolist())}
Sample data:
{df.head(5).to_string()}
Basic stats:
{df.describe().to_string()}
"""
    prompt = (
        "You are a helpful data analyst. The user uploaded a CSV dataset. "
        "Here is the dataset summary:\n"
        + summary
        + f"\nUser question: {question}\n"
        "Answer clearly and concisely in English only. Use plain numbers only, never use scientific notation."

    )

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "llama-3.3-70b-versatile",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 500
            },
            timeout=15
        )
        data = response.json()
        print(data)  # shows real error
        if "choices" in data:
            return data["choices"][0]["message"]["content"]
        return str(data)
    except Exception as e:
        return f"AI error: {str(e)}"
# ئەم فەنکشنە
# کورتکراوە دروستدەکات پڕۆمپت دەکات و دەداتە grock AI و وەڵام وەردەگرێتە و دەگەڕێنتەوە

# ─── CHART HELPERS ──────────────────────────────────────────────────────────
#ئەم فەنکشنە تایبەتە بە دروستکردن و ئامادەکردنی چارتەکانی ناو وێبەکەمان ڕەنگ و باکگراوند و هتد....
def chart_to_base64(fig):
    # chart dakata string hata naw html habe
    image = BytesIO()
    fig.savefig(image, format="png", bbox_inches="tight", dpi=120,
                facecolor="#111827", edgecolor="none")
    image.seek(0)
    chart = base64.b64encode(image.getvalue()).decode()
    plt.close(fig)
    return chart


def style_ax(ax, fig):
    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#1a2235")
    ax.tick_params(colors="#6b7c99", labelsize=9)
    ax.xaxis.label.set_color("#6b7c99")
    ax.yaxis.label.set_color("#6b7c99")
    ax.title.set_color("#e8f0fe")
    for spine in ax.spines.values():
        spine.set_edgecolor("#1f2d45")
    ax.grid(color="#1f2d45", linestyle="--", linewidth=0.7, alpha=0.6)


# ─── SUMMARY (rule-based) ───────────────────────────────────────────────────

def make_ai_summary(df):
    #ئەو فەنکە تایبەتە بە ڕۆشنبیری گشتی دەربارەی داتاکە
    rows, cols = df.shape #ڕۆو و کۆڵمن حساب دەکا
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    text_cols = df.select_dtypes(include="object").columns.tolist()
    missing_values = int(df.isnull().sum().sum()) #خانەی بەتاڵ حساب دەکا

    summary = f"This dataset contains {rows} rows and {cols} columns. "
    summary += f"It includes {len(numeric_cols)} numeric columns and {len(text_cols)} text columns. "

    if missing_values == 0:
        summary += "The dataset looks clean because there are no missing values. "
    else:
        summary += f"The dataset has {missing_values} missing values, so data cleaning may be required. "

    if numeric_cols:
        highest_average_col = df[numeric_cols].mean().idxmax()
        highest_average_value = round(df[numeric_cols].mean().max(), 2)
        summary += (f"The column with the highest average value is '{highest_average_col}' "
                    f"with an average of {highest_average_value}. ")

    summary += "Overall, this AI analysis helps the user understand the dataset faster and make better decisions."
    return summary
# بەگشتی ڕۆشنبیری گشتی دەدات و کورتی دەکاتەوە لەچەند دێڕێک لە نوسین

# ─── COLUMN COMPARISON ──────────────────────────────────────────────────────
#ئەو فەنکشنە جیاوازی نێوان دوو کۆڵۆمن دەکات بەشێوەیەکی تۆماتیک
#وە دەیگونجێنی لەگەڵ جۆرەکەی
def compare_columns(df, col1, col2):
    result = ""
    if col1 and col2 and col1 in df.columns and col2 in df.columns:
        result += f"Comparing '{col1}' and '{col2}'. "
        is_num1 = pd.api.types.is_numeric_dtype(df[col1])
        is_num2 = pd.api.types.is_numeric_dtype(df[col2])

        if is_num1 and is_num2:
            avg1 = round(df[col1].mean(), 2)
            avg2 = round(df[col2].mean(), 2)
            corr = round(df[[col1, col2]].corr().iloc[0, 1], 2)
            result += f"{col1} average is {avg1}. {col2} average is {avg2}. "
            result += f"Correlation: {corr}. "
            if corr > 0.7:
                result += "Strong positive relationship."
            elif corr > 0.3:
                result += "Moderate relationship."
            else:
                result += "Weak relationship."

        elif not is_num1 and is_num2:
            grouped = df.groupby(col1)[col2].mean().sort_values(ascending=False)
            top = grouped.idxmax()
            top_val = round(grouped.max(), 2)
            low = grouped.idxmin()
            low_val = round(grouped.min(), 2)
            result += (f"Average of '{col2}' per '{col1}': "
                       f"highest is '{top}' ({top_val}), lowest is '{low}' ({low_val}). ")
            result += "This shows which category performs better."

        elif is_num1 and not is_num2:
            grouped = df.groupby(col2)[col1].mean().sort_values(ascending=False)
            top = grouped.idxmax()
            top_val = round(grouped.max(), 2)
            low = grouped.idxmin()
            low_val = round(grouped.min(), 2)
            result += (f"Average of '{col1}' per '{col2}': "
                       f"highest is '{top}' ({top_val}), lowest is '{low}' ({low_val}). ")
            result += "This shows performance differences between categories."

        else:
            counts = df[col1].value_counts().head(3)
            result += f"Both columns are categorical. Most common in '{col1}': "
            for i, v in counts.items():
                result += f"{i} ({v} times), "
    return result


# ─── COMPARISON CHARTS ──────────────────────────────────────────────────────
#ئەم فانکشنە بەرپرسیارە لە دروستکردنی جارت بۆ جیاوازی کردنی نێوان دوو کۆڵۆمن
def make_comparison_charts(df, col1, col2):
    #هەردوو عەمود دەبا چارت لۆ هەردووکیان دروست دەکا بەپەی تایبەتی وەلەسەر شێوەی لیست دەیگەڕێنتەوە
    charts = []
    if not (col1 and col2 and col1 in df.columns and col2 in df.columns):
        return charts

    is_num1 = pd.api.types.is_numeric_dtype(df[col1])
    is_num2 = pd.api.types.is_numeric_dtype(df[col2])
    TEAL   = "#00e5c3"
    BLUE   = "#3b82f6"
    PURPLE = "#a855f7"
    ORANGE = "#fb923c"

    if is_num1 and is_num2: #ئەگەر نومێرک بوو ئەوەیتریش نومێرک بوو ئەوا چارتی سکاتچەر دەهێنێت
        clean = df[[col1, col2]].dropna()

        fig, ax = plt.subplots(figsize=(7, 4))
        style_ax(ax, fig)
        ax.scatter(clean[col1], clean[col2], color=TEAL, alpha=0.55, s=30, edgecolors="none")
        m, b = np.polyfit(clean[col1], clean[col2], 1)
        x_line = np.linspace(clean[col1].min(), clean[col1].max(), 100)
        ax.plot(x_line, m * x_line + b, color=BLUE, linewidth=2, linestyle="--")
        ax.set_title(f"Scatter: {col1} vs {col2}", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel(col1); ax.set_ylabel(col2)
        charts.append(chart_to_base64(fig))

        fig, ax = plt.subplots(figsize=(7, 4))
        style_ax(ax, fig)
        ax.hist(clean[col1], bins=20, color=TEAL,   alpha=0.6, label=col1, edgecolor="none")
        ax.hist(clean[col2], bins=20, color=PURPLE, alpha=0.6, label=col2, edgecolor="none")
        ax.legend(facecolor="#1a2235", edgecolor="#1f2d45", labelcolor="#e8f0fe", fontsize=9)
        ax.set_title(f"Distribution Overlap: {col1} vs {col2}", fontsize=12, fontweight="bold", pad=12)
        charts.append(chart_to_base64(fig))

        fig, ax = plt.subplots(figsize=(7, 4))
        style_ax(ax, fig)
        bp = ax.boxplot([clean[col1].values, clean[col2].values],
                        labels=[col1, col2], patch_artist=True,
                        medianprops=dict(color="#0a0e1a", linewidth=2))
        bp["boxes"][0].set_facecolor(TEAL)
        bp["boxes"][1].set_facecolor(BLUE)
        for w in bp["whiskers"]: w.set_color("#6b7c99")
        for c in bp["caps"]:     c.set_color("#6b7c99")
        ax.set_title(f"Box Plot: {col1} vs {col2}", fontsize=12, fontweight="bold", pad=12)
        charts.append(chart_to_base64(fig))

    elif not is_num1 and is_num2:
        grouped = df.groupby(col1)[col2].mean().sort_values(ascending=False).head(10)

        fig, ax = plt.subplots(figsize=(7, max(4, len(grouped) * 0.5)))
        style_ax(ax, fig)
        colors = [TEAL if i == 0 else BLUE if i == len(grouped)-1 else "#2a3f5f"
                  for i in range(len(grouped))]
        bars = ax.barh(grouped.index[::-1], grouped.values[::-1],
                       color=colors[::-1], edgecolor="none", height=0.6)
        for bar, val in zip(bars, grouped.values[::-1]):
            ax.text(bar.get_width() + grouped.max() * 0.01,
                    bar.get_y() + bar.get_height()/2,
                    f"{val:.1f}", va="center", color="#e8f0fe", fontsize=8)
        ax.set_title(f"Avg {col2} by {col1}", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel(f"Average {col2}")
        charts.append(chart_to_base64(fig))

        top6 = df.groupby(col1)[col2].mean().sort_values(ascending=False).head(6)
        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_facecolor("#111827")
        pie_colors = [TEAL, BLUE, PURPLE, ORANGE, "#f472b6", "#facc15"]
        wedges, texts, autotexts = ax.pie(
            top6.values, labels=top6.index, autopct="%1.1f%%",
            colors=pie_colors[:len(top6)], startangle=140,
            wedgeprops=dict(edgecolor="#111827", linewidth=2),
            textprops=dict(color="#e8f0fe", fontsize=9))
        for at in autotexts: at.set_color("#0a0e1a"); at.set_fontweight("bold")
        ax.set_title(f"Share of Avg {col2} by {col1}", fontsize=12,
                     fontweight="bold", color="#e8f0fe", pad=12)
        charts.append(chart_to_base64(fig))

        counts = df[col1].value_counts().head(10)
        fig, ax = plt.subplots(figsize=(7, 4))
        style_ax(ax, fig)
        ax.bar(counts.index, counts.values, color=PURPLE, alpha=0.8, edgecolor="none", width=0.6)
        ax.set_title(f"Count per {col1}", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel(col1); ax.set_ylabel("Count")
        plt.xticks(rotation=35, ha="right")
        charts.append(chart_to_base64(fig))

    elif is_num1 and not is_num2:
        grouped = df.groupby(col2)[col1].mean().sort_values(ascending=False).head(10)

        fig, ax = plt.subplots(figsize=(7, max(4, len(grouped) * 0.5)))
        style_ax(ax, fig)
        colors = [TEAL if i == 0 else BLUE if i == len(grouped)-1 else "#2a3f5f"
                  for i in range(len(grouped))]
        bars = ax.barh(grouped.index[::-1], grouped.values[::-1],
                       color=colors[::-1], edgecolor="none", height=0.6)
        for bar, val in zip(bars, grouped.values[::-1]):
            ax.text(bar.get_width() + grouped.max() * 0.01,
                    bar.get_y() + bar.get_height()/2,
                    f"{val:.1f}", va="center", color="#e8f0fe", fontsize=8)
        ax.set_title(f"Avg {col1} by {col2}", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel(f"Average {col1}")
        charts.append(chart_to_base64(fig))

        top6 = df.groupby(col2)[col1].mean().sort_values(ascending=False).head(6)
        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_facecolor("#111827")
        pie_colors = [TEAL, BLUE, PURPLE, ORANGE, "#f472b6", "#facc15"]
        wedges, texts, autotexts = ax.pie(
            top6.values, labels=top6.index, autopct="%1.1f%%",
            colors=pie_colors[:len(top6)], startangle=140,
            wedgeprops=dict(edgecolor="#111827", linewidth=2),
            textprops=dict(color="#e8f0fe", fontsize=9))
        for at in autotexts: at.set_color("#0a0e1a"); at.set_fontweight("bold")
        ax.set_title(f"Share of Avg {col1} by {col2}", fontsize=12,
                     fontweight="bold", color="#e8f0fe", pad=12)
        charts.append(chart_to_base64(fig))

        counts = df[col2].value_counts().head(10)
        fig, ax = plt.subplots(figsize=(7, 4))
        style_ax(ax, fig)
        ax.bar(counts.index, counts.values, color=PURPLE, alpha=0.8, edgecolor="none", width=0.6)
        ax.set_title(f"Count per {col2}", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel(col2); ax.set_ylabel("Count")
        plt.xticks(rotation=35, ha="right")
        charts.append(chart_to_base64(fig))

    else: #ئەگەر تێکست و تێکست بوو ئەوا باڕ چارت دەهێنێت
        counts1 = df[col1].value_counts().head(8)
        counts2 = df[col2].value_counts().head(8)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, counts, col, color in zip(axes, [counts1, counts2], [col1, col2], [TEAL, BLUE]):
            style_ax(ax, fig)
            ax.bar(counts.index, counts.values, color=color, alpha=0.85, edgecolor="none", width=0.6)
            ax.set_title(f"Top values in {col}", fontsize=11, fontweight="bold", pad=10)
            ax.set_ylabel("Count")
            plt.sca(ax)
            plt.xticks(rotation=35, ha="right", fontsize=8)
        fig.tight_layout(pad=2)
        charts.append(chart_to_base64(fig))

        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_facecolor("#111827")
        pie_colors = [TEAL, BLUE, PURPLE, ORANGE, "#f472b6", "#facc15", "#34d399", "#f87171"]
        top = counts1.head(6)
        wedges, texts, autotexts = ax.pie(
            top.values, labels=top.index, autopct="%1.1f%%",
            colors=pie_colors[:len(top)], startangle=140,
            wedgeprops=dict(edgecolor="#111827", linewidth=2),
            textprops=dict(color="#e8f0fe", fontsize=9))
        for at in autotexts: at.set_color("#0a0e1a"); at.set_fontweight("bold")
        ax.set_title(f"Distribution of {col1}", fontsize=12,
                     fontweight="bold", color="#e8f0fe", pad=12)
        charts.append(chart_to_base64(fig))

    return charts


# ─── MAIN ROUTE ─────────────────────────────────────────────────────────────
#گێت تایبەتە بە چونە ناو وێب
#پۆست تایبەتە بە وەرگرتنی فایلی داتا لە یوزەر
@app.route("/", methods=["GET", "POST"])
def home():
    summary          = None
    comparison       = None
    comparison_charts = []
    stats            = None
    preview          = None
    charts           = []
    columns          = []
    selected_col1    = None
    selected_col2    = None
    ai_answer        = None   # ← AI chat result

    if request.method == "POST": #ئەگەر یوزەر ئەپڵودی داگرت واتا داتای پێشبینیکراو دەنێرێت
        file          = request.files.get("file")
        selected_col1 = request.form.get("column1")
        selected_col2 = request.form.get("column2")
        user_question = request.form.get("question")   # ← from chat box

        if file and file.filename != "":
            df = pd.read_csv(file)
            columns = df.columns.tolist()
            preview = df.head(10).to_html(classes="data-table", index=False)
            summary = make_ai_summary(df)

            numeric_data = df.select_dtypes(include="number")

            if not numeric_data.empty:
                stats = numeric_data.describe().round(2).to_html(classes="data-table")

                TEAL, BLUE = "#00e5c3", "#3b82f6"

                fig1, ax1 = plt.subplots(figsize=(8, 4))
                style_ax(ax1, fig1)
                ax1.bar(numeric_data.columns, numeric_data.mean(),
                        color=TEAL, alpha=0.85, edgecolor="none", width=0.5)
                ax1.set_title("Average Values of Numeric Columns",
                              fontsize=12, fontweight="bold", pad=12)
                ax1.set_ylabel("Average")
                plt.xticks(rotation=30, ha="right")
                charts.append(chart_to_base64(fig1))

                first_column = numeric_data.columns[0]

                fig2, ax2 = plt.subplots(figsize=(8, 4))
                style_ax(ax2, fig2)
                ax2.hist(numeric_data[first_column].dropna(), bins=20,
                         color=BLUE, alpha=0.8, edgecolor="none")
                ax2.set_title(f"Distribution of {first_column}",
                              fontsize=12, fontweight="bold", pad=12)
                ax2.set_xlabel(first_column)
                charts.append(chart_to_base64(fig2))

                fig3, ax3 = plt.subplots(figsize=(8, 4))
                style_ax(ax3, fig3)
                ax3.plot(numeric_data[first_column].head(50).values, color=TEAL, linewidth=2)
                ax3.fill_between(range(min(50, len(numeric_data))),
                                 numeric_data[first_column].head(50).values,
                                 alpha=0.15, color=TEAL)
                ax3.set_title(f"Trend of {first_column}",
                              fontsize=12, fontweight="bold", pad=12)
                ax3.set_xlabel("Rows"); ax3.set_ylabel(first_column)
                charts.append(chart_to_base64(fig3))

            if selected_col1 and selected_col2:
                comparison = compare_columns(df, selected_col1, selected_col2)
                comparison_charts = make_comparison_charts(df, selected_col1, selected_col2)

            # ── AI CHAT ──────────────────────────────────────────────
            #ئەم فەنکە بەرپرسیارە لە کارکردنی AI یەکەمان و وەرگرتنی دەرئەنجام و ناردنی بۆ html و کارپێکردنی سێرڤەر
            if user_question and user_question.strip(): #AI دڵنیا دەبێتەوە کە پرسیاری وەرگرتوە
                ai_answer = ask_ai(user_question.strip(), df) # لێرە بۆ AI یەکە دەنێرێت وەڵام وەردەگرێت

    return render_template( #هەموووو دەرئەنجامەک لۆ HTML دەنێرێت
        "index.html",
        summary=summary,
        comparison=comparison,
        comparison_charts=comparison_charts,
        stats=stats,
        preview=preview,
        charts=charts,
        columns=columns,
        selected_col1=selected_col1,
        selected_col2=selected_col2,
        ai_answer=ai_answer,          # ← pass to template
    )


if __name__ == "__main__":
    app.run(debug=True)