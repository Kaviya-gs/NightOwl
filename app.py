import io, numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet
import json, pandas as pd, plotly.express as px, streamlit as st
st.set_page_config(page_title="Zippto Night Owl", layout="wide", initial_sidebar_state="expanded")

@st.cache_data
def load():
    h = pd.read_csv("data/app/hourly.csv.gz", parse_dates=["date"])
    h["period"] = (h.hour < 4).map({True:"Night",False:"Day"})
    return h, pd.read_csv("data/app/stores.csv"), json.load(open("data/app/answers.json"))
h, stores, answers = load()

def show(fig):
    fig.update_layout(template="plotly_white", colorway=["#8f84b8","#d9b27c","#6fa8a0","#c98ba0"],
                      font=dict(color="#000", weight=500),
                      title_font=dict(size=16, color="#000", weight=500), title_y=0.96,
                      paper_bgcolor="#fff", plot_bgcolor="#fff")
    colors = {"Night":"#8f84b8","Day":"#d9b27c","control":"#94a3b8","free_delivery":"#6fa8a0"}
    for t in fig.data:
        if t.name in colors:
            t.update(marker_color=colors[t.name])
            if t.type == "scatter": t.update(line_color=colors[t.name])
    fig.update_layout(margin=dict(l=10,r=10,t=90,b=10), legend=dict(orientation="h",y=1.02,yanchor="bottom",title=None))
    fig.update_xaxes(automargin=True, tickfont_color="#000", title_font_color="#000")
    fig.update_yaxes(automargin=True, tickfont_color="#000", title_font_color="#000")
    st.plotly_chart(fig, width="stretch", theme=None)

def csv(df, name): st.download_button(f"Download {name} CSV", df.to_csv(index=False), f"{name}.csv", key=name)
def table(df, name): st.dataframe(df, hide_index=True, width="stretch"); csv(df, name)
def read(n): return pd.read_csv(f"data/app/{n}.csv")

# fixed scope: every page reports the period since the night launch
dates, groups = (pd.Timestamp("2026-09-28"), h.date.max()), []
f = h[h.date >= dates[0]]
st.markdown("""<style>
.stApp{background:#f7f6fb}
.block-container{max-width:1200px;padding-top:3.5rem}
h1{font-size:1.9rem;background:#e6e3f1;padding:1rem 1.4rem!important;border-radius:14px}
[data-testid="stSidebar"]{background:#e6e3f1}
[data-testid="stMetric"]{background:#e9e5f5;border:0;border-radius:14px;box-shadow:0 2px 8px rgba(47,42,74,.07)}
[data-testid="stColumn"]:nth-of-type(4n+2) [data-testid="stMetric"]{background:#e1efec}
[data-testid="stColumn"]:nth-of-type(4n+3) [data-testid="stMetric"]{background:#f5e6ec}
[data-testid="stColumn"]:nth-of-type(4n+4) [data-testid="stMetric"]{background:#f3ebe0}
[data-testid="stMetric"] *{color:#000!important;font-weight:500!important}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{background:#fff;border-radius:14px;padding:6px;box-shadow:0 2px 10px rgba(30,27,75,.08)}
.stDownloadButton button{background:#e9e5f5;border:0}
[data-testid="stSidebar"] *,
.stApp :is(h1,h2,h3,h4,p,li,label,span,button){color:#000!important;font-weight:500!important}
[data-testid="stHeader"]{background:#171614!important}
.stApp [data-testid="stHeader"] *{color:#fff!important;font-weight:800!important}
.stApp [data-testid="stCode"] *,
.stApp [data-testid="stElementToolbar"] *{color:#fff!important;font-weight:700!important}
.stApp [data-testid="stCode"]{background:#242321;border-radius:10px}
</style>""", unsafe_allow_html=True)
st.sidebar.markdown("### Zippto Night Owl")
st.sidebar.caption(f"Night delivery review · {dates[0]:%d %b} to {dates[1]:%d %b %Y}")
# store cost: every night-enabled store, every night since launch in range (zero-order nights included)
nights = max((pd.Timestamp(dates[-1]) - max(pd.Timestamp(dates[0]), pd.Timestamp("2026-09-28"))).days + 1, 0)
share = 1.0
if groups:  # apportion fixed cost by the groups' share of night orders
    base = h[h.date.between(pd.Timestamp(dates[0]),pd.Timestamp(dates[-1])) & h.city.isin(f.city.unique()) & (h.hour<4)].orders.sum()
    share = f[f.hour<4].orders.sum()/base if base else 0
fixed = stores.assign(store_cost=stores.night_cost*nights*share)

def economics(by):
    t = f.groupby(by)[["orders","gmv","discount","revenue","rider","packaging"]].sum()
    t["store_cost"] = 0.0
    night = t.index.get_level_values("period") == "Night"
    keys = [k for k in by if k != "period"]
    if keys: t.loc[night,"store_cost"] = fixed.groupby(keys).store_cost.sum().reindex(t[night].index.droplevel("period")).fillna(0).values
    else: t.loc[night,"store_cost"] = fixed.store_cost.sum()
    t["margin"] = t.revenue - t.rider - t.packaging - t.store_cost
    t["margin_per_order"] = t.margin/t.orders
    return t.reset_index()


def need():
    if f.empty: st.info("No delivered orders to show."); st.stop()

def overview():
    st.caption("All figures cover the period since the night launch."); need(); e = economics(["period"]); k = f[["orders","gmv","refund","timed","ontime"]].sum()
    cards = [("Delivered orders",f"{k.orders:,.0f}"),("GMV",f"₹{k.gmv/1e7:,.2f} Cr"),("Net GMV",f"₹{(k.gmv-k.refund)/1e7:,.2f} Cr"),
      ("AOV",f"₹{k.gmv/k.orders:,.0f}"),("Contribution margin",f"₹{e.margin.sum()/1e5:,.1f} L"),("Margin per order",f"₹{e.margin.sum()/k.orders:,.2f}"),
      ("Night share",f"{100*f[f.hour<4].orders.sum()/k.orders:.1f}%"),("Night repeat rate",f"{answers['8']['rows'][0]['repeat_pct']}%"),
      ("On time",f"{100*k.ontime/k.timed:.1f}%"),("Refund rate",f"{100*k.refund/k.gmv:.2f}%")]
    for i in range(0,len(cards),4):
        for col,(n,v) in zip(st.columns(4), cards[i:i+4]): col.metric(n,v,border=True)
    show(px.line(f.groupby(["date","period"],as_index=False).orders.sum(), x="date", y="orders", color="period", title="Daily orders"))

QUESTIONS = {"1":"delivered orders","2":"net GMV by city","3":"night share","4":"average order value","5":"on time","6":"contribution margin night day lose money",
 "7":"worst city night margin","8":"repeat rate","9":"refund rate","10":"duplicates removed","11":"UTC rows","12":"free delivery increase night orders"}
def ask():
    st.caption("Matches your question to 12 verified queries. No language model is used.")
    q = st.text_input("Ask a question", placeholder="Which city has the worst night margin?")
    if not q: return
    words = lambda t: {w.strip("?.,").lower().rstrip("s") for w in t.split()} - {"the","which","ha","did","what","is","by","a"}
    k = max(QUESTIONS, key=lambda n: len(words(q) & words(QUESTIONS[n])))
    if not words(q) & words(QUESTIONS[k]): st.warning("The verified queries cannot answer that."); return
    st.write(f"Closest verified query: **{QUESTIONS[k]}**")
    table(pd.DataFrame(answers[k]["rows"]), f"question_{k}"); st.code(answers[k]["sql"], language="sql"); st.caption("Source: cleaned orders (DuckDB).")

def memo_lines():
    night, day = [{r["period"]:r["cm_per_order"] for r in answers["6"]["rows"]}[p] for p in ("night","day")]
    worst = answers["7"]["rows"][0]; g = {r["experiment_group"]:r["night_orders_per_user"] for r in answers["12"]["rows"]}
    x = read("experiment").set_index("metric").loc["variable_margin"]
    return ["Recommendation: modify night delivery; do not continue it unchanged.",
      f"Margin per order: night Rs {night}, day Rs {day}.",
      f"Weakest city at night: {worst['city']}, Rs {worst['night_cm_per_order']} per order.",
      f"Free delivery: night orders per user {100*(g['free_delivery']/g['control']-1):+.1f}%, margin per user before store cost Rs {x.difference:.2f} (p = {x.p_value:.3f}).",
      "Next: review night stores in the weakest cities and test a targeted fee waiver.",
      "Limits: 8 weeks of data; repeat rate does not prove that night delivery causes retention."]
def reports():
    lines = memo_lines()
    for l in lines: st.markdown(f"- {l}")
    b = io.BytesIO(); ss = getSampleStyleSheet()
    SimpleDocTemplate(b).build([Paragraph("Zippto Night Owl: CFO memo", ss["Title"])] + [Paragraph(l, ss["BodyText"]) for l in lines])
    st.download_button("Download CFO memo (PDF)", b.getvalue(), "cfo_memo.pdf", "application/pdf")

def night_day():
    need(); e = economics(["period"]); table(e.round(2), "night_vs_day")
    show(px.bar(e, x="period", y="margin_per_order", color="period", title="Margin per order (₹)"))
def unit():
    need(); st.caption("22% × (GMV − discount) + delivery fee − rider − packaging − night store cost. Refunds are not deducted.")
    t = f.groupby("hour")[["orders","revenue","rider","packaging"]].sum(); t["margin_before_store_cost"] = (t.revenue-t.rider-t.packaging)/t.orders
    show(px.bar(t.reset_index(), x="hour", y="margin_before_store_cost", title="Margin per order by hour (₹)")); table(t.reset_index().round(2), "unit_economics")
def perf(key):
    need(); t = economics([key,"period"])
    show(px.bar(t, y=key, x="margin_per_order", color="period", barmode="group", orientation="h", title="Margin per order (₹)", height=max(360, 30*t[key].nunique()+140)))
    table(t.round(2), f"{key}_performance")
def city(): perf("city")
def store(): perf("store_id")
def orders():
    need()
    show(px.bar(f.groupby(["hour","city"],as_index=False).orders.sum(), x="hour", y="orders", color="city", title="Orders by hour"))
    table(f.groupby(["date","city"],as_index=False)[["orders","gmv","refund"]].sum(), "orders")
def customer():
    st.caption("Since launch, all customers.")
    st.subheader("Do night users order more during the day?"); table(read("night_vs_others").round(2), "night_vs_others")
    st.caption("Observational comparison: compare the before-launch column first, since night users may differ from the start.")
    show(px.bar(read("segments"), x="city", y="customers", color="segment", title="Customer segments by city"))
    show(px.bar(read("rfm"), y="rfm", x="customers", orientation="h", title="RFM segments"))
    c = read("cohorts").pivot(index="cohort", columns="week", values="retention_pct")
    c = c.loc[read("cohorts").cohort.unique()]
    show(px.imshow(c, aspect="auto", title="Weekly retention % by first-order week", color_continuous_scale=["#f5f3ff","#a78bfa","#4c1d95"]))
def experiment():
    st.caption("Intention-to-treat, all assigned users since launch. Five tests, so compare p with 0.01.")
    table(read("experiment"), "experiment")
    w = h[h.date.ge("2026-09-28") & (h.hour<4)].copy(); w["week"] = (w.date - pd.Timestamp("2026-09-28")).dt.days//7+1
    show(px.line(w.groupby(["week","experiment_group"],as_index=False).orders.sum(), x="week", y="orders", color="experiment_group", markers=True, title="Weekly night orders"))

def fit(y, n, model):
    t = np.arange(len(y))
    if model == "Seasonal naive": return np.resize(y[-7:], n)
    if model == "Moving average (7d)": return np.repeat(y[-7:].mean(), n)
    if model == "Holt-Winters": return ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7).fit().forecast(n)
    X = lambda i: np.column_stack([i/len(y)] + [(i%7==d).astype(float) for d in range(7)])
    A = X(t); b = np.linalg.solve(A.T@A + 0.1*np.eye(8), A.T@y)
    return X(np.arange(len(y), len(y)+n))@b
def forecast():
    st.caption("Night orders since launch (8 weeks).")
    c = st.selectbox("Forecast city", ["All cities"] + sorted(h.city.unique()))
    d = h[(h.hour<4) & (h.date>="2026-09-28")]
    if c != "All cities": d = d[d.city==c]
    s = d.groupby("date").orders.sum().asfreq("D", fill_value=0); y = s.values.astype(float)
    rows = []
    for m in ["Seasonal naive","Moving average (7d)","Holt-Winters","Ridge (trend + weekday)"]:
        val = np.mean([np.abs(y[a:a+7]-fit(y[:a],7,m)).mean() for a in (len(y)-28, len(y)-21)])
        err = y[-14:]-fit(y[:-14],14,m)
        rows.append((m, val, np.abs(err).mean(), np.sqrt((err**2).mean()), 100*np.mean(np.abs(err)/np.maximum(y[-14:],1))))
    t = pd.DataFrame(rows, columns=["model","validation_MAE","MAE","RMSE","MAPE"])
    best = t.loc[t.validation_MAE.idxmin()]
    st.write(f"Model chosen on validation folds: **{best.model}**"); table(t.round(3), "forecast_accuracy")
    p = fit(y,28,best.model); days = pd.date_range(s.index[-1]+pd.Timedelta(days=1), periods=28)
    out = pd.DataFrame({"date":days,"forecast":p,"low":np.maximum(p-1.96*best.RMSE,0),"high":p+1.96*best.RMSE}).round(1)
    fig = px.line(pd.concat([s.rename("actual"), out.set_index("date")], axis=1), title="Four-week night demand forecast")
    show(fig); st.caption("Interval is approximate: ±1.96 × test RMSE."); table(out, "forecast")
    share = d.groupby("hour").orders.sum()/d.orders.sum()
    show(px.bar((share*p.sum()).reset_index(), x="hour", y="orders", title="Forecast orders by hour, next 4 weeks"))
def quality():
    table(read("audit"), "audit"); st.metric("Duplicate rows removed", f"{answers['10']['rows'][0]['duplicates_removed']:,}")
    st.metric("Raw rows stamped in UTC", f"{answers['11']['rows'][0]['utc_rows']:,}")

def night_by_city():
    d = h[(h.hour<4) & (h.date>="2026-09-28")]
    g = d.groupby("city")[["orders","revenue","rider","packaging"]].sum()
    g["per_order"] = (g.revenue-g.rider-g.packaging)/g.orders
    g["store_cost"] = read("stores").groupby("city").night_cost.sum()*((h.date.max()-pd.Timestamp("2026-09-28")).days+1)
    g["profit"] = g.orders*g.per_order - g.store_cost
    g["more_orders_needed_pct"] = 100*(g.store_cost/(g.orders*g.per_order)-1)
    return g

def report_card():
    g = night_by_city()
    st.caption("Night delivery since launch. Keep: needs up to 10% more orders to break even. Fix: up to 30%. Review stores: more than 30%.")
    for col,(city,r) in zip(st.columns(len(g)), g.sort_values("profit",ascending=False).iterrows()):
        n = r.more_orders_needed_pct
        with col.container(border=True):
            st.subheader(city); st.markdown(":green-badge[Keep]" if n<=10 else ":orange-badge[Fix]" if n<=30 else ":red-badge[Review stores]")
            st.metric("Profit or loss", f"₹{r.profit/1e5:,.2f} L"); st.metric("More orders needed", f"{max(n,0):,.0f}%")

def what_if():
    st.caption("Move the sliders to see what would make nights profitable over the same period.")
    a = st.slider("Change in night orders (%)", -30, 100, 0)
    b = st.slider("Extra fee per night order (₹)", 0, 40, 0)
    c = st.slider("Cut in night store cost (%)", 0, 50, 0)
    g = night_by_city()
    g["new_profit"] = g.orders*(1+a/100)*(g.per_order+b) - g.store_cost*(1-c/100)
    total = g.new_profit.sum()
    st.metric("Night profit or loss", f"₹{total/1e5:,.2f} L", f"{(total-g.profit.sum())/1e5:,.2f} L vs today" if a or b or c else None, border=True)
    t = g.reset_index(); t["result"] = (t.new_profit>=0).map({True:"Profit",False:"Loss"})
    show(px.bar(t, y="city", x="new_profit", color="result", orientation="h", title="By city (₹)", color_discrete_map={"Profit":"#1b7f5b","Loss":"#b23a48"}))
    st.info("This is a scenario, not a forecast. A higher fee may reduce orders, so lower the orders slider to test that.")

P = lambda fn, t, **k: st.Page(fn, title=t, **k)
nav = st.navigation({
 "Start here":[P(overview,"Overview",default=True), P(report_card,"City Report Card"), P(what_if,"What If?"), P(ask,"Ask the Data")],
 "The evidence":[P(night_day,"Night vs Day"), P(unit,"Unit Economics"), P(city,"City Performance"), P(store,"Store Performance"),
   P(orders,"Order Analytics"), P(customer,"Customers"), P(experiment,"Free Delivery Test"), P(forecast,"Demand Forecast")],
 "Reports and data":[P(reports,"CFO Memo"), P(quality,"Data Quality")]}, expanded=True)
st.title(nav.title); nav.run()
