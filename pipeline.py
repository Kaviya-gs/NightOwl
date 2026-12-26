"""Raw files -> cleaned orders (DuckDB) -> 12 answers, A/B tests, privacy-safe aggregates."""
import os, json, duckdb, pandas as pd, numpy as np
from scipy import stats
from extras import customers
from statsmodels.stats.proportion import proportions_ztest
LAUNCH = pd.Timestamp("2026-09-28")
CITY = {"bombay":"Mumbai","bangalore":"Bengaluru","blr":"Bengaluru","gurgaon":"Gurugram","hyd":"Hyderabad"}

def to_ist(s):
    """'...Z' strings are UTC (+5:30); the rest are already IST."""
    utc = s.str.endswith("Z")
    t = pd.to_datetime(s.str.rstrip("Z"), format="mixed")
    return t + pd.to_timedelta(np.where(utc, 330, 0), unit="min")

def clean(raw):
    """Return (delivered orders with refunds, audit log)."""
    log = []
    def step(issue, before, after, action):
        log.append((issue, len(before), len(before)-len(after), action, len(after))); return after
    d = raw.copy()
    d["ts"] = to_ist(d.created_at)
    c = d.city.str.strip().str.lower()
    d["city"] = c.map(CITY).fillna(c.str.title())
    u = step("Duplicate rows", d, d.drop_duplicates(["order_id","status"]), "Keep one per order_id + status")
    key = ["order_id","status","customer_id","store_id","city","ts","gmv","discount"]
    assert len(d[key].drop_duplicates()) == len(u), "conflicting records share an order_id"
    t = step("Test orders", u, u[~u.is_test], "Exclude")
    ref = t[t.status == "REFUNDED"]
    r = ref.assign(order_id=ref.order_id.str.removesuffix("-R")).groupby("order_id").gmv.sum().mul(-1)
    s = step("Refund rows", t, t[t.status != "REFUNDED"], "Link to original order")
    o = step("Cancelled orders", s, s[s.status == "DELIVERED"], "Exclude").copy()
    o["refund"] = o.order_id.map(r).fillna(0)
    log.append(("Refunds with no delivered order", len(r), int((~r.index.isin(o.order_id)).sum()), "Reported only", len(o)))
    return o, pd.DataFrame(log, columns=["issue","rows_before","rows_affected","action","rows_after"])

Q = {
1:"SELECT count(*) AS orders FROM o",
2:"SELECT city, round(sum(gmv-refund),2) AS net_gmv FROM o WHERE since GROUP BY city ORDER BY net_gmv DESC",
3:"SELECT round(100*avg(night::INT),2) AS night_share_pct FROM o WHERE since",
4:"SELECT period, round(avg(gmv),2) AS aov FROM o WHERE since GROUP BY period",
5:"SELECT period, round(100*avg((delivered_minutes<=promised_minutes)::INT),2) AS on_time_pct FROM o WHERE since AND delivered_minutes IS NOT NULL GROUP BY period",
6:"""SELECT period, round((sum(margin) - CASE WHEN period='night' THEN (SELECT cost FROM fixed) ELSE 0 END)/count(*),2) AS cm_per_order FROM o WHERE since GROUP BY period""",
7:"""SELECT city, round((sum(margin)-any_value(f.cost))/count(*),2) AS night_cm_per_order FROM o JOIN fixed_city f USING(city) WHERE since AND night GROUP BY city ORDER BY 2""",
8:"SELECT round(100*avg((n>=2)::INT),2) AS repeat_pct FROM (SELECT customer_id,count(*) n FROM o WHERE since AND night GROUP BY 1)",
9:"SELECT period, round(100*sum(refund)/sum(gmv),3) AS refund_pct FROM o WHERE since GROUP BY period",
10:"SELECT (SELECT count(*) FROM raw) - (SELECT count(*) FROM (SELECT DISTINCT order_id,status FROM raw)) AS duplicates_removed",
11:"SELECT count(*) AS utc_rows FROM raw WHERE created_at LIKE '%Z'",
12:"""SELECT experiment_group, count(*) AS users, sum(coalesce(n,0))/count(*) AS night_orders_per_user FROM e LEFT JOIN
 (SELECT customer_id,count(*) n FROM o WHERE since AND night GROUP BY 1) x USING(customer_id) GROUP BY 1 ORDER BY 1"""}

def main(src="data/raw", out="data/app"):
    raw = pd.read_csv(f"{src}/orders.csv.gz" if os.path.exists(f"{src}/orders.csv.gz") else f"{src}/orders.csv"); e = pd.read_csv(f"{src}/experiment_assignment.csv")
    stores = pd.read_csv(f"{src}/stores.csv"); cost = json.load(open(f"{src}/cost_sheet.json"))
    rider = pd.read_csv(f"{src}/cost_rider_by_hour.csv").set_index("hour").rider_cost_per_order
    assert e.customer_id.is_unique
    o, log = clean(raw)
    o["hour"], o["date"] = o.ts.dt.hour, o.ts.dt.normalize()
    o["night"], o["since"] = o.hour < 4, o.ts >= LAUNCH
    o["period"] = np.where(o.night, "night", "day")
    o["revenue"] = cost["gross_margin_on_goods"]*(o.gmv-o.discount) + o.delivery_fee
    o["rider"] = o.hour.map(rider); o["packaging"] = cost["packaging_cost_per_order"]
    o["margin"] = o.revenue - o.rider - o.packaging
    nights = (o.date.max() - LAUNCH).days + 1
    ns = stores[stores.night_enabled].copy(); ns["cost"] = nights*cost["night_store_cost_per_store_per_night_inr"]
    con = duckdb.connect()
    for name, df in dict(o=o, raw=raw, e=e, fixed=pd.DataFrame({"cost":[ns.cost.sum()]}),
                         fixed_city=ns.groupby("city",as_index=False).cost.sum()).items():
        con.register(name, df)
    res = {k: con.sql(q).df() for k, q in Q.items()}
    with open(f"{out}/answers.json","w") as f:
        json.dump({k: {"sql": Q[k], "rows": v.to_dict("records")} for k,v in res.items()}, f, indent=1)
    log.to_csv(f"{out}/audit.csv", index=False)
    # intention-to-treat: every assigned user counts
    s = o[o.since]
    u = e.set_index("customer_id")[["experiment_group"]].copy()
    u["night_orders"] = s[s.night].groupby("customer_id").size()
    u["all_orders"] = s.groupby("customer_id").size()
    u["variable_margin"] = s.groupby("customer_id").margin.sum()
    u["pre_orders"] = o[~o.since].groupby("customer_id").size()
    u = u.fillna(0)
    u["night_conversion"] = (u.night_orders > 0).astype(int)
    a, b = u[u.experiment_group=="free_delivery"], u[u.experiment_group=="control"]
    rows = []
    for m in ["pre_orders","night_conversion","night_orders","all_orders","variable_margin"]:
        diff = a[m].mean()-b[m].mean(); se = np.sqrt(a[m].var()/len(a)+b[m].var()/len(b))
        p = (proportions_ztest([a[m].sum(),b[m].sum()],[len(a),len(b)])[1] if m=="night_conversion"
             else stats.ttest_ind(a[m],b[m],equal_var=False).pvalue)
        rows.append((m,a[m].mean(),b[m].mean(),diff,diff-1.96*se,diff+1.96*se,p))
    x = pd.DataFrame(rows, columns=["metric","free","control","difference","ci_low","ci_high","p_value"])
    x.to_csv(f"{out}/experiment.csv", index=False)
    # aggregates only: no customer or order IDs leave this script
    g = o.merge(e[["customer_id","experiment_group"]], on="customer_id", how="left")
    g["timed"] = g.delivered_minutes.notna(); g["ontime"] = g.delivered_minutes <= g.promised_minutes
    g.groupby(["date","hour","city","store_id","experiment_group"],as_index=False).agg(
        orders=("gmv","size"),gmv=("gmv","sum"),refund=("refund","sum"),discount=("discount","sum"),
        revenue=("revenue","sum"),rider=("rider","sum"),packaging=("packaging","sum"),
        timed=("timed","sum"),ontime=("ontime","sum")).to_csv(f"{out}/hourly.csv.gz", index=False)
    ns[["store_id","city"]].assign(night_cost=cost["night_store_cost_per_store_per_night_inr"]).to_csv(f"{out}/stores.csv", index=False)
    customers(o, e, out)
    for k,v in res.items(): print(k, v.to_dict("records"))
    print(log.to_string(index=False)); print(x.round(5).to_string(index=False)); print("nights",nights,"stores",len(ns))

if __name__ == "__main__": main()
