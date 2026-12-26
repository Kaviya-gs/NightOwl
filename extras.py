"""Customer aggregates (no IDs written)."""
import pandas as pd

def customers(o, e, out):
    s = o[o.since]
    u = s.groupby("customer_id").agg(city=("city","first"), night=("night","sum"), orders=("night","size"), spend=("gmv","sum"), last=("ts","max"))
    u["day"] = u.orders - u.night
    u["segment"] = "Both"; u.loc[u.night==0,"segment"] = "Day only"; u.loc[u.day==0,"segment"] = "Night only"
    u["pre_day"] = o[~o.since & ~o.night].groupby("customer_id").size(); u["pre_day"] = u.pre_day.fillna(0)
    u.groupby(["city","segment"]).agg(customers=("orders","size"), orders_per_customer=("orders","mean"), spend_per_customer=("spend","mean")).reset_index().to_csv(f"{out}/segments.csv", index=False)
    u.assign(user=u.night.gt(0).map({True:"Night users",False:"Day-only users"})).groupby("user").agg(customers=("day","size"), day_orders_before_launch=("pre_day","mean"), day_orders_since_launch=("day","mean")).reset_index().to_csv(f"{out}/night_vs_others.csv", index=False)
    recent = (o.ts.max()-u["last"]).dt.days <= 14
    frequent, valuable = u.orders >= u.orders.median(), u.spend >= u.spend.median()
    rfm = pd.Series("Occasional", index=u.index)
    rfm[recent & ~frequent] = "Recent, light"; rfm[~recent & frequent] = "Lapsing regulars"
    rfm[recent & frequent] = "Active regulars"; rfm[recent & frequent & valuable] = "Champions"
    rfm.value_counts().rename_axis("rfm").reset_index(name="customers").to_csv(f"{out}/rfm.csv", index=False)
    week = o.ts.dt.to_period("W").dt.start_time
    first = week.groupby(o.customer_id).transform("min")
    c = pd.DataFrame({"cohort":first.dt.strftime("%d %b"), "start":first, "week":(week-first).dt.days//7, "id":o.customer_id})
    t = c.groupby(["start","cohort","week"]).id.nunique().reset_index()
    t["retention_pct"] = 100*t.id/t.groupby("start").id.transform("first")
    t[t.start < t.start.min()+pd.Timedelta(weeks=8)].drop(columns="id").to_csv(f"{out}/cohorts.csv", index=False)
