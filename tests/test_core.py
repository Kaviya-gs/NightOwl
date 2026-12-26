import json, pandas as pd
from pipeline import clean, to_ist

def test_timezone():
    t = to_ist(pd.Series(["2026-09-27T19:00:00Z","2026-09-28 00:30:00"]))
    assert list(t.dt.hour) == [0,0] and t[0].day == 28

def test_dedup_and_refund():
    base = dict(order_id="A",status="DELIVERED",city="BLR",created_at="2026-10-01 01:00:00",customer_id="C",store_id="S",gmv=100.0,discount=0.0,is_test=False)
    o,_ = clean(pd.DataFrame([base, base, {**base,"order_id":"A-R","status":"REFUNDED","gmv":-40.0}]))
    assert len(o)==1 and o.refund.iloc[0]==40 and o.city.iloc[0]=="Bengaluru"

def test_aggregates_reconcile():
    a = json.load(open("data/app/answers.json"))
    assert pd.read_csv("data/app/hourly.csv.gz").orders.sum() == a["1"]["rows"][0]["orders"]
