# grib_to_daily_csv.py

import os
import gc
import zipfile
import numpy as np
import pandas as pd
import xarray as xr

ZIP_FILE = "Raw_Data/2026 july data 10-15th.zip"
EXTRACT_DIR = "Extracted_GRIB"
OUT_DIR = "Processed_Data"

os.makedirs(EXTRACT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

if not os.listdir(EXTRACT_DIR):
    with zipfile.ZipFile(ZIP_FILE) as z:
        z.extractall(EXTRACT_DIR)

grib = next(os.path.join(EXTRACT_DIR,f) for f in os.listdir(EXTRACT_DIR) if f.endswith(".grib"))

inst = xr.open_dataset(
    grib,
    engine="cfgrib",
    backend_kwargs={"filter_by_keys":{"typeOfLevel":"surface"},"indexpath":""}
)[["t2m","d2m","u10","v10","sp","cape"]]

tp = xr.open_dataset(
    grib,
    engine="cfgrib",
    backend_kwargs={"filter_by_keys":{"shortName":"tp"},"indexpath":""}
)

evap = xr.open_dataset(
    grib,
    engine="cfgrib",
    backend_kwargs={"filter_by_keys":{"shortName":"avg_ie"},"indexpath":""}
)

tp_lookup={}
for i in range(tp.sizes["time"]):
    for j in range(tp.sizes["step"]):
        tp_lookup[pd.Timestamp(tp.valid_time.values[i,j])] = (i,j)

ev_lookup={}
for i in range(evap.sizes["time"]):
    for j in range(evap.sizes["step"]):
        ev_lookup[pd.Timestamp(evap.valid_time.values[i,j])] = (i,j)

lat=inst.latitude.values
lon=inst.longitude.values
LAT=np.repeat(lat,len(lon))
LON=np.tile(lon,len(lat))

times = pd.to_datetime(inst.time.values)

current_day = None
day_no = 0

for hour_no, t in enumerate(times, start=1):

    if current_day != t.date():
        current_day = t.date()
        day_no += 1
        print("\n" + "="*5)
        print(f"DAY {day_no}/5 : {current_day}")
        print("="*5)

    print(f"Hour {(hour_no-1)%24 + 1}/24")
    ds=inst.sel(time=t)
    print("Reading variables...")
    
    T=ds.t2m.values-273.15
    Td=ds.d2m.values-273.15
    es=6.112*np.exp((17.67*T)/(T+243.5))
    e=6.112*np.exp((17.67*Td)/(Td+243.5))
    print("Calculating humidity...")
    rh=np.clip(100*e/es,0,100)
    q=(0.622*e)/((ds.sp.values/100)-0.378*e)

    if pd.Timestamp(t) in tp_lookup:
        i,j=tp_lookup[pd.Timestamp(t)]
        tpv=tp.tp.isel(time=i,step=j).values
    else:
        tpv=np.zeros_like(T)

    if pd.Timestamp(t) in ev_lookup:
        i,j=ev_lookup[pd.Timestamp(t)]
        ev=evap.avg_ie.isel(time=i,step=j).values
    else:
        ev=np.zeros_like(T)
    temp = ds.t2m.values.astype(np.float32).ravel()
    cape = ds.cape.values.astype(np.float32).ravel()
    sp_flat = ds.sp.values.astype(np.float32).ravel()
    u10 = ds.u10.values.astype(np.float32).ravel()
    v10 = ds.v10.values.astype(np.float32).ravel()

    tp_flat = tpv.astype(np.float32).ravel()
    ev_flat = ev.astype(np.float32).ravel()
    rh_flat = rh.astype(np.float32).ravel()
    q_flat = q.astype(np.float32).ravel()
    print("Creating dataframe...")
    df = pd.DataFrame({
    "time": np.repeat(np.datetime64(t), LAT.size),
    "latitude": LAT,
    "longitude": LON,
    "temperature": temp,
    "total_precipitation": tp_flat,
    "mean_evaporation_rate": ev_flat,
    "cape": cape,
    "surface_pressure": sp_flat,
    "u_wind": u10,
    "v_wind": v10,
    "relative_humidity": rh_flat,
    "specific_humidity": q_flat,
    })
    print(f"Rows = {len(df):,}")

    out=os.path.join(OUT_DIR,pd.Timestamp(t).strftime("%Y-%m-%d")+".csv")
    print("Writing CSV...")
    df.to_csv(out,mode="a",header=not os.path.exists(out),index=False)
    print("Finished hour.")
    del ds,df,tpv,ev,T,Td,es,e,rh,q
    gc.collect()

print("Done")