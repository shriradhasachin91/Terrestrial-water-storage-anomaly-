# ============================================================
# CNN-LSTM SEASONAL TWSA PREDICTION PIPELINE
# INDIA | 2003-2023
# FULLY FIXED + PUBLICATION READY VERSION
# ============================================================

import os
import glob
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec

from matplotlib.colors import TwoSlopeNorm
from scipy.ndimage import binary_dilation

import geopandas as gpd

import cartopy.crs as ccrs
import cartopy.feature as cfeature

from cartopy.mpl.gridliner import (
    LONGITUDE_FORMATTER,
    LATITUDE_FORMATTER
)

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

import tensorflow as tf

from tensorflow.keras.models import Model

from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    LSTM,
    TimeDistributed,
    Conv2D,
    MaxPooling2D,
    Flatten,
    Reshape,
    BatchNormalization
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

# ============================================================
# GPU SETTINGS
# ============================================================

gpus = tf.config.experimental.list_physical_devices("GPU")

if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

# ============================================================
# FIGURE SETTINGS
# ============================================================

plt.rcParams.update({

    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],

    "font.size": 12,

    "axes.labelsize": 13,
    "axes.titlesize": 14,

    "axes.labelweight": "bold",
    "axes.titleweight": "bold",

    "axes.linewidth": 1.2,

    "xtick.labelsize": 10,
    "ytick.labelsize": 10,

    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,

    "xtick.major.size": 4,
    "ytick.major.size": 4,

    "xtick.direction": "out",
    "ytick.direction": "out",

    "legend.fontsize": 10,
    "legend.framealpha": 0.9,

    "figure.dpi": 150,
    "savefig.dpi": 600,

    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# ============================================================
# FILE PATHS
# ============================================================

twsa_file = r"C:\Users\sachin budakoti\Downloads\cc80ccaf439c662b4c218d893a12e397\C3S_TWSA_GLOBAL_MONTHLY_200204_202509_v1.0.nc"

sm_folder = r"C:\Users\sachin budakoti\Downloads\cc80ccaf439c662b4c218d893a12e397\RZSM"

gpcp_folder = r"C:\Users\sachin budakoti\Downloads\cc80ccaf439c662b4c218d893a12e397\GPCP"

era5_file = r"C:\Users\sachin budakoti\Downloads\cc80ccaf439c662b4c218d893a12e397\ERA5-land.nc"

lai_file = r"C:\Users\sachin budakoti\Downloads\cc80ccaf439c662b4c218d893a12e397\ERA5-land-lai.nc"

india_shape = r"C:\Users\sachin budakoti\Downloads\india_boundary 1\india_boundary\india_states.gpkg"

# ============================================================
# LOAD SHAPEFILE
# ============================================================

print("\nLoading India shapefile...")

india_gdf = gpd.read_file(india_shape)

# ============================================================
# LOADERS
# ============================================================

def open_nc_folder(folder, pattern="*.nc"):

    files = sorted(
        glob.glob(os.path.join(folder, pattern))
    )

    print(
        f"{folder.split(os.sep)[-1]} → {len(files)} files"
    )

    return xr.open_mfdataset(
        files,
        combine="by_coords",
        parallel=False
    )

# ============================================================
# PREPROCESS
# ============================================================

def preprocess(da, name="var"):

    rename = {}

    for src, dst in [

        ("latitude", "lat"),
        ("longitude", "lon"),
        ("valid_time", "time"),
        ("Time", "time")

    ]:

        if src in da.coords:
            rename[src] = dst

    if rename:
        da = da.rename(rename)

    if "lon" in da.coords:

        da = da.assign_coords(
            lon=((da.lon + 180) % 360) - 180
        )

        da = da.sortby("lon")

    if "lat" in da.coords:

        da = da.sortby(
            "lat",
            ascending=False
        )

    da = da.sel(
        lat=slice(40, 5),
        lon=slice(65, 100)
    )

    if "time" in da.coords:

        t = pd.to_datetime(da.time.values)

        t = pd.to_datetime(
            t.strftime("%Y-%m-01")
        )

        da = da.assign_coords(time=t)

        _, idx = np.unique(
            da.time.values,
            return_index=True
        )

        da = da.isel(time=idx)

        da = da.sel(
            time=slice(
                "2003-01-01",
                "2023-12-31"
            )
        )

    print(
        f"{name:10s}: "
        f"time={da.sizes.get('time','?')}  "
        f"lat={da.sizes.get('lat','?')}  "
        f"lon={da.sizes.get('lon','?')}"
    )

    return da

# ============================================================
# LOAD DATASETS
# ============================================================

print("\nLoading datasets...")

ds_twsa = xr.open_dataset(twsa_file)
twsa_raw = list(ds_twsa.data_vars.values())[0]

ds_sm = open_nc_folder(sm_folder, "*.nc")
sm_raw = list(ds_sm.data_vars.values())[0]

ds_prec = open_nc_folder(gpcp_folder, "*.nc4")
prec_raw = list(ds_prec.data_vars.values())[0]

ds_era5 = xr.open_dataset(era5_file)

temp_raw = ds_era5["t2m"]
evap_raw = ds_era5["e"]
trans_raw = ds_era5["evavt"]
pevap_raw = ds_era5["pev"]
runoff_raw = ds_era5["ro"]

ds_lai = xr.open_dataset(lai_file)

hlai_raw = ds_lai["lai_hv"]
llai_raw = ds_lai["lai_lv"]

# ============================================================
# PREPROCESS DATASETS
# ============================================================

print("\nPreprocessing datasets...")

twsa = preprocess(twsa_raw, "twsa")
sm = preprocess(sm_raw, "sm")
prec = preprocess(prec_raw, "prec")
temp = preprocess(temp_raw, "temp")
evap = preprocess(evap_raw, "evap")
trans = preprocess(trans_raw, "trans")
pevap = preprocess(pevap_raw, "pevap")
runoff = preprocess(runoff_raw, "runoff")
hlai = preprocess(hlai_raw, "hlai")
llai = preprocess(llai_raw, "llai")

# ============================================================
# UNIT CONVERSIONS
# ============================================================

temp = temp - 273.15

evap = evap * 1000
trans = trans * 1000
pevap = pevap * 1000
runoff = runoff * 1000

# ============================================================
# REDUCE RESOLUTION
# ============================================================

print("\nReducing spatial resolution...")

twsa = twsa.isel(
    lat=slice(None, None, 4),
    lon=slice(None, None, 4)
)

lat_ref = twsa.lat
lon_ref = twsa.lon

print(
    f"Grid size: "
    f"{len(lat_ref)} × {len(lon_ref)}"
)

# ============================================================
# REGRID
# ============================================================

def regrid(da, name="var"):

    out = da.interp(
        lat=lat_ref,
        lon=lon_ref,
        method="nearest"
    )

    print(f"{name:10s}: OK")

    return out

print("\nRegridding...")

sm = regrid(sm, "sm")
prec = regrid(prec, "prec")
temp = regrid(temp, "temp")
evap = regrid(evap, "evap")
trans = regrid(trans, "trans")
pevap = regrid(pevap, "pevap")
runoff = regrid(runoff, "runoff")
hlai = regrid(hlai, "hlai")
llai = regrid(llai, "llai")

# ============================================================
# ALIGN
# ============================================================

print("\nAligning datasets...")

(
    twsa,
    sm,
    prec,
    temp,
    evap,
    trans,
    pevap,
    runoff,
    hlai,
    llai

) = xr.align(

    twsa,
    sm,
    prec,
    temp,
    evap,
    trans,
    pevap,
    runoff,
    hlai,
    llai,

    join="inner"
)

print("Common time steps:", twsa.sizes["time"])

# ============================================================
# LAND MASK
# ============================================================

print("\nBuilding land mask...")

twsa_np = twsa.values.astype(np.float32)

finite_frac = np.isfinite(twsa_np).mean(axis=0)

land_mask = binary_dilation(
    finite_frac >= 0.60,
    iterations=1
)

print("Land pixels:", land_mask.sum())

# ============================================================
# SAFE NAN FILL
# ============================================================

def fill_nan_time(arr):

    arr = arr.copy()

    T, H, W = arr.shape

    for i in range(H):
        for j in range(W):

            ts = arr[:, i, j]

            if np.all(np.isnan(ts)):

                arr[:, i, j] = 0.0

            else:

                mean_val = np.nanmean(ts)

                ts[np.isnan(ts)] = mean_val

                arr[:, i, j] = ts

    return arr

# ============================================================
# BUILD FEATURES
# ============================================================

print("\nBuilding feature arrays...")

def make_lag(arr, n):

    out = np.roll(arr, n, axis=0)

    out[:n] = np.nan

    return out

lag1 = make_lag(twsa_np, 1)
lag3 = make_lag(twsa_np, 3)

X_full = np.stack([

    fill_nan_time(sm.values),
    fill_nan_time(prec.values),
    fill_nan_time(temp.values),
    fill_nan_time(evap.values),
    fill_nan_time(trans.values),
    fill_nan_time(pevap.values),
    fill_nan_time(runoff.values),
    fill_nan_time(hlai.values),
    fill_nan_time(llai.values),
    fill_nan_time(lag1),
    fill_nan_time(lag3)

], axis=-1)

y_full = fill_nan_time(twsa_np)

# ============================================================
# REMOVE LAG ROWS
# ============================================================

X_full = X_full[3:]
y_full = y_full[3:]

# ============================================================
# OCEAN = 0
# ============================================================

for t in range(y_full.shape[0]):
    y_full[t][~land_mask] = 0.0

# ============================================================
# NaN CHECK
# ============================================================

print("\nNaN CHECK")

print("X_full NaN:", np.isnan(X_full).sum())
print("y_full NaN:", np.isnan(y_full).sum())

# ============================================================
# NORMALIZATION
# ============================================================

n_t, n_lat, n_lon, n_var = X_full.shape

scaler_X = StandardScaler()

X_flat = X_full.reshape(-1, n_var)

X_scaled = scaler_X.fit_transform(X_flat).reshape(
    n_t,
    n_lat,
    n_lon,
    n_var
)

# ============================================================
# TARGET NORMALIZATION
# ============================================================

land_values = y_full[:, land_mask]

y_mean = np.mean(land_values)
y_std = np.std(land_values)

print("\ny_mean:", y_mean)
print("y_std :", y_std)

if np.isnan(y_mean):
    raise RuntimeError("y_mean is NaN")

if np.isnan(y_std):
    raise RuntimeError("y_std is NaN")

if y_std < 1e-6:
    raise RuntimeError("y_std too small")

y_scaled = (y_full - y_mean) / y_std

y_scaled = np.nan_to_num(y_scaled)

# ============================================================
# CREATE SEQUENCES
# ============================================================

SEQ = 6

X_seq = []
y_seq = []

for i in range(SEQ, n_t):

    X_seq.append(
        X_scaled[i-SEQ:i]
    )

    y_seq.append(
        y_scaled[i]
    )

X = np.array(X_seq, dtype=np.float32)
y = np.array(y_seq, dtype=np.float32)

print("\nFinal X shape:", X.shape)
print("Final y shape:", y.shape)

# ============================================================
# TRAIN / VAL / TEST SPLIT
# ============================================================

n_total = len(X)

n_train = int(0.70 * n_total)
n_val = int(0.10 * n_total)

X_train = X[:n_train]
y_train = y[:n_train]

X_val = X[n_train:n_train+n_val]
y_val = y[n_train:n_train+n_val]

X_test = X[n_train+n_val:]
y_test = y[n_train+n_val:]

split = n_train + n_val

# ============================================================
# MODEL
# ============================================================

print("\nBuilding CNN-LSTM model...")

_, seq_len, H, W, C = X_train.shape

inp = Input(shape=(seq_len, H, W, C))

x = TimeDistributed(
    Conv2D(
        32,
        (3,3),
        padding="same",
        activation="relu"
    )
)(inp)

x = TimeDistributed(
    BatchNormalization()
)(x)

x = TimeDistributed(
    MaxPooling2D((2,2))
)(x)

x = TimeDistributed(
    Conv2D(
        64,
        (3,3),
        padding="same",
        activation="relu"
    )
)(x)

x = TimeDistributed(
    BatchNormalization()
)(x)

x = TimeDistributed(
    MaxPooling2D((2,2))
)(x)

x = TimeDistributed(
    Flatten()
)(x)

x = LSTM(
    128,
    return_sequences=False
)(x)

x = Dropout(0.3)(x)

x = Dense(
    512,
    activation="relu"
)(x)

x = Dropout(0.2)(x)

x = Dense(H * W)(x)

out = Reshape((H, W))(x)

model = Model(inp, out)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="mse",
    metrics=["mae"]
)

model.summary()

# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    )
]

# ============================================================
# TRAIN
# ============================================================

print("\nTraining model...")

history = model.fit(

    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=100,
    batch_size=2,

    shuffle=False,

    callbacks=callbacks,

    verbose=1
)

# ============================================================
# PREDICT
# ============================================================

print("\nGenerating predictions...")

y_pred_scaled = model.predict(X_test)

# ============================================================
# DENORMALIZE
# ============================================================

y_pred = (y_pred_scaled * y_std) + y_mean

y_true = (y_test * y_std) + y_mean

# ============================================================
# APPLY OCEAN MASK
# ============================================================

ocean_mask = ~land_mask

for t in range(y_pred.shape[0]):

    y_pred[t][ocean_mask] = np.nan
    y_true[t][ocean_mask] = np.nan

# ============================================================
# SAFETY CHECK
# ============================================================

if np.all(np.isnan(y_pred)):

    raise RuntimeError(
        "\nALL predictions are NaN.\n"
        "Training diverged or preprocessing failed."
    )

print("\nPrediction successful.")

print(
    "Prediction range:",
    np.nanmin(y_pred),
    np.nanmax(y_pred)
)

# ============================================================
# METRICS
# ============================================================

obs_flat = y_true[:, land_mask].flatten()
sim_flat = y_pred[:, land_mask].flatten()

valid = np.isfinite(obs_flat) & np.isfinite(sim_flat)

obs = obs_flat[valid]
sim = sim_flat[valid]

rmse = np.sqrt(mean_squared_error(obs, sim))
mae = mean_absolute_error(obs, sim)
r2 = r2_score(obs, sim)

print("\n===================================")
print("OVERALL PERFORMANCE")
print("===================================")

print("RMSE:", rmse)
print("MAE :", mae)
print("R2  :", r2)

# ============================================================
# SAVE MODEL
# ============================================================

model.save("CNNLSTM_TWSA_Seasonal.h5")

np.save(
    "CNNLSTM_pred_cm.npy",
    y_pred
)

print("\nSaved:")
print("CNNLSTM_TWSA_Seasonal.h5")
print("CNNLSTM_pred_cm.npy")

# ============================================================
# FIGURE 1 — TRAINING HISTORY
# ============================================================

fig, ax = plt.subplots(figsize=(6,4))

ax.plot(
    history.history["loss"],
    lw=2,
    label="Train"
)

ax.plot(
    history.history["val_loss"],
    lw=2,
    label="Validation"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_title("CNN-LSTM Training History")

ax.legend()

plt.tight_layout()

plt.savefig("Fig1_Training_History.png")

plt.show()

# ============================================================
# FIGURE 2 — OVERALL SCATTER
# ============================================================

fig, ax = plt.subplots(figsize=(5,5))

ax.scatter(
    obs,
    sim,
    s=4,
    alpha=0.3
)

mn = min(obs.min(), sim.min())
mx = max(obs.max(), sim.max())

ax.plot([mn,mx],[mn,mx],"k--")

ax.set_xlabel("Observed")
ax.set_ylabel("Predicted")

ax.set_title("Observed vs Predicted")

plt.tight_layout()

plt.savefig("Fig2_Overall_Scatter.png")

plt.show()

# ============================================================
# TIME INDEX
# ============================================================

all_times = twsa.time.values

seq_times = all_times[SEQ+3:SEQ+3+len(X)]

test_times = seq_times[split:]

test_months = pd.DatetimeIndex(test_times).month

# ============================================================
# SEASONS
# ============================================================

seasons = {

    "Winter": [12,1,2],
    "Pre-Monsoon": [3,4,5],
    "Monsoon": [6,7,8,9],
    "Post-Monsoon": [10,11]
}

# ============================================================
# FIGURE 3 — SEASONAL MAPS
# ============================================================

proj = ccrs.PlateCarree()

lon2d, lat2d = np.meshgrid(
    lon_ref.values,
    lat_ref.values
)

fig = plt.figure(figsize=(20, 13))

gs = gridspec.GridSpec(
    3,
    4,
    hspace=0.18,
    wspace=0.08
)

obs_all = np.nanmean(y_true, axis=0)
pred_all = np.nanmean(y_pred, axis=0)

vmax_main = np.nanmax(
    np.abs([obs_all, pred_all])
)

bias_all = pred_all - obs_all

vmax_bias = np.nanmax(
    np.abs(bias_all)
)

for col, (sname, months) in enumerate(seasons.items()):

    msk = np.isin(test_months, months)

    obs_map = np.nanmean(
        y_true[msk],
        axis=0
    )

    pred_map = np.nanmean(
        y_pred[msk],
        axis=0
    )

    bias_map = pred_map - obs_map

    maps = [
        obs_map,
        pred_map,
        bias_map
    ]

    titles = [

        f"{sname}\nObserved",
        f"{sname}\nPredicted",
        f"{sname}\nBias"
    ]

    for row in range(3):

        ax = fig.add_subplot(
            gs[row, col],
            projection=proj
        )

        if row < 2:

            norm = TwoSlopeNorm(
                vmin=-vmax_main,
                vcenter=0,
                vmax=vmax_main
            )

        else:

            norm = TwoSlopeNorm(
                vmin=-vmax_bias,
                vcenter=0,
                vmax=vmax_bias
            )

        im = ax.pcolormesh(
            lon2d,
            lat2d,
            maps[row],
            cmap="RdBu_r",
            shading="auto",
            norm=norm,
            transform=proj
        )

        india_gdf.boundary.plot(
            ax=ax,
            edgecolor="black",
            linewidth=0.6
        )

        ax.coastlines(
            resolution="10m",
            linewidth=0.7
        )

        ax.add_feature(
            cfeature.BORDERS,
            linewidth=0.5
        )

        ax.set_extent([65, 100, 5, 40])

        gl = ax.gridlines(
            draw_labels=True,
            linewidth=0.4,
            color='gray',
            alpha=0.5,
            linestyle='--'
        )

        gl.top_labels = False
        gl.right_labels = False

        if row != 2:
            gl.bottom_labels = False

        if col != 0:
            gl.left_labels = False

        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER

        gl.xlabel_style = {'size': 8}
        gl.ylabel_style = {'size': 8}

        ax.set_title(
            titles[row],
            fontsize=11,
            fontweight="bold"
        )

        cbar = plt.colorbar(
            im,
            ax=ax,
            orientation="horizontal",
            pad=0.10,
            shrink=0.75,
            aspect=30
        )

        cbar.ax.tick_params(labelsize=7)

        if row < 2:
            cbar.set_label("TWSA (cm)", fontsize=8)
        else:
            cbar.set_label("Bias (cm)", fontsize=8)

plt.savefig(
    "Fig3_Seasonal_Maps.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()

# ============================================================
# FIGURE 4 — SEASONAL METRICS
# ============================================================

season_names = []
rmse_vals = []
mae_vals = []
r2_vals = []

for sname, months in seasons.items():

    msk = np.isin(test_months, months)

    obs_s = y_true[msk][:, land_mask].flatten()
    sim_s = y_pred[msk][:, land_mask].flatten()

    valid = np.isfinite(obs_s) & np.isfinite(sim_s)

    obs_s = obs_s[valid]
    sim_s = sim_s[valid]

    season_names.append(sname)

    rmse_vals.append(
        np.sqrt(mean_squared_error(obs_s, sim_s))
    )

    mae_vals.append(
        mean_absolute_error(obs_s, sim_s)
    )

    r2_vals.append(
        r2_score(obs_s, sim_s)
    )

fig, axes = plt.subplots(1,3, figsize=(14,4))

axes[0].bar(season_names, rmse_vals)
axes[0].set_title("RMSE")

axes[1].bar(season_names, mae_vals)
axes[1].set_title("MAE")

axes[2].bar(season_names, r2_vals)
axes[2].set_title("R²")

plt.tight_layout()

plt.savefig(
    "Fig4_Seasonal_Metrics_BarChart.png"
)

plt.show()

# ============================================================
# FIGURE 5 — METRICS TABLE
# ============================================================

fig, ax = plt.subplots(figsize=(10,3))

ax.axis("off")

table_data = []

for i in range(len(season_names)):

    table_data.append([

        season_names[i],

        f"{rmse_vals[i]:.3f}",
        f"{mae_vals[i]:.3f}",
        f"{r2_vals[i]:.3f}"
    ])

table = ax.table(
    cellText=table_data,
    colLabels=["Season","RMSE","MAE","R²"],
    loc="center"
)

table.auto_set_font_size(False)

table.set_fontsize(10)

plt.savefig(
    "Fig5_Seasonal_Metrics_Table.png"
)

plt.show()

# ============================================================
# FIGURE 6 — TIME SERIES + SCATTER
# ============================================================

fig, axes = plt.subplots(
    4,
    2,
    figsize=(14,16)
)

for idx, (sname, months) in enumerate(seasons.items()):

    msk = np.isin(test_months, months)

    obs_ts = np.nanmean(
        y_true[msk][:, land_mask],
        axis=1
    )

    pred_ts = np.nanmean(
        y_pred[msk][:, land_mask],
        axis=1
    )

    dates = pd.DatetimeIndex(test_times)[msk]

    ax1 = axes[idx,0]

    ax1.plot(
        dates,
        obs_ts,
        lw=2,
        label="Observed"
    )

    ax1.plot(
        dates,
        pred_ts,
        lw=2,
        linestyle="--",
        label="Predicted"
    )

    ax1.set_title(f"{sname} Time Series")

    ax1.legend()

    obs_sc = y_true[msk][:, land_mask].flatten()
    pred_sc = y_pred[msk][:, land_mask].flatten()

    valid = np.isfinite(obs_sc) & np.isfinite(pred_sc)

    obs_sc = obs_sc[valid]
    pred_sc = pred_sc[valid]

    ax2 = axes[idx,1]

    ax2.scatter(
        obs_sc,
        pred_sc,
        s=4,
        alpha=0.3
    )

    mn = min(obs_sc.min(), pred_sc.min())
    mx = max(obs_sc.max(), pred_sc.max())

    ax2.plot([mn,mx],[mn,mx],"k--")

    ax2.set_title(f"{sname} Scatter")

plt.tight_layout()

plt.savefig(
    "Fig6_Seasonal_TimeSeries_Scatter.png"
)

plt.show()

# ============================================================

print("\n===================================")
print("ALL ANALYSIS COMPLETED")
print("===================================")

outputs = [

    "Fig1_Training_History.png",
    "Fig2_Overall_Scatter.png",
    "Fig3_Seasonal_Maps.png",
    "Fig4_Seasonal_Metrics_BarChart.png",
    "Fig5_Seasonal_Metrics_Table.png",
    "Fig6_Seasonal_TimeSeries_Scatter.png",
    "CNNLSTM_TWSA_Seasonal.h5",
    "CNNLSTM_pred_cm.npy"
]

print("\nGenerated files:\n")

for f in outputs:
    print(f)