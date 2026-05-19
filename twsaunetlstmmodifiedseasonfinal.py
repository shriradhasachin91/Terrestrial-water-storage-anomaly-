# ============================================================
# ADVANCED SEASONAL U-NET + ConvLSTM TWSA PREDICTION
# INDIA | 2003–2023
# COMPLETE FINAL RESEARCH-GRADE VERSION
# WITH:
# 1. LAND MASK
# 2. MASKED HUBER LOSS
# 3. SEASONAL METRICS
# 4. SEASONAL MAPS
# 5. TIME SERIES
# 6. SCATTER PLOTS
# 7. TABLE FIGURES
# 8. INDIA SHAPEFILE
# 9. NaN SAFE TRAINING
# ============================================================

import os
import glob
import random
import warnings

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# ============================================================
# IMPORTS
# ============================================================

import numpy as np
import pandas as pd
import xarray as xr

import matplotlib.pyplot as plt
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

    Conv2D,
    MaxPooling2D,
    UpSampling2D,

    concatenate,

    TimeDistributed,

    ConvLSTM2D,

    BatchNormalization,
    LayerNormalization,

    SpatialDropout2D,
    Dropout,

    Cropping2D
)

from tensorflow.keras.callbacks import (

    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)

# ============================================================
# GPU SETTINGS
# ============================================================

gpus = tf.config.experimental.list_physical_devices("GPU")

if gpus:

    for gpu in gpus:

        tf.config.experimental.set_memory_growth(
            gpu,
            True
        )

# ============================================================
# FIGURE SETTINGS
# ============================================================

plt.rcParams.update({

    "font.family": "serif",
    "font.size": 11,
    "figure.dpi": 150,
    "savefig.dpi": 600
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
# LOAD DATASETS
# ============================================================

print("\nLoading datasets...")

ds_twsa = xr.open_dataset(twsa_file)

twsa_raw = list(ds_twsa.data_vars.values())[0]

# ============================================================
# SOIL MOISTURE
# ============================================================

sm_files = sorted(
    glob.glob(os.path.join(sm_folder, "*.nc"))
)

ds_sm = xr.open_mfdataset(
    sm_files,
    combine="by_coords"
)

sm_raw = list(ds_sm.data_vars.values())[0]

# ============================================================
# PRECIPITATION
# ============================================================

gpcp_files = sorted(
    glob.glob(os.path.join(gpcp_folder, "*.nc4"))
)

ds_prec = xr.open_mfdataset(
    gpcp_files,
    combine="by_coords",
    engine="netcdf4"
)

prec_raw = list(ds_prec.data_vars.values())[0]

# ============================================================
# ERA5
# ============================================================

ds_era5 = xr.open_dataset(era5_file)

temp_raw = ds_era5["t2m"]

evap_raw = ds_era5["e"]

trans_raw = ds_era5["evavt"]

pevap_raw = ds_era5["pev"]

runoff_raw = ds_era5["ro"]

# ============================================================
# LAI
# ============================================================

ds_lai = xr.open_dataset(lai_file)

hlai_raw = ds_lai["lai_hv"]

llai_raw = ds_lai["lai_lv"]

# ============================================================
# PREPROCESS FUNCTION
# ============================================================

def preprocess(da):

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

    # ========================================================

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

    # ========================================================

    da = da.sel(
        lat=slice(40, 5),
        lon=slice(65, 100)
    )

    # ========================================================

    if "time" in da.coords:

        t = pd.to_datetime(
            da.time.values
        )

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

    return da

# ============================================================
# PREPROCESS VARIABLES
# ============================================================

print("\nPreprocessing variables...")

twsa = preprocess(twsa_raw)

sm = preprocess(sm_raw)

prec = preprocess(prec_raw)

temp = preprocess(temp_raw)

evap = preprocess(evap_raw)

trans = preprocess(trans_raw)

pevap = preprocess(pevap_raw)

runoff = preprocess(runoff_raw)

hlai = preprocess(hlai_raw)

llai = preprocess(llai_raw)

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

twsa = twsa.isel(

    lat=slice(None, None, 4),
    lon=slice(None, None, 4)
)

lat_ref = twsa.lat

lon_ref = twsa.lon

# ============================================================
# REGRID FUNCTION
# ============================================================

def regrid(da):

    return da.interp(

        lat=lat_ref,
        lon=lon_ref,

        method="nearest"
    )

# ============================================================
# REGRID VARIABLES
# ============================================================

sm = regrid(sm)

prec = regrid(prec)

temp = regrid(temp)

evap = regrid(evap)

trans = regrid(trans)

pevap = regrid(pevap)

runoff = regrid(runoff)

hlai = regrid(hlai)

llai = regrid(llai)

# ============================================================
# ALIGN
# ============================================================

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

# ============================================================
# LAND MASK
# ============================================================

print("\nBuilding land mask...")

twsa_np = twsa.values.astype(np.float32)

finite_frac = np.isfinite(
    twsa_np
).mean(axis=0)

land_mask = binary_dilation(

    finite_frac >= 0.60,

    iterations=1
)

print("Land pixels:", land_mask.sum())

# ============================================================
# SAFE NaN FILL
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
# SEASONAL ANOMALY
# ============================================================

print("\nCreating seasonal anomalies...")

def seasonal_anomaly(da):

    clim = da.groupby(
        "time.month"
    ).mean("time")

    return da.groupby("time.month") - clim

twsa = seasonal_anomaly(twsa)

sm = seasonal_anomaly(sm)

prec = seasonal_anomaly(prec)

temp = seasonal_anomaly(temp)

# ============================================================
# CONVERT TO NUMPY
# ============================================================

twsa_np = fill_nan_time(
    twsa.values.astype(np.float32)
)

sm_np = fill_nan_time(
    sm.values.astype(np.float32)
)

prec_np = fill_nan_time(
    prec.values.astype(np.float32)
)

temp_np = fill_nan_time(
    temp.values.astype(np.float32)
)

evap_np = fill_nan_time(
    evap.values.astype(np.float32)
)

trans_np = fill_nan_time(
    trans.values.astype(np.float32)
)

pevap_np = fill_nan_time(
    pevap.values.astype(np.float32)
)

runoff_np = fill_nan_time(
    runoff.values.astype(np.float32)
)

hlai_np = fill_nan_time(
    hlai.values.astype(np.float32)
)

llai_np = fill_nan_time(
    llai.values.astype(np.float32)
)

# ============================================================
# LAG FEATURES
# ============================================================

def make_lag(arr, lag):

    out = np.roll(arr, lag, axis=0)

    out[:lag] = np.nan

    return fill_nan_time(out)

lag1 = make_lag(twsa_np, 1)

lag3 = make_lag(twsa_np, 3)

lag6 = make_lag(twsa_np, 6)

lag12 = make_lag(twsa_np, 12)

# ============================================================
# MONTH FEATURES
# ============================================================

months = pd.to_datetime(
    twsa.time.values
).month.values

month_sin = np.sin(
    2 * np.pi * months / 12
)

month_cos = np.cos(
    2 * np.pi * months / 12
)

n_time = twsa_np.shape[0]

n_lat = twsa_np.shape[1]

n_lon = twsa_np.shape[2]

month_sin_3d = np.zeros(
    (n_time, n_lat, n_lon),
    dtype=np.float32
)

month_cos_3d = np.zeros(
    (n_time, n_lat, n_lon),
    dtype=np.float32
)

for i in range(n_time):

    month_sin_3d[i] = month_sin[i]

    month_cos_3d[i] = month_cos[i]

# ============================================================
# STACK FEATURES
# ============================================================

print("\nStacking features...")

X_all = np.stack([

    sm_np,
    prec_np,
    temp_np,

    evap_np,
    trans_np,
    pevap_np,

    runoff_np,

    hlai_np,
    llai_np,

    lag1,
    lag3,
    lag6,
    lag12,

    month_sin_3d,
    month_cos_3d

], axis=-1)

y_all = twsa_np.copy()

# ============================================================
# REMOVE INITIAL LAGS
# ============================================================

X_all = X_all[12:]

y_all = y_all[12:]

# ============================================================
# OCEAN MASK = 0
# ============================================================

for t in range(y_all.shape[0]):

    y_all[t][~land_mask] = 0.0

# ============================================================
# NORMALIZATION
# ============================================================

print("\nNormalizing data...")

n_t, n_lat, n_lon, n_var = X_all.shape

scaler_X = StandardScaler()

X_all = scaler_X.fit_transform(

    X_all.reshape(-1, n_var)

).reshape(

    n_t,
    n_lat,
    n_lon,
    n_var
)

land_values = y_all[:, land_mask]

y_mean = np.mean(land_values)

y_std = np.std(land_values)

if y_std < 1e-6:

    raise RuntimeError("y_std too small")

y_all = (y_all - y_mean) / y_std

y_all = np.nan_to_num(y_all)

# ============================================================
# CREATE SEQUENCES
# ============================================================

SEQ = 12

X_seq = []

y_seq = []

for i in range(SEQ, len(X_all)):

    X_seq.append(
        X_all[i-SEQ:i]
    )

    y_seq.append(
        y_all[i]
    )

X = np.array(
    X_seq,
    dtype=np.float32
)

y = np.array(
    y_seq,
    dtype=np.float32
)

# ============================================================
# ADD CHANNEL
# ============================================================

y = y[..., np.newaxis]

# ============================================================
# SPLIT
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

print("\nTrain shape:", X_train.shape)

print("Validation shape:", X_val.shape)

print("Test shape:", X_test.shape)

# ============================================================
# CUSTOM LOSS
# ============================================================

land_mask_tf = tf.constant(
    land_mask.astype(np.float32)
)

def masked_huber(y_true, y_pred):

    mask = land_mask_tf

    mask = tf.expand_dims(mask, axis=0)

    mask = tf.expand_dims(mask, axis=-1)

    y_true_masked = y_true * mask

    y_pred_masked = y_pred * mask

    loss = tf.keras.losses.Huber()(

        y_true_masked,
        y_pred_masked
    )

    return loss

# ============================================================
# BUILD MODEL
# ============================================================

print("\nBuilding model...")

seq_len = X_train.shape[1]

H = X_train.shape[2]

W = X_train.shape[3]

C = X_train.shape[4]

inputs = Input(
    shape=(seq_len, H, W, C)
)

# ============================================================
# ENCODER BLOCK 1
# ============================================================

c1 = TimeDistributed(

    Conv2D(

        32,
        (3,3),

        activation="relu",
        padding="same"
    )

)(inputs)

c1 = TimeDistributed(
    BatchNormalization()
)(c1)

c1 = TimeDistributed(

    Conv2D(

        32,
        (3,3),

        activation="relu",
        padding="same"
    )

)(c1)

c1 = TimeDistributed(
    SpatialDropout2D(0.1)
)(c1)

p1 = TimeDistributed(

    MaxPooling2D(

        pool_size=(2,2),
        padding="same"
    )

)(c1)

# ============================================================
# ENCODER BLOCK 2
# ============================================================

c2 = TimeDistributed(

    Conv2D(

        64,
        (3,3),

        activation="relu",
        padding="same"
    )

)(p1)

c2 = TimeDistributed(
    BatchNormalization()
)(c2)

c2 = TimeDistributed(

    Conv2D(

        64,
        (3,3),

        activation="relu",
        padding="same"
    )

)(c2)

c2 = TimeDistributed(
    SpatialDropout2D(0.1)
)(c2)

p2 = TimeDistributed(

    MaxPooling2D(

        pool_size=(2,2),
        padding="same"
    )

)(c2)

# ============================================================
# BOTTLENECK
# ============================================================

lstm = ConvLSTM2D(

    filters=128,

    kernel_size=(3,3),

    activation="tanh",

    recurrent_dropout=0.2,

    padding="same",

    return_sequences=False

)(p2)

lstm = LayerNormalization()(lstm)

# ============================================================
# DECODER BLOCK 1
# ============================================================

u1 = UpSampling2D(
    size=(2,2)
)(lstm)

u1 = Cropping2D(
    cropping=((0,1),(0,1))
)(u1)

skip2 = c2[:, -1]

u1 = concatenate([u1, skip2])

c3 = Conv2D(

    64,
    (3,3),

    activation="relu",
    padding="same"

)(u1)

c3 = BatchNormalization()(c3)

c3 = Conv2D(

    64,
    (3,3),

    activation="relu",
    padding="same"

)(c3)

# ============================================================
# DECODER BLOCK 2
# ============================================================

u2 = UpSampling2D(
    size=(2,2)
)(c3)

skip1 = c1[:, -1]

u2 = concatenate([u2, skip1])

c4 = Conv2D(

    32,
    (3,3),

    activation="relu",
    padding="same"

)(u2)

c4 = BatchNormalization()(c4)

c4 = Conv2D(

    32,
    (3,3),

    activation="relu",
    padding="same"

)(c4)

c4 = Dropout(0.1)(c4)

# ============================================================
# OUTPUT
# ============================================================

outputs = Conv2D(

    1,
    (1,1),

    activation="linear"

)(c4)

# ============================================================
# FINAL MODEL
# ============================================================

model = Model(inputs, outputs)

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-4
    ),

    loss=masked_huber,

    metrics=["mae"]
)

model.summary()

# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    EarlyStopping(

        monitor="val_loss",

        patience=10,

        restore_best_weights=True,

        verbose=1
    ),

    ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=5,

        min_lr=1e-6,

        verbose=1
    ),

    ModelCheckpoint(

        "BEST_SEASONAL_UNET.keras",

        monitor="val_loss",

        save_best_only=True,

        verbose=1
    )
]

# ============================================================
# TRAINING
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
# PREDICTION
# ============================================================

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

# ============================================================
# DENORMALIZE
# ============================================================

y_pred_cm = (y_pred * y_std) + y_mean

y_test_cm = (y_test * y_std) + y_mean

# ============================================================
# APPLY MASK
# ============================================================

ocean_mask = ~land_mask

for t in range(y_pred_cm.shape[0]):

    y_pred_cm[t][ocean_mask] = np.nan

    y_test_cm[t][ocean_mask] = np.nan

# ============================================================
# METRICS
# ============================================================

obs = y_test_cm[:, land_mask].flatten()

sim = y_pred_cm[:, land_mask].flatten()

valid = np.isfinite(obs) & np.isfinite(sim)

obs = obs[valid]

sim = sim[valid]

rmse = np.sqrt(
    mean_squared_error(obs, sim)
)

mae = mean_absolute_error(obs, sim)

r2 = r2_score(obs, sim)

corr = np.corrcoef(obs, sim)[0,1]

print("\n===================================")
print("OVERALL PERFORMANCE")
print("===================================")

print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")
print(f"R2   : {r2:.4f}")
print(f"CORR : {corr:.4f}")

# ============================================================
# SAVE MODEL
# ============================================================

model.save(
    "ADVANCED_SEASONAL_UNET.keras"
)

np.save(
    "advanced_predictions.npy",
    y_pred_cm
)

# ============================================================
# FIGURE 1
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
ax.set_title("Training History")

ax.legend()

plt.tight_layout()

plt.savefig(
    "Fig1_Training_History.png"
)

plt.show()

# ============================================================
# FIGURE 2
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

plt.savefig(
    "Fig2_Overall_Scatter.png"
)

plt.show()

# ============================================================
# SEASONS
# ============================================================

all_times = twsa.time.values

seq_times = all_times[12+SEQ:]

test_times = seq_times[split:]

test_months = pd.DatetimeIndex(
    test_times
).month

seasons = {

    "Winter": [12,1,2],

    "Pre-Monsoon": [3,4,5],

    "Monsoon": [6,7,8,9],

    "Post-Monsoon": [10,11]
}

# ============================================================
# FIGURE 3
# ============================================================

proj = ccrs.PlateCarree()

lon2d, lat2d = np.meshgrid(
    lon_ref.values,
    lat_ref.values
)

fig = plt.figure(figsize=(20,13))

gs = gridspec.GridSpec(

    3,
    4,

    hspace=0.18,
    wspace=0.08
)

obs_all = np.nanmean(
    y_test_cm,
    axis=0
).squeeze()

pred_all = np.nanmean(
    y_pred_cm,
    axis=0
).squeeze()

vmax_main = np.nanmax(
    np.abs([obs_all, pred_all])
)

bias_all = pred_all - obs_all

vmax_bias = np.nanmax(
    np.abs(bias_all)
)

for col, (sname, months) in enumerate(
    seasons.items()
):

    msk = np.isin(
        test_months,
        months
    )

    obs_map = np.nanmean(
        y_test_cm[msk],
        axis=0
    ).squeeze()

    pred_map = np.nanmean(
        y_pred_cm[msk],
        axis=0
    ).squeeze()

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

        ax.set_extent([65,100,5,40])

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

plt.savefig(

    "Fig3_Seasonal_Maps.png",

    dpi=600,

    bbox_inches="tight"
)

plt.show()

# ============================================================
# FIGURE 4
# ============================================================

season_names = []

rmse_vals = []

mae_vals = []

r2_vals = []

for sname, months in seasons.items():

    msk = np.isin(
        test_months,
        months
    )

    obs_s = y_test_cm[msk][:, land_mask].flatten()

    sim_s = y_pred_cm[msk][:, land_mask].flatten()

    valid = np.isfinite(obs_s) & np.isfinite(sim_s)

    obs_s = obs_s[valid]

    sim_s = sim_s[valid]

    season_names.append(sname)

    rmse_vals.append(
        np.sqrt(
            mean_squared_error(obs_s, sim_s)
        )
    )

    mae_vals.append(
        mean_absolute_error(obs_s, sim_s)
    )

    r2_vals.append(
        r2_score(obs_s, sim_s)
    )

fig, axes = plt.subplots(
    1,
    3,
    figsize=(14,4)
)

axes[0].bar(
    season_names,
    rmse_vals
)

axes[0].set_title("RMSE")

axes[1].bar(
    season_names,
    mae_vals
)

axes[1].set_title("MAE")

axes[2].bar(
    season_names,
    r2_vals
)

axes[2].set_title("R²")

plt.tight_layout()

plt.savefig(
    "Fig4_Seasonal_Metrics_BarChart.png"
)

plt.show()

# ============================================================
# FIGURE 5
# ============================================================

fig, ax = plt.subplots(
    figsize=(10,3)
)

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

    colLabels=[
        "Season",
        "RMSE",
        "MAE",
        "R²"
    ],

    loc="center"
)

table.auto_set_font_size(False)

table.set_fontsize(10)

plt.savefig(
    "Fig5_Seasonal_Metrics_Table.png"
)

plt.show()

# ============================================================
# FIGURE 6
# ============================================================

fig, axes = plt.subplots(

    4,
    2,

    figsize=(14,16)
)

for idx, (sname, months) in enumerate(
    seasons.items()
):

    msk = np.isin(
        test_months,
        months
    )

    obs_ts = np.nanmean(

        y_test_cm[msk][:, land_mask],

        axis=1
    )

    pred_ts = np.nanmean(

        y_pred_cm[msk][:, land_mask],

        axis=1
    )

    dates = pd.DatetimeIndex(
        test_times
    )[msk]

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

    ax1.set_title(
        f"{sname} Time Series"
    )

    ax1.legend()

    obs_sc = y_test_cm[msk][:, land_mask].flatten()

    pred_sc = y_pred_cm[msk][:, land_mask].flatten()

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

    mn = min(
        obs_sc.min(),
        pred_sc.min()
    )

    mx = max(
        obs_sc.max(),
        pred_sc.max()
    )

    ax2.plot(
        [mn,mx],
        [mn,mx],
        "k--"
    )

    ax2.set_title(
        f"{sname} Scatter"
    )

plt.tight_layout()

plt.savefig(
    "Fig6_Seasonal_TimeSeries_Scatter.png"
)

plt.show()

# ============================================================
# COMPLETE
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

    "ADVANCED_SEASONAL_UNET.keras",

    "BEST_SEASONAL_UNET.keras",

    "advanced_predictions.npy"
]

print("\nGenerated files:\n")

for f in outputs:

    print(f)