import os
import sys
import json
import tempfile
import ee
import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta, timezone

SERVICE_ACCOUNT = 'gee-monitor-bot@ree-achasov.iam.gserviceaccount.com'
KEY_FILE = 'gee-key.json'

def init_ee():
    # 1. Локальный запуск с файлом ключа
    if os.path.exists(KEY_FILE):
        credentials = ee.ServiceAccountCredentials(SERVICE_ACCOUNT, KEY_FILE)
        ee.Initialize(credentials, project='ree-achasov')
        return

    # 2. Облачный запуск через Streamlit Secrets
    try:
        import streamlit as st
        if "gee_key" in st.secrets:
            key_dict = dict(st.secrets["gee_key"])
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as tmp:
                json.dump(key_dict, tmp)
                tmp_path = tmp.name
            try:
                credentials = ee.ServiceAccountCredentials(key_dict["client_email"], tmp_path)
                ee.Initialize(credentials, project=key_dict.get("project_id", "ree-achasov"))
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            return
    except Exception as e:
        raise RuntimeError(f"Помилка ініціалізації Google Earth Engine: {e}")

    raise FileNotFoundError("Не знайдено файл gee-key.json або налаштування gee_key у Streamlit Secrets.")

DISTRICTS_FILE = 'kharkiv_districts.geojson'

TRANS_MAP = {
    'Шевченківський': 'Шевченківський р-н',
    'Shevchenkivskyi': 'Шевченківський р-н',
    'Київський': 'Київський р-н',
    'Kyivskyi': 'Київський р-н',
    'Слобідський': 'Слобідський р-н',
    'Slobidskyi': 'Слобідський р-н',
    'Холодногірський': 'Холодногірський р-н',
    'Kholodnohirskyi': 'Холодногірський р-н',
    'Салтівський': 'Салтівський р-н',
    'Saltivskyi': 'Салтівський р-н',
    'Московський': 'Салтівський р-н',
    'Новобаварський': 'Новобаварський р-н',
    'Novobavarskyi': 'Новобаварський р-н',
    'Основ’янський': 'Основ’янський р-н',
    "Основ'янський": 'Основ’янський р-н',
    'Osnovyansky': 'Основ’янський р-н',
    'Індустріальний': 'Індустріальний р-н',
    'Industrialnyi': 'Індустріальний р-н',
    'Немишлянський': 'Немишлянський р-н',
    'Nemyshlianskyi': 'Немишлянський р-н',
}

def normalize_name(raw_name):
    if not isinstance(raw_name, str):
        return None
    for key, val in TRANS_MAP.items():
        if key.lower() in raw_name.lower():
            return val
    return None

def load_boundaries(filepath):
    gdf = gpd.read_file(filepath)
    if gdf.crs is None or gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    name_col = 'name' if 'name' in gdf.columns else gdf.columns[0]
    gdf['Район'] = gdf[name_col].apply(normalize_name)
    gdf = gdf.dropna(subset=['Район']).copy()
    gdf['Тип'] = 'Міський район'
    gdf_metric = gdf.to_crs(epsg=32637)
    gdf['Площа_км2'] = (gdf_metric.geometry.area / 1e6).round(2)
    return gdf[['Район', 'Тип', 'Площа_км2', 'geometry']]

def mask_clouds_and_scale(image):
    qa = image.select('QA_PIXEL')
    cloud_mask = (
        qa.bitwiseAnd(1 << 1).eq(0)
        .And(qa.bitwiseAnd(1 << 2).eq(0))
        .And(qa.bitwiseAnd(1 << 3).eq(0))
        .And(qa.bitwiseAnd(1 << 4).eq(0))
    )
    optical = image.select(['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7']).multiply(0.0000275).add(-0.2)
    lst_c = image.select('ST_B10').multiply(0.00341802).add(149.0).subtract(273.15).toFloat().rename('LST')
    ndvi = optical.normalizedDifference(['SR_B5', 'SR_B4']).toFloat().rename('NDVI')
    ndbi = optical.normalizedDifference(['SR_B6', 'SR_B5']).toFloat().rename('NDBI')
    return image.addBands([lst_c, ndvi, ndbi], overwrite=True).updateMask(cloud_mask)

def evaluate_collection(col, city_geom, min_clear_ratio=0.35):
    def score_scene(img):
        masked = mask_clouds_and_scale(img)
        valid_count = masked.select('LST').reduceRegion(
            reducer=ee.Reducer.count(),
            geometry=city_geom,
            scale=120,
            maxPixels=1e7
        ).get('LST')
        total_count = img.select('ST_B10').unmask(0).reduceRegion(
            reducer=ee.Reducer.count(),
            geometry=city_geom,
            scale=120,
            maxPixels=1e7
        ).get('ST_B10')
        clear_ratio = ee.Number(valid_count).divide(ee.Number(total_count).max(1))
        return masked.set('clear_ratio', clear_ratio)

    scored = col.map(score_scene)
    return scored.filter(ee.Filter.gte('clear_ratio', min_clear_ratio)).sort('system:time_start', False)

def get_available_scenes(start_str, end_str, min_clear_ratio=0.30):
    init_ee()
    gdf = load_boundaries(DISTRICTS_FILE)
    ee_fc = ee.FeatureCollection(json.loads(gdf.to_json()))
    city_geom = ee_fc.geometry()

    end_plus = (datetime.strptime(end_str, '%Y-%m-%d') + timedelta(days=1)).strftime('%Y-%m-%d')
    l8 = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    l9 = ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')
    col = l8.merge(l9).filterBounds(city_geom).filterDate(start_str, end_plus)
    usable = evaluate_collection(col, city_geom, min_clear_ratio=min_clear_ratio)

    info = usable.reduceColumns(
        ee.Reducer.toList(4),
        ['system:index', 'system:time_start', 'SPACECRAFT_ID', 'clear_ratio']
    ).getInfo()

    scenes = []
    seen_dates = set()
    for idx, ts, sat, ratio in info.get('list', []):
        dt_str = datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc).strftime('%Y-%m-%d')
        if dt_str in seen_dates:
            continue
        seen_dates.add(dt_str)
        scenes.append({
            'date': dt_str,
            'satellite': sat.replace('_', ' '),
            'clear_pct': round(ratio * 100, 1)
        })
    return scenes

def run_monitoring(start_str=None, end_str=None, mode='auto'):
    init_ee()
    print("Завантаження геометрій 9 районів Харкова...")
    gdf = load_boundaries(DISTRICTS_FILE)
    geojson_dict = json.loads(gdf.to_json())
    ee_fc = ee.FeatureCollection(geojson_dict)
    city_geom = ee_fc.geometry()

    now_utc = datetime.now(timezone.utc)
    l8 = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    l9 = ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')
    base_col = l8.merge(l9).filterBounds(city_geom)

    is_fallback = False

    if mode == 'single' and end_str:
        dt_target = datetime.strptime(end_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
        d1 = (dt_target - timedelta(days=1)).strftime('%Y-%m-%d')
        d2 = (dt_target + timedelta(days=2)).strftime('%Y-%m-%d')
        usable = evaluate_collection(base_col.filterDate(d1, d2), city_geom, min_clear_ratio=0.10)
        count = usable.size().getInfo()
        if count == 0:
            raise RuntimeError(f"На обрану дату ({end_str}) придатних знімків не знайдено.")
        target_col = usable
        scenes_used = count
        status_text = f"Обраний знімок за {end_str}"

    elif mode == 'range' and start_str and end_str:
        end_plus = (datetime.strptime(end_str, '%Y-%m-%d') + timedelta(days=1)).strftime('%Y-%m-%d')
        usable = evaluate_collection(base_col.filterDate(start_str, end_plus), city_geom, min_clear_ratio=0.25)
        count = usable.size().getInfo()
        if count == 0:
            raise RuntimeError(f"За період {start_str} — {end_str} не знайдено безхмарних знімків над Харковом.")
        target_col = usable
        scenes_used = count
        status_text = f"Період спостережень: {start_str} — {end_str}"

    else:
        start_14 = now_utc - timedelta(days=14)
        usable_14 = evaluate_collection(
            base_col.filterDate(start_14.strftime('%Y-%m-%d'), now_utc.strftime('%Y-%m-%d')),
            city_geom,
            min_clear_ratio=0.40
        )
        count_14 = usable_14.size().getInfo()
        if count_14 > 0:
            target_col = usable_14
            scenes_used = count_14
            status_text = "Оперативні дані (за останні 2 тижні)"
        else:
            is_fallback = True
            status_text = "Архівний зріз (за 2 тижні хмарно — показано останній доступний знімок)"
            start_arch = now_utc - timedelta(days=120)
            usable_arch = evaluate_collection(
                base_col.filterDate(start_arch.strftime('%Y-%m-%d'), now_utc.strftime('%Y-%m-%d')),
                city_geom,
                min_clear_ratio=0.40
            )
            if usable_arch.size().getInfo() == 0:
                raise RuntimeError("Не знайдено жодного придатного знімка Landsat 8/9 за останні 120 діб.")
            latest_arch_ts = ee.Image(usable_arch.first()).get('system:time_start').getInfo()
            cutoff_arch = latest_arch_ts - (16 * 24 * 3600 * 1000)
            target_col = usable_arch.filter(ee.Filter.gte('system:time_start', cutoff_arch))
            scenes_used = target_col.size().getInfo()

    latest_img = ee.Image(target_col.sort('system:time_start', False).first())
    latest_ts = latest_img.get('system:time_start').getInfo()
    latest_dt = datetime.fromtimestamp(latest_ts / 1000.0, tz=timezone.utc)
    scene_date_str = latest_dt.strftime('%Y-%m-%d')
    days_ago = max(0, (now_utc.date() - latest_dt.date()).days)
    clear_pct = round(latest_img.get('clear_ratio').getInfo() * 100, 1)

    if mode == 'range' and scenes_used > 1:
        composite = target_col.select(['LST', 'NDVI', 'NDBI']).median().clip(ee_fc)
    else:
        composite = target_col.sort('system:time_start', True).select(['LST', 'NDVI', 'NDBI']).mosaic().clip(ee_fc)

    # Зональная статистика
    reducer = (
        ee.Reducer.mean()
        .combine(ee.Reducer.min(), sharedInputs=True)
        .combine(ee.Reducer.max(), sharedInputs=True)
    )
    stats_fc = composite.reduceRegions(
        collection=ee_fc,
        reducer=reducer,
        scale=30,
        tileScale=4
    ).getInfo()

    rows = []
    for feat in stats_fc['features']:
        props = feat['properties']
        rows.append({
            'Район': props['Район'],
            'LST_серед_C': round(props['LST_mean'], 2) if props.get('LST_mean') is not None else None,
            'LST_мін_C': round(props['LST_min'], 2) if props.get('LST_min') is not None else None,
            'LST_макс_C': round(props['LST_max'], 2) if props.get('LST_max') is not None else None,
            'NDVI_серед': round(props['NDVI_mean'], 3) if props.get('NDVI_mean') is not None else None,
            'NDBI_серед': round(props['NDBI_mean'], 3) if props.get('NDBI_mean') is not None else None,
        })

    stats_df = pd.DataFrame(rows)
    result_gdf = gdf.merge(stats_df, on='Район', how='left')

    valid_lst = result_gdf['LST_серед_C'].dropna()
    baseline_temp = valid_lst.min() if len(valid_lst) > 0 else 0.0
    result_gdf['Аномалія_dT_C'] = (result_gdf['LST_серед_C'] - baseline_temp).round(2)

    report_cols = [
        'Район', 'Тип', 'Площа_км2', 'LST_серед_C', 'LST_мін_C',
        'LST_макс_C', 'Аномалія_dT_C', 'NDVI_серед', 'NDBI_серед'
    ]
    result_gdf[report_cols].to_csv('kharkiv_lst_report.csv', index=False, encoding='utf-8-sig')
    result_gdf.to_file('kharkiv_lst.gpkg', driver='GPKG')

    percentiles = composite.select('LST').reduceRegion(
        reducer=ee.Reducer.percentile([2, 98]),
        geometry=city_geom,
        scale=60,
        maxPixels=1e8
    ).getInfo()

    vmin = round(percentiles.get('LST_p2', -10.0), 1)
    vmax = round(percentiles.get('LST_p98', 5.0), 1)
    if vmin >= vmax:
        vmax = vmin + 5.0

    minx, miny, maxx, maxy = result_gdf.total_bounds
    region_4326 = ee.Geometry.Rectangle([float(minx), float(miny), float(maxx), float(maxy)])

    lst_reproj = composite.select('LST').toFloat().reproject(crs='EPSG:3857', scale=100)
    sample_feat = lst_reproj.sampleRectangle(region=region_4326, defaultValue=-999).getInfo()

    lst_array = np.array(sample_feat['properties']['LST'], dtype=float)
    lst_masked = np.ma.masked_where((lst_array <= -900) | np.isnan(lst_array), lst_array)

    coords = sample_feat['geometry']['coordinates'][0]
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    exact_bounds = [[float(min(lats)), float(min(lons))], [float(max(lats)), float(max(lons))]]

    cmap = plt.get_cmap('RdYlBu_r').copy()
    cmap.set_bad(alpha=0.0)

    h, w = lst_masked.shape
    dpi = 100
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(lst_masked, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='bilinear', aspect='auto')
    ax.axis('off')
    plt.savefig('lst_heatmap.png', transparent=True, dpi=dpi)
    plt.close(fig)

    meta = {
        "run_date": now_utc.strftime('%Y-%m-%d'),
        "scene_date": scene_date_str,
        "days_ago": int(days_ago),
        "is_fallback": is_fallback,
        "mode": mode,
        "status_text": status_text,
        "clear_pct": clear_pct,
        "scenes_count": int(scenes_used),
        "vmin": float(vmin),
        "vmax": float(vmax),
        "bounds": exact_bounds
    }
    with open('heatmap_meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Готово! Дата знімка: {scene_date_str}, діапазон: {vmin}..{vmax} °C")
    return meta

if __name__ == '__main__':
    if len(sys.argv) == 3:
        run_monitoring(start_str=sys.argv[1], end_str=sys.argv[2], mode='range')
    elif len(sys.argv) == 2:
        run_monitoring(end_str=sys.argv[1], mode='single')
    else:
        run_monitoring(mode='auto')
