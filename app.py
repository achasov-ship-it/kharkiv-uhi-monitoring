import base64
import hmac
import json
import os
from datetime import date, timedelta
import pandas as pd
import geopandas as gpd
import streamlit as st
import folium
from streamlit_folium import st_folium
import plotly.express as px
import monitor_kharkiv

# 1. Настройка страницы
st.set_page_config(
    page_title="Тепловий моніторинг м. Харків (Landsat 8/9)",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="metric-container"] {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        padding: 15px 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
</style>
""", unsafe_allow_html=True)

# Проверка прав администратора через st.secrets["admin_password"]
def check_admin_access() -> bool:
    if st.session_state.get("is_admin", False):
        return True

    # Получаем пароль из Streamlit Secrets (или fallback для локального теста)
    expected_pwd = None
    try:
        if "admin_password" in st.secrets:
            expected_pwd = str(st.secrets["admin_password"])
    except Exception:
        pass

    if not expected_pwd:
        expected_pwd = os.environ.get("ADMIN_PASSWORD", "kharkiv2026")

    with st.expander("🔐 Розширений доступ (вибір дат)", expanded=False):
        pwd_input = st.text_input(
            "Пароль адміністратора:",
            type="password",
            key="admin_pwd_input",
            placeholder="Введіть пароль..."
        )
        if st.button("Увійти", use_container_width=True):
            if hmac.compare_digest(pwd_input, expected_pwd):
                st.session_state["is_admin"] = True
                st.rerun()
            else:
                st.error("Невірний пароль")
    return False

# 2. Загрузка локальных данных без устаревающего кеша
def load_data():
    if not os.path.exists("kharkiv_lst_report.csv") or not os.path.exists("kharkiv_lst.gpkg"):
        return None, None, None, None
    
    df = pd.read_csv("kharkiv_lst_report.csv")
    gdf = gpd.read_file("kharkiv_lst.gpkg")
    if gdf.crs is None or gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    
    meta = {}
    if os.path.exists("heatmap_meta.json"):
        with open("heatmap_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

    img_data_uri = None
    if os.path.exists("lst_heatmap.png"):
        with open("lst_heatmap.png", "rb") as img_f:
            b64 = base64.b64encode(img_f.read()).decode("utf-8")
            img_data_uri = f"data:image/png;base64,{b64}"
            
    return df, gdf, meta, img_data_uri

@st.cache_data(ttl=3600)
def fetch_scenes_cached(start_str, end_str):
    return monitor_kharkiv.get_available_scenes(start_str, end_str, min_clear_ratio=0.30)

# 3. Боковая панель (Sidebar)
with st.sidebar:
    st.markdown("## 🛰️ Геопортал моніторингу")
    st.caption("Супутниковий аналіз теплового поля (LST) м. Харків за даними Landsat 8/9")
    
    st.divider()
    
    is_admin = check_admin_access()

    if is_admin:
        col_adm1, col_adm2 = st.columns([2, 1])
        with col_adm1:
            st.caption("🔓 Режим адміністратора")
        with col_adm2:
            if st.button("Вийти", use_container_width=True):
                st.session_state["is_admin"] = False
                st.rerun()

        st.subheader("📅 Вибір дати або періоду")
        date_mode = st.radio(
            "Режим вибірки:",
            options=[
                "Авто (останні 2 тижні / свіжий знімок)",
                "Конкретна дата прольоту",
                "Довільний діапазон дат (медіана)"
            ],
            index=0
        )

        today = date.today()

        if date_mode == "Авто (останні 2 тижні / свіжий знімок)":
            if st.button("🔄 Оновити актуальні дані", use_container_width=True):
                with st.spinner("Запит до Google Earth Engine..."):
                    try:
                        monitor_kharkiv.run_monitoring(mode='auto')
                        st.rerun()
                    except Exception as e:
                        st.error(f"Помилка: {e}")

        elif date_mode == "Конкретна дата прольоту":
            search_range = st.date_input(
                "Діапазон пошуку ясних знімків:",
                value=(today - timedelta(days=240), today),
                max_value=today
            )
            if isinstance(search_range, tuple) and len(search_range) == 2:
                s_str = search_range[0].strftime('%Y-%m-%d')
                e_str = search_range[1].strftime('%Y-%m-%d')
                try:
                    scenes = fetch_scenes_cached(s_str, e_str)
                except Exception as e:
                    scenes = []
                    st.error(f"Помилка пошуку сцен: {e}")

                if scenes:
                    scene_labels = [
                        f"{sc['date']} ({sc['satellite']} • чистота {sc['clear_pct']}%)"
                        for sc in scenes
                    ]
                    chosen_label = st.selectbox("Оберіть доступний знімок:", options=scene_labels)
                    chosen_date = chosen_label.split(" ")[0]
                    if st.button("🛰️ Завантажити обраний знімок", use_container_width=True, type="primary"):
                        with st.spinner(f"Обробка знімка за {chosen_date}..."):
                            try:
                                monitor_kharkiv.run_monitoring(end_str=chosen_date, mode='single')
                                st.rerun()
                            except Exception as e:
                                st.error(f"Помилка: {e}")
                else:
                    st.warning("У цьому діапазоні немає безхмарних знімків над Харковом. Розширте дати пошуку.")

        elif date_mode == "Довільний діапазон дат (медіана)":
            custom_range = st.date_input(
                "Оберіть початок і кінець періоду:",
                value=(today - timedelta(days=90), today - timedelta(days=60)),
                max_value=today
            )
            if isinstance(custom_range, tuple) and len(custom_range) == 2:
                c_start = custom_range[0].strftime('%Y-%m-%d')
                c_end = custom_range[1].strftime('%Y-%m-%d')
                if st.button("📊 Розрахувати за обраний період", use_container_width=True, type="primary"):
                    with st.spinner(f"Розрахунок композиту за {c_start} — {c_end}..."):
                        try:
                            monitor_kharkiv.run_monitoring(start_str=c_start, end_str=c_end, mode='range')
                            st.rerun()
                        except Exception as e:
                            st.error(f"Помилка: {e}")

        st.divider()

df, gdf, meta, img_data_uri = load_data()

if df is None:
    st.error("⚠️ Файли даних не знайдено! Увійдіть у режим адміністратора на бічній панелі та оновіть дані.")
    st.stop()

with st.sidebar:
    # Фильтр районов города
    all_districts = sorted(df['Район'].dropna().unique().tolist())
    selected_districts = st.multiselect(
        "Оберіть райони для аналізу:",
        options=all_districts,
        default=all_districts
    )
    
    st.divider()
    
    # Настройки карты
    st.subheader("Налаштування карти")
    basemap_choice = st.selectbox(
        "Базова підкладка карти:",
        options=["OpenStreetMap (вулиці та об'єкти)", "Супутниковий знімок (Esri World Imagery)"],
        index=0
    )
    show_raster = st.checkbox("Відображати тепловий растр (LST)", value=True)
    raster_opacity = st.slider("Прозорість растру", min_value=0.1, max_value=1.0, value=0.75, step=0.05)
    
    st.divider()
    
    # Метаданные снимков
    if meta:
        scene_date = meta.get('scene_date', meta.get('date', 'Н/Д'))
        days_ago = meta.get('days_ago')
        age_str = f" ({days_ago} дн. тому)" if days_ago is not None else ""
        info_text = (
            f"**📅 Дата зйомки супутника:** {scene_date}{age_str}\n\n"
            f"**☁️ Чистота неба над містом:** {meta.get('clear_pct', 'Н/Д')}%\n\n"
            f"**🛰️ Використано сцен:** {meta.get('scenes_count', 'Н/Д')}\n\n"
            f"**🌡️ Діапазон шкали:** {meta.get('vmin', 0)}°C ... {meta.get('vmax', 0)}°C"
        )
        if meta.get("is_fallback"):
            st.warning(f"⚠️ {meta.get('status_text', 'Показано останній доступний знімок')}\n\n{info_text}")
        else:
            st.success(f"✅ {meta.get('status_text', 'Дані завантажено')}\n\n{info_text}")

# Применение фильтров
if not selected_districts:
    st.warning("Будь ласка, оберіть хоча б один район на бічній панелі.")
    st.stop()

filtered_df = df[df['Район'].isin(selected_districts)].copy()
filtered_gdf = gdf[gdf['Район'].isin(selected_districts)].copy()

# 4. Заголовок, статус актуальности и ключевые метрики (KPI)
st.title("🛰️ Моніторинг теплового поля та міських островів тепла м. Харків")

if meta:
    scene_date = meta.get('scene_date', meta.get('date', 'Н/Д'))
    days_ago = meta.get('days_ago')
    age_note = f" ({days_ago} дн. тому)" if days_ago is not None else ""
    if meta.get("is_fallback"):
        st.info(
            f"ℹ️ **За останні 2 тижні над Харковом суцільна хмарність.** "
            f"На карті відображено останній придатний супутниковий знімок від **{scene_date}**{age_note} "
            f"(видимість території міста — {meta.get('clear_pct', 'Н/Д')}%)."
        )
    else:
        st.caption(f"📅 **{meta.get('status_text', 'Зйомка Landsat 8/9')}** • Дата кадру: **{scene_date}**{age_note} • Видимість міста: {meta.get('clear_pct', 'Н/Д')}%")

col1, col2, col3, col4 = st.columns(4)

valid_df = filtered_df.dropna(subset=['LST_серед_C'])

if not valid_df.empty:
    hottest_row = valid_df.loc[valid_df['LST_серед_C'].idxmax()]
    coolest_row = valid_df.loc[valid_df['LST_серед_C'].idxmin()]
    avg_temp = valid_df['LST_серед_C'].mean()
    max_anomaly = valid_df['Аномалія_dT_C'].max()
    
    with col1:
        st.metric(
            label="🔥 Найспекотніший район",
            value=f"{hottest_row['LST_серед_C']} °C",
            delta=f"{hottest_row['Район']} (+{hottest_row['Аномалія_dT_C']} °C)",
            delta_color="inverse"
        )
    with col2:
        st.metric(
            label="❄️ Найпрохолодніший район",
            value=f"{coolest_row['LST_серед_C']} °C",
            delta=f"{coolest_row['Район']} (базовий мінімум)",
            delta_color="normal"
        )
    with col3:
        st.metric(
            label="🌡️ Середня LST по вибірці",
            value=f"{avg_temp:.2f} °C",
            delta=f"Районів у вибірці: {len(valid_df)}",
            delta_color="off"
        )
    with col4:
        st.metric(
            label="📈 Макс. теплова аномалія (ΔT)",
            value=f"+{max_anomaly:.2f} °C",
            delta="Перегрів відносно мінімуму міста",
            delta_color="inverse"
        )

st.divider()

# 5. Интерактивная карта
st.subheader("🗺️ Просторовий розподіл температури земної поверхні (LST)")

m = folium.Map(location=[49.9935, 36.2304], zoom_start=11, tiles=None)

folium.TileLayer(
    tiles="OpenStreetMap",
    name="OpenStreetMap (схема)",
    show=(basemap_choice == "OpenStreetMap (вулиці та об'єкти)")
).add_to(m)

folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri World Imagery",
    name="Супутниковий знімок (Esri)",
    show=(basemap_choice == "Супутниковий знімок (Esri World Imagery)")
).add_to(m)

if show_raster and img_data_uri and "bounds" in meta:
    folium.raster_layers.ImageOverlay(
        name="Теплова карта LST (Landsat 8/9)",
        image=img_data_uri,
        bounds=meta["bounds"],
        opacity=raster_opacity,
        interactive=True,
        cross_origin=False,
        zindex=1
    ).add_to(m)

valid_gdf = filtered_gdf[filtered_gdf.geometry.notnull() & ~filtered_gdf.geometry.is_empty].copy()
if not valid_gdf.empty:
    geojson_data = json.loads(valid_gdf.to_json())
    sample_props = geojson_data["features"][0]["properties"] if geojson_data.get("features") else {}
    
    desired_fields = ['Район', 'LST_серед_C', 'Аномалія_dT_C', 'NDVI_серед', 'NDBI_серед']
    desired_aliases = ['Район:', 'Середня LST (°C):', 'Аномалія ΔT (°C):', 'Індекс зелені (NDVI):', 'Індекс забудови (NDBI):']
    
    avail_fields = [f for f in desired_fields if f in sample_props]
    avail_aliases = [a for f, a in zip(desired_fields, desired_aliases) if f in sample_props]

    tooltip_obj = None
    if avail_fields:
        tooltip_obj = folium.GeoJsonTooltip(
            fields=avail_fields,
            aliases=avail_aliases,
            localize=True,
            sticky=True,
            style="background-color: white; color: #333; font-family: sans-serif; font-size: 13px; padding: 10px; border-radius: 5px; box-shadow: 0 2px 6px rgba(0,0,0,0.2);"
        )

    folium.GeoJson(
        geojson_data,
        name="Адміністративні райони м. Харків",
        style_function=lambda feature: {
            'fillColor': '#00000000',
            'color': '#1d3557' if basemap_choice.startswith("OpenStreetMap") else '#ffffff',
            'weight': 2,
            'dashArray': '4, 4'
        },
        highlight_function=lambda feature: {
            'weight': 3,
            'color': '#d90429',
            'fillColor': '#d90429',
            'fillOpacity': 0.12
        },
        tooltip=tooltip_obj
    ).add_to(m)

folium.LayerControl().add_to(m)

map_key = f"map_{meta.get('scene_date', '')}_{meta.get('mode', '')}_{meta.get('vmin', '')}_{meta.get('vmax', '')}_{basemap_choice}_{show_raster}_{raster_opacity}"
st_folium(m, width=None, height=550, returned_objects=[], key=map_key)

if meta and show_raster:
    st.caption(
        f"**Колірна шкала растру:** 🔵 Мінімум **{meta.get('vmin')}°C** (водні об'єкти, лісопарки) ➔ "
        f"🟡 Середні значення ➔ 🔴 Максимум **{meta.get('vmax')}°C** (щільна забудова, промзони)"
    )

st.divider()

# 6. Аналитические графики (Plotly)
st.subheader("📊 Статистичний аналіз по районах міста")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    sorted_df = valid_df.sort_values(by='LST_серед_C', ascending=True)
    fig_bar = px.bar(
        sorted_df,
        x='LST_серед_C',
        y='Район',
        orientation='h',
        color='LST_серед_C',
        color_continuous_scale='RdYlBu_r',
        text='LST_серед_C',
        title="Рейтинг районів за середньою температурою (°C)",
        labels={'LST_серед_C': 'Температура (°C)', 'Район': ''}
    )
    fig_bar.update_traces(texttemplate='%{text:.1f}°C', textposition='outside')
    fig_bar.update_layout(height=450, showlegend=False, coloraxis_showscale=False)
    st.plotly_chart(fig_bar, use_container_width=True)

with chart_col2:
    fig_scatter = px.scatter(
        valid_df,
        x='NDVI_серед',
        y='LST_серед_C',
        size='Площа_км2',
        color='Аномалія_dT_C',
        hover_name='Район',
        color_continuous_scale='Reds',
        title="Вплив озеленення (NDVI) на температуру поверхні",
        labels={
            'NDVI_серед': 'Індекс вегетації (NDVI)',
            'LST_серед_C': 'Середня LST (°C)',
            'Аномалія_dT_C': 'Аномалія ΔT (°C)',
            'Площа_км2': 'Площа (км²)'
        }
    )
    fig_scatter.update_layout(height=450)
    st.plotly_chart(fig_scatter, use_container_width=True)

# 7. Таблица данных и экспорт
st.subheader("📋 Зведена таблиця показників по районах")

display_cols = ['Район', 'Площа_км2', 'LST_серед_C', 'LST_мін_C', 'LST_макс_C', 'Аномалія_dT_C', 'NDVI_серед', 'NDBI_серед']
st.dataframe(
    filtered_df[display_cols].sort_values(by='LST_серед_C', ascending=False),
    use_container_width=True,
    hide_index=True
)

dl_col1, dl_col2, _ = st.columns([1, 1, 2])
with dl_col1:
    csv_data = filtered_df[display_cols].to_csv(index=False).encode('utf-8-sig')
    st.download_button(
        label="📥 Завантажити таблицю (CSV)",
        data=csv_data,
        file_name=f"kharkiv_lst_report_{meta.get('scene_date', 'export')}.csv",
        mime="text/csv"
    )

with dl_col2:
    if os.path.exists("kharkiv_lst.gpkg"):
        with open("kharkiv_lst.gpkg", "rb") as f:
            st.download_button(
                label="🗺️ Завантажити ГІС-пакет (GeoPackage)",
                data=f,
                file_name=f"kharkiv_lst_{meta.get('scene_date', 'export')}.gpkg",
                mime="application/geopackage+sqlite3"
            )
