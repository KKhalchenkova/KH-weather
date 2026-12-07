"""
getMeteo_v2.py — розширений скрипт для завантаження прогнозів погоди
з сервісу open-meteo.com для кількох точок і кількох моделей.

Сервіс: https://open-meteo.com/
Вимоги: Python >= 3.8, openmeteo-requests, pandas, requests-cache, retry-requests

=== МОДЕЛІ, ЩО ПОКРИВАЮТЬ ВСЮ УКРАЇНУ ===

ГЛОБАЛЬНІ (повне покриття):
  ecmwf_ifs                      ECMWF IFS HRES 9 км,   кожні 6 год
  ecmwf_ifs025                   ECMWF IFS 0.25°,        кожні 6 год
  icon_global                    DWD ICON Global 11 км,  кожні 6 год
  gfs_global                     NOAA GFS 0.25°,         кожні 6 год
  gfs013                         NOAA GFS 0.11°,         кожні 6 год
  gem_global                     GEM Canada 15 км,       кожні 12 год
  ukmo_global_deterministic_10km UKMO Global 10 км,      кожні 6 год (+4 год затримка)
  access_global                  BOM Australia 15 км,    кожні 6 год
  cma_grapes_global              CMA GRAPES 15 км,       кожні 6 год
  arpege_world                   Météo-France 25 км,     кожні 6 год
  kma_gdps                       KMA Korea 13 км,        кожні 12 год

РЕГІОНАЛЬНІ (охоплюють Україну):
  icon_eu                        DWD ICON-EU 7 км,       кожні 3 год
  arpege_europe                  Météo-France 11 км,     кожні 6 год
  harmonie_arome_europe          KNMI/DMI 5.5 км,        кожні 3 год

НЕ покривають Україну: ICON-D2, HRRR, AROME France, UKV 2km, MET Nordic.

=== ФОРМАТ ФАЙЛУ СТАНЦІЙ ===
  № lat lon назва   (4 поля — номер ігнорується)
  lat lon назва     (3 поля)
  lat lon           (2 поля — назва = Point_N)
  Рядки з # — коментарі.
"""

import math
import sys
import argparse
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import List, Optional, Tuple

import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry

# ── налаштування за замовчуванням ─────────────────────────────────────────────

LOCATIONS = [
    (50.402, 30.450, "Kyiv"),
    (49.667, 31.000, "Zolotonosha"),
    (50.233, 28.733, "Zhytomyr"),
    (49.233, 28.600, "Vinnytsia"),
    (48.767, 30.233, "Uman"),
    (51.467, 31.250, "Chernihiv"),
]

MODELS = [
    "ecmwf_ifs",
    "icon_global",
    "gfs_global",
    "gem_global",
    "ukmo_global_deterministic_10km",
]

VARIABLES = [
    "temperature_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "pressure_msl",
    "precipitation",        # опади за попередню годину, мм (сніг - у перерахунку на воду)
]

API_URL = "https://api.open-meteo.com/v1/forecast"

# Максимальна кількість точок в одному запиті.
# 264 точки дають URL ~15 КБ, що перевищує ліміт сервера (~8 КБ).
# При 50 точках URL ~3 КБ — безпечний запас.
BATCH_SIZE = 50

MODEL_UPDATE_HOURS = {
    "ecmwf_ifs":                          6,
    "ecmwf_ifs025":                       6,
    "icon_global":                        6,
    "gfs_global":                         6,
    "gfs013":                             6,
    "gem_global":                         12,
    "ukmo_global_deterministic_10km":     6,
    "access_global":                      6,
    "cma_grapes_global":                  6,
    "arpege_world":                       6,
    "kma_gdps":                           12,
    "icon_eu":                            3,
    "arpege_europe":                      6,
    "harmonie_arome_europe":              3,
}

# ── функції ───────────────────────────────────────────────────────────────────

def load_locations_from_file(filepath):
    """
    Завантажує список точок з текстового файлу.
    Підтримує формати:
      № lat lon назва  |  lat lon назва  |  lat lon
    Рядки з # ігноруються.
    """
    path = Path(filepath)
    if not path.exists():
        print("ПОМИЛКА: файл '{}' не знайдено.".format(filepath))
        sys.exit(1)

    locations = []
    with open(str(path), encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            try:
                if len(parts) >= 4:
                    lat, lon, name = float(parts[1]), float(parts[2]), parts[3]
                elif len(parts) == 3:
                    lat, lon, name = float(parts[0]), float(parts[1]), parts[2]
                elif len(parts) == 2:
                    lat, lon = float(parts[0]), float(parts[1])
                    name = "Point_{}".format(lineno)
                else:
                    print("  Рядок {} пропущено (недостатньо полів): {}".format(lineno, line))
                    continue
                locations.append((lat, lon, name))
            except ValueError:
                print("  Рядок {} пропущено (помилка парсингу): {}".format(lineno, line))

    if not locations:
        print("ПОМИЛКА: у файлі '{}' не знайдено жодної точки.".format(filepath))
        sys.exit(1)

    print("Завантажено {} точок з файлу: {}".format(len(locations), filepath))
    return locations


def latest_common_run(models, reference_utc=None):
    """
    Знаходить останній час запуску, спільний для всіх вказаних моделей.
    """
    if reference_utc is None:
        reference_utc = datetime.now(timezone.utc)

    steps = [MODEL_UPDATE_HOURS.get(m, 6) for m in models]
    lcm_step = steps[0]
    for s in steps[1:]:
        lcm_step = lcm_step * s // math.gcd(lcm_step, s)

    total_hours = reference_utc.hour + reference_utc.minute / 60
    common_run_hour = int(total_hours // lcm_step) * lcm_step
    run_dt = reference_utc.replace(
        hour=common_run_hour % 24, minute=0, second=0, microsecond=0
    )
    if common_run_hour >= 24:
        run_dt += timedelta(days=common_run_hour // 24)
    return run_dt


def parse_model_run(run_str):
    """Парсить рядок 'YYYYMMDD_HH' -> datetime UTC."""
    try:
        dt = datetime.strptime(run_str, "%Y%m%d_%H")
        return dt.replace(tzinfo=timezone.utc)
    except ValueError:
        print("ПОМИЛКА: неправильний формат '{}'. Очікується YYYYMMDD_HH".format(run_str))
        sys.exit(1)


def fetch_forecast(locations, models, variables, start_dt,
                   forecast_hours=240, no_elevation_correction=True):
    """
    Завантажує прогноз і повертає єдиний DataFrame.
    Всі моделі починаються з однієї дати/години (start_dt).
    Великий список точок автоматично розбивається на батчі по BATCH_SIZE.
    """
    cache_session = requests_cache.CachedSession(".cache", expire_after=1800)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    start_date_str = start_dt.strftime("%Y-%m-%d")
    end_dt = start_dt + timedelta(hours=forecast_hours)
    # API працює по цілих датах — округляємо вгору, щоб гарантовано отримати
    # всі потрібні години (наприклад, старт о 12:00 + 240 год = наступний день до 12:00,
    # тому end_date має бути на день пізніше)
    if end_dt.hour > 0 or end_dt.minute > 0:
        end_dt = end_dt + timedelta(days=1)
    end_date_str = end_dt.strftime("%Y-%m-%d")

    # Розбиваємо точки на батчі
    batches = [locations[i:i + BATCH_SIZE] for i in range(0, len(locations), BATCH_SIZE)]
    n_batches = len(batches)

    all_dfs = []

    for model in models:
        print("\n" + "=" * 60)
        print("  Модель: {}".format(model))
        print("  Запит: {} -> {} | точок: {} | батчів: {}".format(
            start_date_str, end_date_str, len(locations), n_batches))
        print("=" * 60)

        model_dfs = []

        for batch_idx, batch in enumerate(batches):
            lats  = [loc[0] for loc in batch]
            lons  = [loc[1] for loc in batch]
            names = [loc[2] for loc in batch]

            params = {
                "latitude": lats,
                "longitude": lons,
                "hourly": variables,
                "models": model,
                "start_date": start_date_str,
                "end_date": end_date_str,
                "wind_speed_unit": "ms",
                "cell_selection": "nearest",
            }

            if no_elevation_correction:
                params["elevation"] = ["nan"] * len(lats)

            try:
                responses = openmeteo.weather_api(API_URL, params=params)
            except Exception as e:
                print("  [батч {}/{}] Помилка: {}".format(batch_idx + 1, n_batches, e))
                continue

            for i, response in enumerate(responses):
                loc_lat  = response.Latitude()
                loc_lon  = response.Longitude()
                loc_name = names[i]

                hourly = response.Hourly()

                time_index = pd.date_range(
                    start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
                    end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
                    freq=pd.Timedelta(seconds=hourly.Interval()),
                    inclusive="left",
                )

                df = pd.DataFrame({"date": time_index})
                for j, var in enumerate(variables):
                    df[var] = hourly.Variables(j).ValuesAsNumpy()

                df = df[df["date"] >= pd.Timestamp(start_dt)].copy()
                # Обрізаємо зверху до точної кількості годин
                end_ts = pd.Timestamp(start_dt) + pd.Timedelta(hours=forecast_hours)
                df = df[df["date"] < end_ts].copy()

                df["forecast_hour"] = (
                    (df["date"] - pd.Timestamp(start_dt)).dt.total_seconds() / 3600
                ).astype(int)

                df.insert(0, "model", model)
                df.insert(1, "location_name", loc_name)
                df.insert(2, "latitude", round(loc_lat, 4))
                df.insert(3, "longitude", round(loc_lon, 4))

                model_dfs.append(df)

            print("  [батч {}/{}] OK — {} точок".format(
                batch_idx + 1, n_batches, len(responses)))

        if model_dfs:
            all_dfs.extend(model_dfs)
        else:
            print("  Жодних даних для моделі {}".format(model))

    if not all_dfs:
        print("\nЖодних даних не отримано!")
        return pd.DataFrame()

    result = pd.concat(all_dfs, ignore_index=True)
    col_order = (
        ["model", "location_name", "latitude", "longitude", "date", "forecast_hour"]
        + variables
    )
    return result[col_order]


# ── головна функція ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Завантаження прогнозів погоди з open-meteo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Приклади:
  python getMeteo_v2.py
  python getMeteo_v2.py --stations stations2.dat
  python getMeteo_v2.py --stations stations2.dat --run 20260430_00 --days 7
  python getMeteo_v2.py --models ecmwf_ifs icon_global --output result.csv
        """,
    )
    parser.add_argument("--stations", type=str, default=None,
        help="Файл зі списком точок ([N] lat lon назва). За замовч. - вбудований список.")
    parser.add_argument("--run", type=str, default=None,
        help="Час запуску YYYYMMDD_HH (UTC). За замовч. - автоматично.")
    parser.add_argument("--hours", type=int, default=240,
        help="Кількість годин прогнозу (за замовч. 240).")
    parser.add_argument("--models", nargs="+", default=MODELS,
        help="Моделі через пробіл. За замовч.: " + " ".join(MODELS))
    parser.add_argument("--output", type=str, default=None,
        help="Вихідний CSV файл. За замовч.: forecast_YYYYMMDD_HH.csv")
    parser.add_argument("--with-elevation", action="store_true", default=False,
        help="Увімкнути корекцію по висоті (за замовч. ВИМКНЕНО).")

    args = parser.parse_args()

    locations = load_locations_from_file(args.stations) if args.stations else LOCATIONS

    if args.run:
        start_dt = parse_model_run(args.run)
        print("\nВказаний час запуску: {}".format(start_dt.strftime("%Y-%m-%d %H:%M UTC")))
    else:
        start_dt = latest_common_run(args.models)
        print("\nАвтоматичний спільний час запуску: {}".format(
            start_dt.strftime("%Y-%m-%d %H:%M UTC")))

    no_elev = not args.with_elevation
    print("Корекція по висоті: {}".format(
        "УВІМКНЕНА" if args.with_elevation else "ВИМКНЕНА (elevation=nan)"))
    print("Моделі: {}".format(", ".join(args.models)))
    print("Точок: {}".format(len(locations)))
    print("Годин прогнозу: {}".format(args.hours))

    df = fetch_forecast(
        locations=locations,
        models=args.models,
        variables=VARIABLES,
        start_dt=start_dt,
        forecast_hours=args.hours,
        no_elevation_correction=no_elev,
    )

    if df.empty:
        print("\nДані відсутні. Перевірте параметри і спробуйте ще раз.")
        sys.exit(1)

    run_tag = start_dt.strftime("%Y%m%d_%H")
    output_path = args.output or "forecast_{}.csv".format(run_tag)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print("\nЗбережено: {}".format(output_path))
    print("Рядків: {:,}  |  Колонок: {}".format(len(df), len(df.columns)))

    print("\n-- Зведення по моделях --")
    summary = (
        df.groupby(["model", "location_name"])["forecast_hour"]
        .agg(["count", "min", "max"])
        .rename(columns={"count": "годин", "min": "від_год", "max": "до_год"})
    )
    print(summary.to_string())

    print("\n-- Перші 5 рядків --")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()