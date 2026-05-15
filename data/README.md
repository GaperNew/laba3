# Данные

В папку `data/raw` нужно положить parquet-файлы вида:

```text
{Город}_2019-01-01_2019-12-31.parquet
...
{Город}_2025-01-01_2025-12-31.parquet
```

Ожидаемые города: Москва, Сочи, Благовещенск, Находка, Геленджик, Санкт-Петербург.

Ожидаемые колонки:

- `temperature_2m`
- `relative_humidity_2m`
- `precipitation`
- `rain`
- `snowfall`
- `weathercode`
- `wind_speed_10m`
- `surface_pressure`

Индекс или колонка времени должны называться `time`.
