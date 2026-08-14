"""Contexto climatico real via Open-Meteo Archive API.

Serve aos dois datasets: no sintetico, o clima das cidades dos restaurantes coletados;
no Yelp, o da cidade do negocio na data da review. A hipotese "clima melhora
recomendacao" fica assim testada contra clima que existiu de fato.

API sem chave, gratuita para uso nao-comercial, historico desde 1940 (ERA5).
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential

from foodrec.config import load_config
from foodrec.paths import RAW_WEATHER, ensure_dirs

log = logging.getLogger(__name__)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Codigos WMO de precipitacao, redundantes com o acumulado em mm porque garoa fina
# registra 0.0 mm e ainda assim muda o comportamento.
WMO_PRECIPITATION_CODES = frozenset(
    list(range(51, 68)) + list(range(71, 78)) + list(range(80, 87)) + [95, 96, 99]
)


@dataclass(frozen=True)
class WeatherSpec:
    """Uma consulta climatica: um ponto no espaco e um intervalo no tempo."""

    lat: float
    lon: float
    start_date: str
    end_date: str

    @property
    def cache_key(self) -> str:
        # 2 casas decimais ~ 1 km: restaurantes mais proximos que isso compartilham clima.
        return f"{self.lat:.2f}_{self.lon:.2f}_{self.start_date}_{self.end_date}"


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=2, min=2, max=30))
def _fetch(spec: WeatherSpec, hourly: list[str], timeout: float) -> dict:
    params = {
        "latitude": spec.lat,
        "longitude": spec.lon,
        "start_date": spec.start_date,
        "end_date": spec.end_date,
        "hourly": ",".join(hourly),
        "timezone": "auto",
    }
    resp = httpx.get(ARCHIVE_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def fetch_hourly(
    spec: WeatherSpec,
    hourly: list[str] | None = None,
    cache_dir: Path = RAW_WEATHER,
    timeout: float = 30.0,
) -> pd.DataFrame:
    """Serie horaria para um ponto, com cache em parquet.

    O cache e o que torna o pipeline re-executavel sem martelar a API: uma vez baixado,
    `make synth` e `make train-*` nunca mais tocam a rede.
    """
    hourly = hourly or ["temperature_2m", "precipitation", "weather_code"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{spec.cache_key}.parquet"

    if cache_path.exists():
        return pd.read_parquet(cache_path)

    log.info("Open-Meteo: baixando %s", spec.cache_key)
    payload = _fetch(spec, hourly, timeout)

    block = payload["hourly"]
    df = pd.DataFrame({"ts": pd.to_datetime(block["time"])})
    for var in hourly:
        df[var] = block.get(var)

    df.to_parquet(cache_path, index=False)
    return df


def derive_features(
    df: pd.DataFrame,
    temp_buckets: dict[str, float],
    rain_threshold_mm: float = 0.2,
) -> pd.DataFrame:
    """Converte a serie bruta nas features categoricas consumidas pelo modelo.

    O modelo recebe buckets, nao graus Celsius: a preferencia por cerveja nao e linear na
    temperatura, e discretizar deixa a torre de query aprender o degrau sem precisar
    gastar capacidade modelando a nao-linearidade.
    """
    out = df.copy()

    frio_max = temp_buckets["frio"]
    ameno_max = temp_buckets["ameno"]
    temp = out["temperature_2m"].to_numpy(dtype=float)

    out["temp_bucket"] = np.select(
        [temp < frio_max, temp < ameno_max],
        ["frio", "ameno"],
        default="quente",
    )

    precip = out.get("precipitation", pd.Series(0.0, index=out.index)).fillna(0.0)
    codes = out.get("weather_code", pd.Series(0, index=out.index)).fillna(0).astype(int)
    out["is_raining"] = (precip >= rain_threshold_mm) | codes.isin(WMO_PRECIPITATION_CODES)

    return out


def build_context_table(
    points: list[tuple[str, float, float]],
    start_date: str,
    end_date: str,
    temp_buckets: dict[str, float],
    rain_threshold_mm: float = 0.2,
    hourly: list[str] | None = None,
) -> pd.DataFrame:
    """Tabela de lookup `(city, ts) -> features climaticas` para todas as cidades.

    `points` e uma lista de (nome_cidade, lat, lon).
    """
    frames = []
    for city, lat, lon in points:
        spec = WeatherSpec(lat=lat, lon=lon, start_date=start_date, end_date=end_date)
        raw = fetch_hourly(spec, hourly=hourly)
        feats = derive_features(raw, temp_buckets, rain_threshold_mm)
        feats.insert(0, "city", city)
        frames.append(feats)

    table = pd.concat(frames, ignore_index=True)
    return table[["city", "ts", "temperature_2m", "temp_bucket", "is_raining"]]


def points_from_catalog(restaurants: pd.DataFrame, min_restaurants: int = 1) -> list[tuple[str, float, float]]:
    """Pontos de consulta derivados do catalogo: uma cidade, um centroide.

    Preferido a uma lista fixa de cidades no config, porque o clima precisa corresponder
    aos restaurantes que de fato entraram no catalogo -- qualquer que tenha sido a fonte.
    Usa a mediana das coordenadas da cidade: robusta a um endereco mal geocodificado, que
    e comum em dumps publicos e arrastaria a media para o meio do oceano.
    """
    grouped = restaurants.groupby("city").agg(
        lat=("lat", "median"), lon=("lon", "median"), n=("restaurant_id", "size")
    )
    grouped = grouped[grouped["n"] >= min_restaurants]
    # Coordenadas invalidas (0,0 ou NaN) nao viram requisicao.
    grouped = grouped[grouped["lat"].between(-90, 90) & grouped["lon"].between(-180, 180)]
    grouped = grouped[~((grouped["lat"] == 0) & (grouped["lon"] == 0))]
    return [(city, row.lat, row.lon) for city, row in grouped.iterrows()]


def points_from_yelp(cities: list[str]) -> list[tuple[str, float, float]]:
    """Centroides das cidades do Yelp, direto do dump bruto.

    A coleta de clima precisa acontecer antes de `yelp-data` -- as interacoes so podem ser
    construidas quando ha clima para juntar a elas. Por isso os pontos saem do dump bruto,
    e nao de um parquet processado que ainda nao existe.
    """
    from foodrec.data.yelp import load_businesses

    biz = load_businesses(cities=tuple(cities))
    # `points_from_catalog` espera o contrato do catalogo: city / lat / lon / restaurant_id.
    renamed = biz.rename(
        columns={"latitude": "lat", "longitude": "lon", "business_id": "restaurant_id"}
    )
    return points_from_catalog(renamed)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Baixa historico climatico das cidades do catalogo")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--points-from",
        default="catalog",
        choices=["catalog", "yelp"],
        help="origem das coordenadas: catalogo de cardapios ou dump do Yelp",
    )
    parser.add_argument("--out", default=None, help="parquet de saida (default: weather.parquet)")
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config(args.config)
    w = cfg["weather"]

    from foodrec.paths import PROCESSED

    if args.points_from == "yelp":
        points = points_from_yelp(cfg["target"]["cities"])
        log.info("Clima para %d cidades do Yelp", len(points))
    else:
        # O catalogo manda. So cai para a lista do config se ele ainda nao foi construido.
        catalog = PROCESSED / "restaurants.parquet"
        if catalog.exists():
            points = points_from_catalog(pd.read_parquet(catalog))
            log.info("Clima para %d cidades do catalogo", len(points))
        else:
            points = [(c["name"], c["lat"], c["lon"]) for c in cfg["target"]["cities"]]
            log.warning("restaurants.parquet ausente; usando as cidades do config (%d)", len(points))

    if not points:
        raise SystemExit(
            "Nenhuma coordenada valida para consultar. Verifique `target.cities` no config "
            "-- os nomes precisam bater exatamente com o campo `city` da fonte."
        )

    table = build_context_table(
        points=points,
        start_date=w["start_date"],
        end_date=w["end_date"],
        temp_buckets=w["temp_buckets"],
        rain_threshold_mm=w["rain_threshold_mm"],
        hourly=w["hourly"],
    )

    out = Path(args.out) if args.out else PROCESSED / "weather.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    log.info("Clima: %d linhas-hora, %d cidades -> %s", len(table), table.city.nunique(), out)
    log.info("Distribuicao de temp_bucket:\n%s", table.temp_bucket.value_counts(normalize=True))
    log.info("Fracao de horas com chuva: %.3f", table.is_raining.mean())


if __name__ == "__main__":
    main()
