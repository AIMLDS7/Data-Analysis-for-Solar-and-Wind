# Solar & Wind Climate Analytics

An interactive dashboard for exploring solar and wind climate data, renewable-energy resources, and forecasts.

**[Open the live Streamlit dashboard](https://data-analysis-for-solar-and-wind.streamlit.app/)**

## Dashboard features

- Bundled NASA POWER datasets for Berlin and Honolulu
- Direct monthly NASA POWER fetches for 13 preset cities or custom coordinates
- Data quality checks, trend and anomaly analysis, and city comparisons
- Wind, solar, and hybrid resource calculations, including turbine and LCOE tools
- Forecasting and downloadable analysis results
- CSV and XLSX uploads for compatible NASA POWER and Downloader exports

## Run locally

Requires Python 3.10 or later.

```bash
git clone https://github.com/AIMLDS7/Data-Analysis-for-Solar-and-Wind.git
cd Data-Analysis-for-Solar-and-Wind
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS or Linux
source .venv/bin/activate
```

Install the dashboard and development tools, then start Streamlit:

```bash
python -m pip install -e ".[app,dev]"
streamlit run app.py
```

The optional statsmodels forecasting backend can be installed with `python -m pip install -e ".[stats]"`.

## Fetch data from NASA POWER

In the sidebar, choose a preset under **NASA POWER location**, or select **Custom coordinates** and enter latitude and longitude. Custom sites are labeled from their coordinates. Choose a year range and select **Fetch and add city**; the result becomes available in the dashboard's city selector and analysis tabs.

The dashboard requests monthly temperature at 2 m, wind at 50 m, maximum wind at 50 m, and surface solar irradiance. No API key is needed. NASA POWER reports the nearest grid cell to the supplied coordinates. Meteorology is available from 1981 and solar data from 1984, so the year range starts at 1984 by default. Fetched data is kept in the current app session.

See the [NASA POWER monthly API documentation](https://power.larc.nasa.gov/docs/services/api/temporal/monthly/).

## Command line

After installation, run `solar-wind --help` to see the available commands. For example:

```bash
solar-wind analyze --csv Berlin_Germany.csv --city "Berlin, Germany" --output-dir outputs/berlin
```

## Project files

- `app.py` — Streamlit dashboard
- `solar_wind/` — data loading, cleaning, analysis, resource models, forecasting, and reporting
- `Berlin_Germany.csv`, `Honolulu_USA.csv` — bundled example datasets
- `tests/` — automated tests
- `docs/METHODOLOGY.md` — methods, assumptions, and limitations
- `evals/` — evaluation runner and latest scorecards

## Checks

```bash
ruff check .
MPLBACKEND=Agg pytest --cov=solar_wind --cov-report=term-missing
python evals/run_evals.py
```

GitHub Actions runs lint, tests, and the evaluation gate on Python 3.11 and 3.12.

## Deployment

The public dashboard uses the `main` branch and `app.py` on Streamlit Community Cloud. Pushes to `main` trigger an app rebuild.

## License

MIT. See [LICENSE](LICENSE).
