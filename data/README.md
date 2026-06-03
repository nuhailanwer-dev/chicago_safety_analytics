# data/

| Subdir | Contents | Tracked? |
|---|---|---|
| `raw/` | Untouched CSV/GeoJSON pulled from Socrata (§2). | No |
| `staging/` | Parquet/GeoPackage between ETL phases (§3.1). | No |
| `outputs/figures/` | 300dpi PNGs `VIZ_01..VIZ_10` (§6). | No |
| `outputs/models/` | Pickled sklearn estimators + metrics JSON (§5). | No |
| `outputs/reports/` | `insights.md`, `insights.json`, `recommendations.md` (§7). | No |

Every subdirectory is gitignored except for the `.gitkeep` markers.
