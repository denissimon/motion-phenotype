# Data Inspection Guide

## Browsing Parquet files visually (DuckDB + DBeaver)

To inspect the exported `.parquet` files visually in **DBeaver**:

1. Install DBeaver (Community Edition) and open *Database → New Database Connection*.
2. Search for **DuckDB** and select it (DBeaver will automatically prompt to download the DuckDB JDBC driver on first use).
3. Leave the database path blank for an in-memory session (or point to a local `.duckdb` file) and click *Finish*.
4. Open a *SQL Editor*, register the Parquet files as views, and run queries. Note that `windows_long` contains **2,065,600** rows (`10,328 windows × 200 steps`, roughly `2x` the `1,098,208` raw rows in `clean.parquet` due to 50% window overlap), while `windows_nested` and `windows_index` each contain **10,328** rows (one row per window):

```sql
-- 1. Register all the Parquet files as views
CREATE OR REPLACE VIEW clean_data     AS SELECT * FROM read_parquet('/path-to-repo/data/processed/clean.parquet');
CREATE OR REPLACE VIEW windows_long   AS SELECT * FROM read_parquet('/path-to-repo/data/processed/windows_long.parquet');
CREATE OR REPLACE VIEW windows_nested AS SELECT * FROM read_parquet('/path-to-repo/data/processed/windows_nested.parquet');
CREATE OR REPLACE VIEW windows_index  AS SELECT * FROM read_parquet('/path-to-repo/data/processed/windows_index.parquet');

-- 2. Verify row counts across all four views at once
SELECT 'windows_long'   AS table_name, COUNT(*) AS rows, 2065600 AS expected FROM windows_long   UNION ALL
SELECT 'windows_nested' AS table_name, COUNT(*) AS rows,   10328 AS expected FROM windows_nested UNION ALL
SELECT 'windows_index'  AS table_name, COUNT(*) AS rows,   10328 AS expected FROM windows_index  UNION ALL
SELECT 'clean_data'     AS table_name, COUNT(*) AS rows, 1098208 AS expected FROM clean_data;
```

<p align="center">
  <img src="assets/duckdb_query_result.png" alt="DuckDB query result" />
  <br />
  <em>DuckDB query result: row counts across all four Parquet views</em>
</p>

```sql
-- 3. Inspect a single 200-step window
SELECT *
FROM windows_long
WHERE "window" = 1
ORDER BY time_step;
```

### Visual preview of Parquet Views in DBeaver

<p align="center">
  <img src="assets/dbeaver_clean_data.png" alt="clean_data view in DBeaver" width="85%" />
  <br />
  <em>clean_data view in DBeaver</em>
</p>

<p align="center">
  <img src="assets/dbeaver_windows_index.png" alt="windows_index view in DBeaver" width="85%" />
  <br />
  <em>windows_index view in DBeaver</em>
</p>

<p align="center">
  <img src="assets/dbeaver_windows_long.png" alt="windows_long view in DBeaver" width="85%" />
  <br />
  <em>windows_long view in DBeaver</em>
</p>

<p align="center">
  <img src="assets/dbeaver_windows_nested.png" alt="windows_nested view in DBeaver" width="85%" />
  <br />
  <em>windows_nested view in DBeaver</em>
</p>

## Query directly from terminal using the DuckDB CLI or Python

To inspect the exported `.parquet` files using SQL via **DuckDB** (CLI or Python):

```bash
duckdb -c "SELECT COUNT(*) FROM read_parquet('data/processed/windows_long.parquet');"
```

```bash
python -c "import duckdb; duckdb.sql(\"DESCRIBE SELECT * FROM 'data/processed/clean.parquet'\").show()"

python -c "import duckdb; duckdb.sql(\"SELECT count(*) FROM 'data/processed/clean.parquet'\").show()"

python -c "import duckdb; duckdb.sql(\"SELECT * FROM 'data/processed/clean.parquet' LIMIT 10\").show()"
```

In interactive Python session:

```bash
python
```

```python
import duckdb
duckdb.sql("SELECT * FROM 'data/processed/clean.parquet' LIMIT 10").show()
```
