# Offline archive of the raw dataset

`WISDM_ar_v1.1_raw.txt.gz` - a gzip-compressed, byte-for-byte copy of the raw WISDM v1.1 accelerometer file used by this project, kept so the pipeline stays reproducible even if every online mirror disappears.

| | |
|---|---|
| Dataset | WISDM Activity Recognition v1.1, WISDM Lab, Fordham University |
| Origin | https://www.cis.fordham.edu/wisdm/dataset.php |
| Citation | Kwapisz, Weiss & Moore (2010), *Activity Recognition using Cell Phone Accelerometers*, SIGKDD Explorations 12(2) |
| Uncompressed size | 50,326,282 bytes |
| **md5 of the uncompressed file** | `6804c402a6629887b3ec353bb45acc44` |
| License note | Distributed by the WISDM Lab for research use; redistributed here unchanged, as an offline fallback only |

## Producing / verifying the archive

```bash
# deterministic archive (-n drops the timestamp, so the .gz is byte-identical on regeneration)
gzip -9 -n -c data/raw/WISDM_ar_v1.1_raw.txt > archive/WISDM_ar_v1.1_raw.txt.gz

# verification: decompress and compare with the pinned checksum
gzip -dc archive/WISDM_ar_v1.1_raw.txt.gz | md5sum      # -> 6804c402a6629887b3ec353bb45acc44
```

## How the pipeline uses it

`src/etl.py` always tries the online mirrors first. This archive is the last-resort fallback for when every mirror fails: the ETL decompresses it into `data/raw/` and runs the md5 check, so an offline run is verified.
