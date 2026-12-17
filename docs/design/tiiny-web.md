# Tiiny web UI, v1 (read-only)

A phone-friendly page, served by `woollamad`, that lists each Tiiny device and its models.
v1 reads. It never loads, unloads, updates, downloads, imports or deletes.

## Devices: no new config

A device is an inferencer that already declares `management_url` with the built-in `device`
protocol (`management_protocol` unset or `"device"`). Pooling already uses these entries.
The page lists them. To add a device, add an inferencer; the page shows this snippet:

```toml
[inferencers.mydevice]
base_url = "http://HOST_OR_IP:8800/v1"
management_url = "http://HOST_OR_IP:8800"
api_key_env = "MYDEVICE_KEY"      # NAME of an env var; the key is never in the file
```

Why no runtime add-device form: the config is read at start. Writing it from a web page
needs a config writer and a reload. That is v2 work, if wanted.

## Keys

The key comes from `api_key_env`, through `Inferencer::auth_headers()`, the same call the
chat path uses. The server adds the header. No endpoint returns a key, a header or the env
var's value. Errors name the env var, never its value.

## Endpoints (all GET)

| Path | Returns |
|---|---|
| `/tiiny/` | The page (one HTML file, embedded in the binary; no CDN) |
| `/tiiny/api/devices` | `{devices:[{name, management_url, ok, error?, npu_used?, loaded_count?, installed_count?}]}`. One short call per device, in parallel |
| `/tiiny/api/devices/{name}/models` | `{name, models:[...], error?}` |

A model row: `id`, `name`, `type`, `npu_usage`, `version`, `source`, `installed`, `loaded`,
`alias`, `update_available`. `installed:false` rows come from the catalog.
Device calls used: `GET /api/v1/models/` (installed), `/models/running` (loaded; `instances.running[]`
carries `npu_usage`), `/models/online_models` (catalog). Each has a 5 s timeout.
A failed catalog call does not hide the installed list: it sets `catalog_error`.
A device that is offline gives `ok:false` and an `error` for that device only.

Shape caveat: field names are read tolerantly (`model_id`/`fullname`/`id`, `npu_usage`, `update_available`).
The recorded survey is CLI tables, not API JSON. Unknown shapes show as missing columns, not as errors.

## Page

Device cards (name, NPU used, counts, error), then a model table per device with filter chips:
installed, loaded, updates, catalog. Works at 390 px; light and dark through `prefers-color-scheme`.

## v2

Load, unload, update, download (with progress), delete; add-device with a config writer;
Awareness of the one-holder device licence that Slurm jobs take (a unit wedges under concurrent load).

## Access

`/tiiny/*` sits behind the existing surface gate (loopback only, or `WOOLLAMA_TOKEN`).
With a token set, a phone browser cannot send the bearer header, so the page does not load.
v1 is for a loopback or reverse-proxy setup. Browser-side auth is open for v2.
