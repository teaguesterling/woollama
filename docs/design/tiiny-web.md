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

## One card per physical device

The router can list one device twice, for example a chat entry and an embedding entry with the
same `management_url`. The page shows one card per device. Entries are grouped by management
address (case and a trailing `/` ignored). The device is named by its shortest entry name
(ties: alphabetical). `served_as` lists every entry name, and the card shows them as tags.
Counts are the device's own, read once, never summed. The grouping reads the first entry's key.
`/tiiny/api/devices/{name}/models` accepts every entry name, not only the device's name.

## Keys

The key comes from `api_key_env`, through `Inferencer::auth_headers()`, the same call the
chat path uses. The server adds the header. No endpoint returns a key, a header or the env
var's value. Errors name the env var, never its value.

## Endpoints (all GET)

| Path | Returns |
|---|---|
| `/tiiny/` | The page (one HTML file, embedded in the binary; no CDN) |
| `/tiiny/api/devices` | `{devices:[{name, management_url, served_as, ok, error?, npu_used?, loaded_count?, loading_count?, installed_count?, update_count?}]}`. One short call per device, in parallel |
| `/tiiny/api/devices/{name}/models` | `{name, models:[...], error?}` |
| `/tiiny/api/devices/{name}/fit?model=ID` | Fit check, a read of the device's `unload_candidate`: `{name, model, unload_required, npu_required, npu_available, evicts, error?}`. `evicts` is set only when `unload_required` is true. A device that cannot answer gives `error` and `null` fields, never a guessed fit. `model` must be a model id (letters, digits, `._-/`) |

### Mobile v1 fields on `/tiiny/api/devices`

Each device also carries `note`, `disk`, `week_tokens` and `license`. All four are `null` when unknown.

- `note`: the `note` key of the inferencer entry (any entry of the device). Display only.
- `disk`: `{total_bytes, used_bytes, remaining_bytes}` from `GET /api/v1/sys/storage`.
- `week_tokens`: `{requests, prompt, completion}`, summed over `GET /api/v1/statistics/week_usage` for the last 7 days (UTC).
- `license`: only when the entry sets `license`. `{name, state: "held"|"free"|"unknown"}`. There is no job id or job name: the page is readable by the whole LAN. The router does not run Slurm tools (its container has none). It reads `slurm-licenses.json` in the config dir, which a host timer writes atomically: `{"written_at": <unix s>, "licenses": {"<name>": {"total": n, "used": n}}}`. `used >= total` is `held`, `used < total` is `free`. The file older than 120 s, a missing, unreadable or malformed file, or a license it does not list is `unknown`. The page never takes a license and never writes to Slurm. See `docs/configuration.md`.

### Reverse proxy

The fit check `/tiiny/api/devices/{name}/fit` is a route of its own, with a query. A reverse proxy in front of the router (Caddy) must have it in the matcher for `/tiiny/*`, or the page's fit button gets a 404 or the front page. The matcher change lives in the homelab repo, not here.

A model row: `id`, `name`, `type`, `npu_usage`, `version`, `source`, `installed`, `loaded`,
`loading`, `update_available`. `installed:false` rows come from the catalog.
`loaded` means the instance `status` is `running`; `loading` is a separate flag. `update_available` is
the row's `need_update` bool; it is `null` (and `update_count` is `null`, the page says "unknown") when a
row has no such bool. Absence is never shown as 0. There is no alias field on the device.
Device calls used: `GET /api/v1/models/` (installed), `/models/running` (`instances.running[]`
carries `npu_usage` and `status`), `/models/online_models` (catalog). Each has a 5 s timeout.
A failed catalog call does not hide the installed list: it sets `catalog_error`.
A device that is offline gives `ok:false` and an `error` for that device only.

Shapes come from the references, not guesses: `/models/` rows from homelab `tiiny/tests/fixtures/models.json`
(integer `version`, `need_update`), `/running` from tinyOSWeb `types.go:RunningInstance`. The catalog row
shape has no recorded sample; it is read with the installed-row fields. Unknown shapes show as missing columns.

## Layout

The page follows the layout and colours of the TiinyOS desktop app (1.0.2 renderer). It has a sidebar
on a wide screen and a bottom tab bar under 720 px. The views are `#dash`, `#models`, `#store` and `#add`.
It shows only what the API above returns, so there is no Chat, Vault or Agent Store.
