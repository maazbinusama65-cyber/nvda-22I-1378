# Alertmanager -> Slack delivery evidence (Phase 6)

Redacted: no tokens, no channel name. Credentials were read at runtime from the git-ignored `.env`; the bot token is
written by `monitoring/alertmanager/entrypoint.sh` to a tmpfs file (59 bytes, never printed) and referenced from the
Alertmanager config via `credentials_file`. The channel is `SLACK_CHANNEL` from `.env` (`<channel>` below).

## Setup
- Receiver: `slack_configs` with `api_url: https://slack.com/api/chat.postMessage`, `channel: <channel>`,
  `http_config.authorization: Bearer <credentials_file: ***>`, `send_resolved: true`.
- Trigger: the dev metrics stub (`monitoring/dev/stub_exporter.py`, via `compose.stub.yaml`) was substituted for the
  app to force `nvda_drift_detected` to 1. Prometheus scraped it from `app:8000/metrics` exactly as it scrapes the app.
- Rule: `NvdaDriftDetected` = `nvda_drift_detected == 1` for 30s.

## Timeline (UTC, 2026-12-05)
| Time | Event |
|---|---|
| 07:56:39 | `POST /set?drift=1` on the stub: `nvda_drift_detected` becomes 1 |
| 07:57:14 | Alertmanager `/api/v2/alerts`: `NvdaDriftDetected` startsAt, state `active`, receiver `slack` |
| ~07:57:19 | Alertmanager sends the firing notification (see counters) |
| 07:57:48 | `POST /set?drift=0`: alert resolves |
| after | second notification (`resolved`) sent |

## Alertmanager API excerpt (`GET :9093/api/v2/alerts`, while firing)
```json
{"labels":{"alertname":"NvdaDriftDetected","instance":"app:8000","job":"nvda-app","severity":"warning"},
 "annotations":{"summary":"NVDA drift detected","description":"nvda_drift_detected has been 1 for 30s; a retrain should be running or gated."},
 "startsAt":"2026-12-05T07:57:14.169Z","receivers":[{"name":"slack"}],
 "status":{"state":"active","inhibitedBy":[],"silencedBy":[]}}
```

## Delivery counters (`GET :9093/metrics`)
After firing:
```
alertmanager_notifications_total{integration="slack"} 1
alertmanager_notification_requests_total{integration="slack"} 1
alertmanager_notification_requests_failed_total{integration="slack"} 0
alertmanager_notifications_failed_total{integration="slack",reason="*"} 0   (all reasons)
```
After resolving:
```
alertmanager_notifications_total{integration="slack"} 2
failed (sum over all reasons) = 0
```
Alertmanager 0.28 parses the `chat.postMessage` response and counts `ok:false` (e.g. `not_in_channel`,
`channel_not_found`, `invalid_auth`) as a failed notification, so zero failures with two sent means Slack answered
`ok:true` both times. Slack's own response body is not retained by Alertmanager, and the bot token has no
history-read scope, so the message could not be read back via API; confirm visually in the channel.

## Reproduce
```
docker compose -f compose.yaml -f compose.stub.yaml up -d app
curl -X POST "localhost:8000/set?drift=1"     # wait ~45s for the message
curl -X POST "localhost:8000/set?drift=0"     # resolved message
docker compose up -d app                       # back to the real app
```
