#!/bin/sh
# Render the Alertmanager config from env at start. Never prints the token.
set -eu
DIR=/run/secrets-rendered
if [ -z "${SLACK_BOT_TOKEN:-}" ]; then echo "WARN: SLACK_BOT_TOKEN is empty; Slack delivery will fail." >&2; fi
if [ -z "${SLACK_CHANNEL:-}" ]; then echo "WARN: SLACK_CHANNEL is empty; set it (e.g. #nvda-alerts) and invite the bot to that channel." >&2; fi
umask 077
printf '%s' "${SLACK_BOT_TOKEN:-unset}" > "$DIR/slack_token"
sed "s|__CHANNEL__|${SLACK_CHANNEL:-unset}|" /etc/alertmanager/alertmanager.tmpl.yml > "$DIR/alertmanager.yml"
exec /bin/alertmanager --config.file="$DIR/alertmanager.yml" --storage.path=/alertmanager "$@"
