#!/bin/sh
set -eu

case "${BACKEND_API_KEY:-}" in
    ""|*[!0-9a-f]*)
        echo "BACKEND_API_KEY must be 64 lowercase hexadecimal characters" >&2
        exit 1
        ;;
esac
if [ "${#BACKEND_API_KEY}" -ne 64 ]; then
    echo "BACKEND_API_KEY must be 64 lowercase hexadecimal characters" >&2
    exit 1
fi

case "${BACKEND_HOST:-}" in
    *[!a-z0-9.-]*|""|*[!a-z0-9].fly.dev|.*)
        echo "BACKEND_HOST must be a Fly app hostname" >&2
        exit 1
        ;;
    *.fly.dev) ;;
    *)
        echo "BACKEND_HOST must be a Fly app hostname" >&2
        exit 1
        ;;
esac
if [ -z "${DNS_RESOLVER:-}" ]; then
    echo "DNS_RESOLVER must be set" >&2
    exit 1
fi

umask 077
printf 'proxy_set_header X-Kobzar-API-Key "%s";\n' "$BACKEND_API_KEY" > /etc/nginx/kobzar-backend-auth.conf
chown root:nginx /etc/nginx/kobzar-backend-auth.conf
chmod 640 /etc/nginx/kobzar-backend-auth.conf
