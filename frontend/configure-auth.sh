#!/bin/sh
set -eu

case "${FRONTEND_AUTH_USER:-}" in
    ""|*[!A-Za-z0-9._-]*)
        echo "FRONTEND_AUTH_USER must contain only letters, digits, dot, underscore or hyphen" >&2
        exit 1
        ;;
esac
if [ "${#FRONTEND_AUTH_USER}" -gt 32 ]; then
    echo "FRONTEND_AUTH_USER must be at most 32 characters" >&2
    exit 1
fi

case "${FRONTEND_AUTH_HASH:-}" in
    ""|*[!A-Za-z0-9./\$]*)
        echo "FRONTEND_AUTH_HASH must be a bcrypt password hash" >&2
        exit 1
        ;;
esac
if ! printf '%s\n' "$FRONTEND_AUTH_HASH" | grep -Eq '^\$2[aby]\$(10|11|12)\$[./A-Za-z0-9]{53}$'; then
    echo "FRONTEND_AUTH_HASH must be a bcrypt hash with cost 10, 11 or 12" >&2
    exit 1
fi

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
printf '%s:%s\n' "$FRONTEND_AUTH_USER" "$FRONTEND_AUTH_HASH" > /etc/nginx/kobzar-users
printf 'proxy_set_header X-Kobzar-API-Key "%s";\n' "$BACKEND_API_KEY" > /etc/nginx/kobzar-backend-auth.conf
chown root:nginx /etc/nginx/kobzar-users /etc/nginx/kobzar-backend-auth.conf
chmod 640 /etc/nginx/kobzar-users /etc/nginx/kobzar-backend-auth.conf
