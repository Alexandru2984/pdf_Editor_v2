#!/bin/sh
# Create the role web, worker and pgbouncer use: data access only, no DDL and no
# superuser. Migrations keep using POSTGRES_USER, which owns the schema.
#
# Runs automatically on an empty volume. For an existing database, run it once:
#   docker compose exec db sh /docker-entrypoint-initdb.d/10-app-role.sh
set -eu

if [ -z "${APP_DB_USER:-}" ] || [ "$APP_DB_USER" = "$POSTGRES_USER" ]; then
    echo "APP_DB_USER not set: the application will connect as $POSTGRES_USER"
    exit 0
fi
: "${APP_DB_PASSWORD:?APP_DB_PASSWORD is required with APP_DB_USER}"

# \getenv keeps the password out of the process arguments.
psql -X -q -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" <<'SQL'
\getenv app_user APP_DB_USER
\getenv app_password APP_DB_PASSWORD
\getenv owner POSTGRES_USER
\getenv db POSTGRES_DB
BEGIN;
SELECT format('CREATE ROLE %I LOGIN', :'app_user')
 WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'app_user') \gexec
ALTER ROLE :"app_user" NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION PASSWORD :'app_password';
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE CONNECT, TEMPORARY ON DATABASE :"db" FROM PUBLIC;
GRANT CONNECT ON DATABASE :"db" TO :"app_user";
GRANT USAGE ON SCHEMA public TO :"app_user";
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO :"app_user";
GRANT USAGE, SELECT, UPDATE ON ALL SEQUENCES IN SCHEMA public TO :"app_user";
ALTER DEFAULT PRIVILEGES FOR ROLE :"owner" IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO :"app_user";
ALTER DEFAULT PRIVILEGES FOR ROLE :"owner" IN SCHEMA public
    GRANT USAGE, SELECT, UPDATE ON SEQUENCES TO :"app_user";
COMMIT;
SQL
echo "Role $APP_DB_USER is ready"
