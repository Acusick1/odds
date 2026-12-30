# The Debian release is pinned because a different collation library can corrupt text indexes.
FROM postgres:15.19-trixie

# pgBackRest verifies the object store's certificate against ca-certificates.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates pgbackrest \
    && rm -rf /var/lib/apt/lists/*

COPY --chown=postgres:postgres pgbackrest.conf /etc/pgbackrest/pgbackrest.conf
