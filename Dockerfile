FROM python:3.13-slim
COPY pyproject.toml README.md LICENSE /src/
COPY src /src/src
# The pinned files are downloaded once, at build time, and refused unless every hash matches.
RUN pip install --no-cache-dir /src && rm -rf /src \
    && useradd --system --uid 10001 madrasa && mkdir /data \
    && madrasa --data /data fetch && chown -R 10001 /data
USER 10001
ENTRYPOINT ["madrasa", "--data", "/data"]
CMD ["check"]
