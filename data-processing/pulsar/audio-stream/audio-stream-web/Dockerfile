FROM docker.io/node:26.15.0-trixie-slim AS builder
WORKDIR /app
COPY audio-stream-web/package.json audio-stream-web/package-lock.json audio-stream-web/.npmrc ./
RUN npm ci
COPY audio-stream-web/ .
RUN npm run build

FROM docker.io/caddy:2.11.9-alpine AS release
COPY --from=builder /app/dist /usr/share/caddy
COPY audio-stream-web/Caddyfile /etc/caddy/Caddyfile
EXPOSE 80
