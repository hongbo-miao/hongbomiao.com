FROM docker.io/node:26.15.1-trixie-slim AS base
WORKDIR /usr/src/app

FROM base AS web-builder
COPY ["web/package.json", "web/package-lock.json", "web/.npmrc", "./"]
RUN npm ci
COPY web ./
RUN npm run build

FROM base AS api-node-builder
COPY ["api/api-node/package.json", "api/api-node/package-lock.json", "api/api-node/.npmrc", "./"]
RUN npm ci
COPY api/api-node ./
COPY --from=web-builder /usr/src/app/dist ./public
RUN npm run build \
  && npm prune --omit=dev

# Minimal image without shell or package manager
FROM gcr.io/distroless/nodejs26-debian13:nonroot AS release
WORKDIR /usr/src/app
ENV NODE_ENV=production
COPY --from=api-node-builder /usr/src/app/public ./public
COPY --from=api-node-builder /usr/src/app/build ./build
COPY --from=api-node-builder /usr/src/app/node_modules ./node_modules
COPY --from=api-node-builder /usr/src/app/package.json ./
EXPOSE 58136
# Distroless nonroot user
USER 65532
CMD ["build/src/index.js"]
