FROM docker.io/node:26.15.1-trixie-slim AS base
WORKDIR /usr/src/app

FROM base AS builder
COPY ["package.json", "package-lock.json", ".npmrc", "./"]
RUN npm ci
COPY . .
RUN npm run build

FROM docker.io/nginx:1.31.11-alpine AS release
COPY --from=builder /usr/src/app/dist /usr/share/nginx/html
COPY conf/nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
CMD [ "nginx", "-g", "daemon off;" ]
