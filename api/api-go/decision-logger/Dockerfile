FROM docker.io/golang:1.27.4-alpine AS builder
WORKDIR /usr/src/app

COPY ["api/api-go/decision-logger/go.mod", "api/api-go/decision-logger/go.sum", "./"]
RUN go mod download

COPY api/api-go/decision-logger ./
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o ./out/main ./main.go


FROM gcr.io/distroless/static-debian13:nonroot AS release
WORKDIR /usr/src/app
ENV GIN_MODE=release

COPY --from=builder /usr/src/app/out/main ./main

EXPOSE 41797
USER 65532
CMD ["./main"]
