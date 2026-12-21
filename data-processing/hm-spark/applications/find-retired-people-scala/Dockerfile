FROM docker.io/sbtscala/scala-sbt:eclipse-temurin-jammy-17.0.5_8_1.9.0_2.12.17 AS builder
WORKDIR /usr/src/app/
COPY data-processing/hm-spark/applications/find-retired-people-scala/.jvmopts ./
COPY data-processing/hm-spark/applications/find-retired-people-scala/build.sbt ./
COPY data-processing/hm-spark/applications/find-retired-people-scala/project/plugins.sbt ./project/
COPY data-processing/hm-spark/applications/find-retired-people-scala/src/ ./src/
RUN sbt compile assembly

FROM docker.io/apache/spark:4.1.4-scala2.13-java21-python3-ubuntu
WORKDIR /opt/spark/work-dir
COPY --from=builder /usr/src/app/target/scala-2.13/FindRetiredPeople-assembly-1.0.jar /opt/spark/work-dir/
USER 185
