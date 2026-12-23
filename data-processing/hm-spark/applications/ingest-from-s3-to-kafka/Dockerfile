FROM docker.io/sbtscala/scala-sbt:eclipse-temurin-jammy-17.0.5_8_1.9.0_2.12.17 AS builder
WORKDIR /usr/src/app/
COPY data-processing/hm-spark/applications/ingest-from-s3-to-kafka/.jvmopts ./
COPY data-processing/hm-spark/applications/ingest-from-s3-to-kafka/build.sbt ./
COPY data-processing/hm-spark/applications/ingest-from-s3-to-kafka/project/plugins.sbt ./project/
COPY data-processing/hm-spark/applications/ingest-from-s3-to-kafka/src/ ./src/
RUN sbt compile assembly

FROM docker.io/apache/spark:4.3.0-scala2.13-java21-python3-ubuntu
# The Spark image does not include the S3A filesystem
ADD --chmod=644 https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-aws/3.5.0/hadoop-aws-3.5.0.jar /opt/spark/jars/
ADD --chmod=644 https://repo1.maven.org/maven2/software/amazon/awssdk/bundle/2.35.4/bundle-2.35.4.jar /opt/spark/jars/
ADD --chmod=644 https://repo1.maven.org/maven2/software/amazon/s3/analyticsaccelerator/analyticsaccelerator-s3/1.3.1/analyticsaccelerator-s3-1.3.1.jar /opt/spark/jars/
WORKDIR /opt/spark/work-dir
COPY --from=builder /usr/src/app/target/scala-2.13/IngestFromS3ToKafka-assembly-1.0.jar /opt/spark/work-dir/
USER 185
