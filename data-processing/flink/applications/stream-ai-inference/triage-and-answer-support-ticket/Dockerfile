FROM docker.io/maven:3.10.3-amazoncorretto-17 AS builder
WORKDIR /usr/src/app
COPY ["src/", "./src/"]
COPY ["pom.xml", "./"]
RUN mvn clean package

FROM docker.io/flink:2.3.1-java17
RUN mkdir -p "${FLINK_HOME}/usrlib"
COPY --from=builder /usr/src/app/target/flink-stream-ai-inference-0.1.jar "${FLINK_HOME}/usrlib/flink-stream-ai-inference-0.1.jar"
COPY ["knowledge-base/", "${FLINK_HOME}/knowledge-base/"]

# Runs as its own FlinkDeployment (kubernetes/flink/fluss-datalake-tiering.yaml) — the datalake
# tiering service is a separate Flink job, not something the streaming job runs in-process.
ADD --chmod=644 https://repo1.maven.org/maven2/org/apache/fluss/fluss-flink-tiering/1.0.0/fluss-flink-tiering-1.0.0.jar ${FLINK_HOME}/usrlib/
# Client-side lake connector, needed both by the tiering job above and by any Flink SQL reading a
# $lake / union-read query against a tiered table (e.g. UnionReadReporter).
ADD --chmod=644 https://repo1.maven.org/maven2/org/apache/fluss/fluss-lake-paimon/1.0.0/fluss-lake-paimon-1.0.0.jar ${FLINK_HOME}/lib/
# Paimon must match the <paimon.version> that fluss-lake-paimon is compiled against. A
# mismatched Paimon can fail only at tiering commit time, with an AbstractMethodError on
# PaimonLakeCommitter$PaimonCommitCallback. See README.md — the symptom looks nothing like a
# version problem.
ADD --chmod=644 https://repo1.maven.org/maven2/org/apache/paimon/paimon-bundle/2.0.0/paimon-bundle-2.0.0.jar ${FLINK_HOME}/lib/
# paimon-bundle alone routes s3:// through Hadoop's S3AFileSystem (needs hadoop-aws + commons-logging,
# not just hadoop-client-*); paimon-s3 is Paimon's own native S3 FileIO and is a separate jar. See
# README.md's Streamhouse section.
ADD --chmod=644 https://repo1.maven.org/maven2/org/apache/paimon/paimon-s3/2.0.0/paimon-s3-2.0.0.jar ${FLINK_HOME}/lib/
# fluss-lake-paimon's Flink-side catalog resolves lake tables via Paimon's Flink integration
# (org.apache.paimon.flink.FlinkFileIOLoader), which paimon-bundle does not include. Its
# Flink version may be older than the image's: only the FileIO loader is needed from this jar, and
# staying inside one Paimon release is what matters.
ADD --chmod=644 https://repo1.maven.org/maven2/org/apache/paimon/paimon-flink-2.2/2.0.0/paimon-flink-2.2-2.0.0.jar ${FLINK_HOME}/lib/
# The Flink-client CatalogContext.create() overload Fluss's LakeFlinkCatalog calls eagerly touches
# Hadoop's FileSystem SPI list (org.apache.hadoop.hdfs.HdfsConfiguration, org.apache.hadoop.fs.
# LeaseRecoverable, ...), unlike the Fluss coordinator's own codepath, which doesn't need this. See
# README.md. hadoop-common must be new enough to have LeaseRecoverable (HDFS-17094).
ADD --chmod=644 https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-common/3.4.1/hadoop-common-3.4.1.jar ${FLINK_HOME}/lib/
ADD --chmod=644 https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-hdfs-client/3.4.1/hadoop-hdfs-client-3.4.1.jar ${FLINK_HOME}/lib/
# Reading the Paimon tier goes through parquet-hadoop, whose ParquetFileReader references
# mapreduce's FileInputFormat even when no MapReduce job is involved. Read-time only — the catalog
# resolves fine without it, so this surfaces one query later than the jars above.
ADD --chmod=644 https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-mapreduce-client-core/3.4.1/hadoop-mapreduce-client-core-3.4.1.jar ${FLINK_HOME}/lib/

# The Fluss connector is a ~66 MiB shaded jar (bundles fluss-client) that has to sit on Flink's own
# classpath, not in the job jar, so its SPI-registered FlinkCatalogFactory is discoverable.
# --chmod is required here: the base image's final USER is the non-root `flink` user, which can't
# chmod a file ADD just created (owned by root by default), so a separate RUN chmod fails with
# "Operation not permitted".
ADD --chmod=644 https://repo1.maven.org/maven2/org/apache/fluss/fluss-flink-2.3/1.0.0/fluss-flink-2.3-1.0.0.jar ${FLINK_HOME}/lib/

# Also needed client-side: reading a Fluss primary-key table means the client opens its KV snapshot
# files itself, directly from `remote.data.dir` (an s3:// URI — see kubernetes/fluss/helm-chart/values.yaml).
ADD --chmod=644 https://repo1.maven.org/maven2/org/apache/fluss/fluss-fs-s3/1.0.0/fluss-fs-s3-1.0.0.jar ${FLINK_HOME}/lib/

# Flink's own S3 filesystem, for checkpoint storage (kubernetes/flink/triage-and-answer-support-ticket.yaml
# state.checkpoints.dir) — a separate client from Fluss's fluss-fs-s3 above, and must go in
# plugins/, not lib/, per Flink's plugin-loading convention.
RUN mkdir -p "${FLINK_HOME}/plugins/s3-fs-hadoop" \
    && cp "${FLINK_HOME}/opt/flink-s3-fs-hadoop-"*.jar "${FLINK_HOME}/plugins/s3-fs-hadoop/"
