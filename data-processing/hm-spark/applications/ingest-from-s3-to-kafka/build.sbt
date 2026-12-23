name := "IngestFromS3ToKafka"
version := "1.0"
scalaVersion := "2.13.18"
resolvers += "confluent" at "https://packages.confluent.io/maven/"

val sparkVersion = "4.3.0"

libraryDependencies ++= Seq(
  "org.apache.spark" %% "spark-core" % sparkVersion % "provided",
  "org.apache.spark" %% "spark-sql" % sparkVersion % "provided",
  "org.apache.hadoop" % "hadoop-common" % "3.5.0" % "provided",
  "org.apache.hadoop" % "hadoop-aws" % "3.5.0" % "provided",

  "org.apache.spark" %% "spark-avro" % sparkVersion,
  "org.apache.spark" %% "spark-sql-kafka-0-10" % sparkVersion,
  "io.delta" %% "delta-spark_4.3" % "4.5.0",
  "za.co.absa" %% "abris" % "7.0.0-RC1"
)

ThisBuild / assemblyMergeStrategy := {
  // https://stackoverflow.com/a/67937671/2000548
  case PathList("META-INF", "FastDoubleParser-NOTICE") => MergeStrategy.concat
  case PathList("module-info.class") => MergeStrategy.discard
  case x if x.endsWith("/module-info.class") => MergeStrategy.discard
  case PathList("META-INF", "proguard", _*) => MergeStrategy.discard
  // https://stackoverflow.com/a/76129963/2000548
  case PathList("org", "apache", "spark", "unused", "UnusedStubClass.class") => MergeStrategy.first
  case x =>
    val oldStrategy = (ThisBuild / assemblyMergeStrategy).value
    oldStrategy(x)
}

// Scalafix
semanticdbEnabled := true
semanticdbVersion := scalafixSemanticdb.revision // Required for Scala 2.x
scalacOptions ++= Seq(
  "-Wunused:imports" // Required by RemoveUnused rule
)
