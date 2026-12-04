FROM maven:3.9.9-eclipse-temurin-11 AS build
WORKDIR /build
COPY pom.xml .
RUN mvn -B -q dependency:go-offline
COPY src ./src
RUN mvn -B -q -DskipTests package
FROM flink:1.18.1-java17
COPY redis-dns.security /opt/flink/redis-dns.security
ENV JAVA_TOOL_OPTIONS="-Djava.security.properties=/opt/flink/redis-dns.security"
USER root
RUN mkdir -p /opt/flink/checkpoints && chown flink:flink /opt/flink/checkpoints
COPY --from=build /build/target/streaming-fraud-1.0.jar /opt/flink/usrlib/streaming-fraud.jar
COPY models/fraud.onnx /opt/flink/model/fraud.onnx
USER flink
