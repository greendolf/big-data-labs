FROM maven:3.9.9-eclipse-temurin-11 AS build
WORKDIR /build
COPY lab5/flink/pom.xml .
RUN mvn -B -q dependency:go-offline
COPY lab6/flink/src ./src
RUN mvn -B -q -DskipTests package
FROM lab5-flink:latest
USER root
COPY --from=build /build/target/streaming-fraud-1.0.jar /opt/flink/usrlib/streaming-fraud.jar
USER flink
