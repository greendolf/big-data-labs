package lab5;

import ai.onnxruntime.*;
import com.fasterxml.jackson.databind.*;
import org.apache.flink.api.common.eventtime.*;
import org.apache.flink.api.common.restartstrategy.RestartStrategies;
import org.apache.flink.api.common.serialization.SimpleStringSchema;
import org.apache.flink.api.common.state.*;
import org.apache.flink.api.common.time.Time;
import org.apache.flink.configuration.Configuration;
import org.apache.flink.connector.kafka.source.KafkaSource;
import org.apache.flink.connector.kafka.source.enumerator.initializer.OffsetsInitializer;
import org.apache.flink.metrics.Counter;
import org.apache.flink.streaming.api.CheckpointingMode;
import org.apache.flink.streaming.api.datastream.*;
import org.apache.flink.streaming.api.environment.StreamExecutionEnvironment;
import org.apache.flink.streaming.api.functions.ProcessFunction;
import org.apache.flink.streaming.api.functions.KeyedProcessFunction;
import org.apache.flink.streaming.api.functions.sink.RichSinkFunction;
import org.apache.flink.streaming.api.functions.windowing.ProcessWindowFunction;
import org.apache.flink.streaming.api.windowing.assigners.TumblingEventTimeWindows;
import org.apache.flink.streaming.api.windowing.windows.TimeWindow;
import org.apache.flink.util.Collector;
import org.apache.flink.util.OutputTag;
import redis.clients.jedis.Jedis;
import redis.clients.jedis.Pipeline;
import redis.clients.jedis.Response;
import redis.clients.jedis.exceptions.JedisConnectionException;
import redis.clients.jedis.exceptions.JedisDataException;
import java.time.Duration;
import java.util.*;

public class StreamingFraud {
  static final org.slf4j.Logger LOG=org.slf4j.LoggerFactory.getLogger(StreamingFraud.class);
  static final OutputTag<String> INVALID = new OutputTag<String>("invalid") {};
  static final OutputTag<Event> LATE = new OutputTag<Event>("too-late") {};
  static final String[] FEATURES={"MI_dir_L0.1_weight","MI_dir_L0.1_mean","MI_dir_L0.1_variance","H_L0.1_weight","H_L0.1_mean","H_L0.1_variance"};
  public static class Event implements java.io.Serializable {
    public String id, device; public long eventMs, sentMs; public int label; public float[] features;
    public Event() {}
  }
  public static class Parse extends ProcessFunction<String,Event> {
    transient ObjectMapper mapper;
    public void open(Configuration c){mapper=new ObjectMapper();}
    public void processElement(String raw,Context ctx,Collector<Event> out) {
      try {
        JsonNode v=mapper.readTree(raw); Event e=new Event();
        e.id=v.path("id").asText(""); e.device=v.path("device").asText("");
        if(e.id.isEmpty()||e.device.isEmpty()||!v.path("event_ms").isIntegralNumber()||!v.path("sent_ms").isIntegralNumber()) throw new IllegalArgumentException("missing id, device or time");
        e.eventMs=v.get("event_ms").asLong(); e.sentMs=v.get("sent_ms").asLong();e.label=v.path("label").asInt(-1);e.features=new float[FEATURES.length];
        for(int i=0;i<FEATURES.length;i++){JsonNode f=v.path("features").path(FEATURES[i]); if(!f.isNumber()||!Double.isFinite(f.asDouble()))throw new IllegalArgumentException("invalid feature: "+FEATURES[i]);e.features[i]=(float)f.asDouble();}
        out.collect(e);
      } catch(Exception ex){ctx.output(INVALID,raw+" | "+ex.getMessage());}
    }
  }
  public static class Unique extends KeyedProcessFunction<String,Event,Event> {
    transient ValueState<Boolean> seen;
    public void open(Configuration c){ValueStateDescriptor<Boolean> d=new ValueStateDescriptor<>("seen-event-id",Boolean.class);d.enableTimeToLive(StateTtlConfig.newBuilder(Time.hours(24)).build());seen=getRuntimeContext().getState(d);}
    public void processElement(Event e,Context ctx,Collector<Event> out) throws Exception {if(!Boolean.TRUE.equals(seen.value())){seen.update(true);out.collect(e);}}
  }
  public static class Infer extends KeyedProcessFunction<String,Event,Event> {
    transient OrtEnvironment env; transient OrtSession model; transient RedisClient redis; transient ValueState<Long> count; transient Counter predictions;
    static final String LUA="if redis.call('EXISTS',KEYS[1]) == 1 then return 0 end; local t=redis.call('TIME'); local ms=t[1]*1000+math.floor(t[2]/1000); redis.call('HSET',KEYS[1],'sent_ms',ARGV[1],'saved_ms',ms,'score',ARGV[2],'label',ARGV[3],'device',ARGV[4],'event_ms',ARGV[5],'feature0',ARGV[6],'inference_ns',ARGV[8]); redis.call('HINCRBY',KEYS[2],'n',1); redis.call('ZADD','lab5:v2:recent',ms,ARGV[7]); redis.call('ZREMRANGEBYRANK','lab5:v2:recent',0,-5001); return ms";
    public void open(Configuration c) throws Exception {
      env=OrtEnvironment.getEnvironment(); OrtSession.SessionOptions opts=new OrtSession.SessionOptions();opts.setIntraOpNumThreads(1);opts.setInterOpNumThreads(1);model=env.createSession("/opt/flink/model/fraud.onnx",opts);
      redis=new RedisClient();redis.call(Jedis::ping);
      ValueStateDescriptor<Long> d=new ValueStateDescriptor<>("event-count",Long.class);d.enableTimeToLive(StateTtlConfig.newBuilder(Time.hours(24)).build());count=getRuntimeContext().getState(d);predictions=getRuntimeContext().getMetricGroup().counter("predictions");
    }
    public void processElement(Event e,Context ctx,Collector<Event> out) throws Exception {
      float score;
      // A per-device online feature cache. The current event vector is authoritative;
      // reject a cache mismatch instead of serving features from another event.
      StringBuilder encoded=new StringBuilder();for(int i=0;i<e.features.length;i++){if(i>0)encoded.append(',');encoded.append(Float.toString(e.features[i]));}
      String cacheKey="lab5:v2:feature:"+e.device;String cached;
      cached=redis.call(client->{try(Pipeline pipe=client.pipelined()){pipe.setex(cacheKey,3600,encoded.toString());Response<String> response=pipe.get(cacheKey);pipe.sync();return response.get();}});
      String[] parts=cached.split(",");float[] online=new float[FEATURES.length];
      if(parts.length!=FEATURES.length)throw new IllegalStateException("online feature length mismatch");
      for(int i=0;i<online.length;i++){online[i]=Float.parseFloat(parts[i]);if(Float.compare(online[i],e.features[i])!=0)throw new IllegalStateException("online/offline feature mismatch");}
      long inferenceStart=System.nanoTime();
      try(OnnxTensor t=OnnxTensor.createTensor(env,new float[][]{online}); OrtSession.Result result=model.run(Collections.singletonMap("input",t))){score=((float[][])result.get(1).getValue())[0][1];}
      long inferenceNs=System.nanoTime()-inferenceStart;
      String key="lab5:v2:prediction:"+e.id;String window="lab5:v2:window:"+e.device+":"+(e.eventMs/60000);
      Object inserted=redis.call(client->client.eval(LUA,Arrays.asList(key,window),Arrays.asList(Long.toString(e.sentMs),Float.toString(score),Integer.toString(e.label),e.device,Long.toString(e.eventMs),Float.toString(e.features[0]),e.id,Long.toString(inferenceNs))));
      Long n=count.value();count.update(n==null?1:n+1);if(((Number)inserted).longValue()!=0)predictions.inc();
      out.collect(e);
    }
    public void close() throws Exception {if(model!=null)model.close();if(redis!=null)redis.close();}
  }
  public static class CountWindow extends ProcessWindowFunction<Event,String,String,TimeWindow> {
    public void process(String key,Context c,Iterable<Event> values,Collector<String> out){long n=0;for(Event e:values)n++;out.collect(key+"|"+c.window().getStart()+"|"+n);}
  }
  // Every Redis write here is idempotent: a retry can safely follow a lost reply.
  private static final class RedisClient implements AutoCloseable {
    private static final long[] BACKOFF_MS = {50, 100, 200, 400, 800, 1000};
    private Jedis connection;
    <T> T call(java.util.function.Function<Jedis,T> operation) throws InterruptedException {
      for (int attempt=0;;attempt++) {
        if (connection==null) connection=new Jedis("redis",6379,500);
        try {
          return operation.apply(connection);
        } catch (JedisConnectionException ex) {
          close();
          if (attempt==BACKOFF_MS.length) throw ex;
          LOG.warn("Redis reconnect in {} ms: {}",BACKOFF_MS[attempt],ex.getMessage());
        } catch (JedisDataException ex) {
          if (ex.getMessage()==null || !ex.getMessage().startsWith("LOADING") || attempt==BACKOFF_MS.length) throw ex;
          LOG.warn("Redis still loading after restart; retry in {} ms",BACKOFF_MS[attempt]);
        }
        Thread.sleep(BACKOFF_MS[attempt]);
      }
    }
    public void close() {
      if (connection!=null) {
        try { connection.close(); } catch (JedisConnectionException ignored) {}
        connection=null;
      }
    }
  }

  public static class RedisListSink extends RichSinkFunction<String> {
    private final String key; transient RedisClient r; public RedisListSink(String key){this.key=key;}
    public void open(Configuration c){r=new RedisClient();}
    public void invoke(String s,Context c) throws InterruptedException {
      String field;
      if(key.endsWith("closed-windows")){String[] parts=s.split("\\|",3);field=parts[0]+"|"+parts[1];}
      else if(key.endsWith("late"))field=s;
      else {try{byte[] hash=java.security.MessageDigest.getInstance("SHA-256").digest(s.getBytes(java.nio.charset.StandardCharsets.UTF_8));field=java.util.Base64.getEncoder().encodeToString(hash);}catch(Exception ex){throw new RuntimeException(ex);}}
      r.call(client->client.hset(key+":unique",field,s));
    }
    public void close(){if(r!=null)r.close();}
  }
  public static void main(String[] args) throws Exception {
    StreamExecutionEnvironment env=StreamExecutionEnvironment.getExecutionEnvironment();env.setParallelism(1);env.setBufferTimeout(1);env.getConfig().setAutoWatermarkInterval(200);
    env.enableCheckpointing(2000,CheckpointingMode.EXACTLY_ONCE);env.getCheckpointConfig().setCheckpointStorage("file:///opt/flink/checkpoints");env.getCheckpointConfig().setMinPauseBetweenCheckpoints(500);
    env.setRestartStrategy(RestartStrategies.fixedDelayRestart(5,Time.seconds(3)));
    KafkaSource<String> source=KafkaSource.<String>builder().setBootstrapServers("kafka:9092").setTopics("lab5-fast-v1").setGroupId("lab5-flink-v1").setStartingOffsets(OffsetsInitializer.earliest()).setProperty("fetch.max.wait.ms","5").setValueOnlyDeserializer(new SimpleStringSchema()).build();
    SingleOutputStreamOperator<Event> parsed=env.fromSource(source,WatermarkStrategy.noWatermarks(),"kafka-source").process(new Parse()).name("validate");
    parsed.getSideOutput(INVALID).addSink(new RedisListSink("lab5:v2:dlq")).name("invalid-dlq");
    WatermarkStrategy<Event> wm=WatermarkStrategy.<Event>forBoundedOutOfOrderness(Duration.ofSeconds(5)).withTimestampAssigner((e,ts)->e.eventMs);
    DataStream<Event> scored=parsed.keyBy(e->e.id).process(new Unique()).assignTimestampsAndWatermarks(wm).keyBy(e->e.device).process(new Infer()).name("onnx-inference-and-idempotent-result");
    SingleOutputStreamOperator<String> windows=scored.keyBy(e->e.device).window(TumblingEventTimeWindows.of(org.apache.flink.streaming.api.windowing.time.Time.minutes(1))).allowedLateness(org.apache.flink.streaming.api.windowing.time.Time.minutes(5)).sideOutputLateData(LATE).process(new CountWindow()).name("one-minute-event-time-windows");
    windows.addSink(new RedisListSink("lab5:v2:closed-windows")).name("window-results");
    windows.getSideOutput(LATE).map(e->e.id).addSink(new RedisListSink("lab5:v2:late")).name("late-events");
    env.execute("Lab5 event-time fraud detection");
  }
}
