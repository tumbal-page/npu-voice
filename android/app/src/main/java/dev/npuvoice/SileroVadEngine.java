package dev.npuvoice;

import android.content.Context;
import android.os.Process;
import android.system.Os;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtLoggingLevel;
import ai.onnxruntime.OrtSession;

import java.io.File;
import java.nio.FloatBuffer;
import java.util.HashMap;
import java.util.Map;

public final class SileroVadEngine {
    public enum Backend {
        CPU,
        QNN_GPU,
        QNN_HTP
    }

    public static final class RunResult {
        public final Backend backend;
        public final float[] probabilities;
        public final long initMillis;
        public final long inferenceMillis;
        public final long cpuMillis;
        public final float cpuPercent;

        RunResult(
                Backend backend,
                float[] probabilities,
                long initMillis,
                long inferenceMillis,
                long cpuMillis
        ) {
            this.backend = backend;
            this.probabilities = probabilities;
            this.initMillis = initMillis;
            this.inferenceMillis = inferenceMillis;
            this.cpuMillis = cpuMillis;
            this.cpuPercent = inferenceMillis == 0L ? 0.0f : 100.0f * cpuMillis / inferenceMillis;
        }
    }

    private static final int CHUNK_SIZE = 512;

    private final Context context;
    private final ModelStore store;

    public SileroVadEngine(Context context, ModelStore store) {
        this.context = context.getApplicationContext();
        this.store = store;
    }

    public RunResult run(ModelCatalog.Asset asset, Backend backend, float[] samples) throws Exception {
        if (samples.length == 0) {
            throw new IllegalArgumentException("Audio is empty");
        }
        File model = store.materializeVerified(asset);
        String nativeDirectory = context.getApplicationInfo().nativeLibraryDir;
        Os.setenv("ADSP_LIBRARY_PATH", nativeDirectory + ":/vendor/lib/rfsa/adsp", true);
        OrtEnvironment environment = OrtEnvironment.getEnvironment();
        long initStart = System.nanoTime();
        try (OrtSession.SessionOptions options = sessionOptions(environment, backend, nativeDirectory);
             OrtSession session = environment.createSession(model.getAbsolutePath(), options)) {
            long initMillis = (System.nanoTime() - initStart) / 1_000_000L;
            long inferenceStart = System.nanoTime();
            long cpuStart = Process.getElapsedCpuTime();
            float[] probabilities = runWindows(environment, session, samples);
            long inferenceMillis = (System.nanoTime() - inferenceStart) / 1_000_000L;
            long cpuMillis = Process.getElapsedCpuTime() - cpuStart;
            return new RunResult(backend, probabilities, initMillis, inferenceMillis, cpuMillis);
        }
    }

    private static OrtSession.SessionOptions sessionOptions(
            OrtEnvironment environment,
            Backend backend,
            String nativeDirectory
    ) throws Exception {
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_INFO);
        options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.ORT_SEQUENTIAL);
        options.setIntraOpNumThreads(1);
        options.setInterOpNumThreads(1);
        if (backend == Backend.CPU) {
            return options;
        }
        Map<String, String> providerOptions = new HashMap<>();
        if (backend == Backend.QNN_HTP) {
            providerOptions.put("backend_path", nativeDirectory + "/libQnnHtp.so");
            providerOptions.put("htp_arch", "73");
            providerOptions.put("soc_model", "68");
            providerOptions.put("htp_performance_mode", "burst");
            providerOptions.put("htp_graph_finalization_optimization_mode", "2");
        } else {
            providerOptions.put("backend_path", nativeDirectory + "/libQnnGpu.so");
        }
        options.addQnn(providerOptions);
        return options;
    }

    private static float[] runWindows(
            OrtEnvironment environment,
            OrtSession session,
            float[] samples
    ) throws Exception {
        int count = (samples.length + CHUNK_SIZE - 1) / CHUNK_SIZE;
        float[] probabilities = new float[count];
        OnnxTensor state = OnnxTensor.createTensor(environment, new float[1][2][128]);
        OnnxTensor context = OnnxTensor.createTensor(environment, new float[1][64]);
        try {
            for (int index = 0; index < count; index++) {
                float[] frame = new float[CHUNK_SIZE];
                int offset = index * CHUNK_SIZE;
                int length = Math.min(CHUNK_SIZE, samples.length - offset);
                System.arraycopy(samples, offset, frame, 0, length);
                try (OnnxTensor audio = OnnxTensor.createTensor(
                        environment,
                        FloatBuffer.wrap(frame),
                        new long[]{1, CHUNK_SIZE}
                )) {
                    Map<String, OnnxTensor> inputs = new HashMap<>();
                    inputs.put("audio_chunk", audio);
                    inputs.put("state", state);
                    inputs.put("context", context);
                    try (OrtSession.Result result = session.run(inputs)) {
                        float[][] probability = (float[][]) result.get(0).getValue();
                        probabilities[index] = probability[0][0];
                        Object nextState = result.get(1).getValue();
                        Object nextContext = result.get(2).getValue();
                        state.close();
                        context.close();
                        state = OnnxTensor.createTensor(environment, nextState);
                        context = OnnxTensor.createTensor(environment, nextContext);
                    }
                }
            }
        } finally {
            state.close();
            context.close();
        }
        return probabilities;
    }
}
