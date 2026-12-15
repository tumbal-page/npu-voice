package dev.npuvoice;

import android.content.Context;
import android.os.Process;
import android.system.Os;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtLoggingLevel;
import ai.onnxruntime.OrtSession;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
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
        public final int inferenceCalls;
        public final int framesPerRun;

        RunResult(
                Backend backend,
                float[] probabilities,
                long initMillis,
                long inferenceMillis,
                long cpuMillis,
                int inferenceCalls,
                int framesPerRun
        ) {
            this.backend = backend;
            this.probabilities = probabilities;
            this.initMillis = initMillis;
            this.inferenceMillis = inferenceMillis;
            this.cpuMillis = cpuMillis;
            this.cpuPercent = inferenceMillis == 0L ? 0.0f : 100.0f * cpuMillis / inferenceMillis;
            this.inferenceCalls = inferenceCalls;
            this.framesPerRun = framesPerRun;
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
            int framesPerRun = Math.max(1, session.getInputNames().size() - 2);
            int frameCount = (samples.length + CHUNK_SIZE - 1) / CHUNK_SIZE;
            int inferenceCalls = (frameCount + framesPerRun - 1) / framesPerRun;
            long inferenceStart = System.nanoTime();
            long cpuStart = Process.getElapsedCpuTime();
            float[] probabilities = runWindows(environment, session, samples, framesPerRun);
            long inferenceMillis = (System.nanoTime() - inferenceStart) / 1_000_000L;
            long cpuMillis = Process.getElapsedCpuTime() - cpuStart;
            return new RunResult(
                    backend,
                    probabilities,
                    initMillis,
                    inferenceMillis,
                    cpuMillis,
                    inferenceCalls,
                    framesPerRun
            );
        }
    }

    private static OrtSession.SessionOptions sessionOptions(
            OrtEnvironment environment,
            Backend backend,
            String nativeDirectory
    ) throws Exception {
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_INFO);
        options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL);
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
            float[] samples,
            int framesPerRun
    ) throws Exception {
        int count = (samples.length + CHUNK_SIZE - 1) / CHUNK_SIZE;
        float[] probabilities = new float[count];
        FloatBuffer[] audioBuffers = new FloatBuffer[framesPerRun];
        OnnxTensor[] audioTensors = new OnnxTensor[framesPerRun];
        Map<String, OnnxTensor> inputs = new HashMap<>();
        OnnxTensor state = OnnxTensor.createTensor(environment, new float[1][2][128]);
        OnnxTensor context = OnnxTensor.createTensor(environment, new float[1][64]);
        OrtSession.Result result = null;
        try {
            for (int frameIndex = 0; frameIndex < framesPerRun; frameIndex++) {
                FloatBuffer buffer = ByteBuffer.allocateDirect(CHUNK_SIZE * Float.BYTES)
                        .order(ByteOrder.nativeOrder())
                        .asFloatBuffer();
                OnnxTensor audio = OnnxTensor.createTensor(
                        environment,
                        buffer,
                        new long[]{1, CHUNK_SIZE}
                );
                audioBuffers[frameIndex] = buffer;
                audioTensors[frameIndex] = audio;
                String name = framesPerRun == 1 ? "audio_chunk" : "audio_chunk_" + frameIndex;
                inputs.put(name, audio);
            }
            for (int baseFrame = 0; baseFrame < count; baseFrame += framesPerRun) {
                inputs.put("state", state);
                inputs.put("context", context);
                for (int frameIndex = 0; frameIndex < framesPerRun; frameIndex++) {
                    int index = baseFrame + frameIndex;
                    FloatBuffer buffer = audioBuffers[frameIndex];
                    buffer.clear();
                    if (index < count) {
                        int offset = index * CHUNK_SIZE;
                        int length = Math.min(CHUNK_SIZE, samples.length - offset);
                        buffer.put(samples, offset, length);
                    }
                    while (buffer.hasRemaining()) {
                        buffer.put(0.0f);
                    }
                    buffer.rewind();
                }
                OrtSession.Result nextResult = session.run(inputs);
                boolean completed = false;
                try {
                    int validFrames = Math.min(framesPerRun, count - baseFrame);
                    for (int frameIndex = 0; frameIndex < validFrames; frameIndex++) {
                        float[][] probability = (float[][]) nextResult.get(frameIndex).getValue();
                        probabilities[baseFrame + frameIndex] = probability[0][0];
                    }
                    OnnxTensor nextState = (OnnxTensor) nextResult.get(framesPerRun);
                    OnnxTensor nextContext = (OnnxTensor) nextResult.get(framesPerRun + 1);
                    if (result == null) {
                        state.close();
                        context.close();
                    } else {
                        result.close();
                    }
                    result = nextResult;
                    state = nextState;
                    context = nextContext;
                    completed = true;
                } finally {
                    if (!completed) {
                        nextResult.close();
                    }
                }
            }
        } finally {
            if (result == null) {
                state.close();
                context.close();
            } else {
                result.close();
            }
            for (OnnxTensor audio : audioTensors) {
                if (audio != null) {
                    audio.close();
                }
            }
        }
        return probabilities;
    }
}
