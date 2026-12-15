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
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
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
        public final String profilePath;

        RunResult(
                Backend backend,
                float[] probabilities,
                long initMillis,
                long inferenceMillis,
                long cpuMillis,
                int inferenceCalls,
                int framesPerRun,
                String profilePath
        ) {
            this.backend = backend;
            this.probabilities = probabilities;
            this.initMillis = initMillis;
            this.inferenceMillis = inferenceMillis;
            this.cpuMillis = cpuMillis;
            this.cpuPercent = inferenceMillis == 0L ? 0.0f : 100.0f * cpuMillis / inferenceMillis;
            this.inferenceCalls = inferenceCalls;
            this.framesPerRun = framesPerRun;
            this.profilePath = profilePath;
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
        File profileDirectory = context.getExternalFilesDir(null);
        if (profileDirectory == null) {
            throw new IllegalStateException("External files directory is unavailable");
        }
        String profilePrefix = new File(profileDirectory, "silero-" + asset.id + "-").getAbsolutePath();
        long initStart = System.nanoTime();
        try (OrtSession.SessionOptions options = sessionOptions(environment, backend, nativeDirectory, profilePrefix);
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
            String profilePath = session.endProfiling();
            return new RunResult(
                    backend,
                    probabilities,
                    initMillis,
                    inferenceMillis,
                    cpuMillis,
                    inferenceCalls,
                    framesPerRun,
                    profilePath
            );
        }
    }

    private static OrtSession.SessionOptions sessionOptions(
            OrtEnvironment environment,
            Backend backend,
            String nativeDirectory,
            String profilePrefix
    ) throws Exception {
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_INFO);
        options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL);
        options.setIntraOpNumThreads(1);
        options.setInterOpNumThreads(1);
        options.enableProfiling(profilePrefix);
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
        float[][] audioData = new float[framesPerRun][CHUNK_SIZE];
        Map<String, OnnxTensor> inputs = new HashMap<>();
        List<OnnxTensor> audioTensors = new ArrayList<>(framesPerRun);
        OnnxTensor state = OnnxTensor.createTensor(environment, new float[1][2][128]);
        OnnxTensor context = OnnxTensor.createTensor(environment, new float[1][64]);
        try {
            for (int baseFrame = 0; baseFrame < count; baseFrame += framesPerRun) {
                inputs.clear();
                inputs.put("state", state);
                inputs.put("context", context);
                for (int frameIndex = 0; frameIndex < framesPerRun; frameIndex++) {
                    int index = baseFrame + frameIndex;
                    float[] frame = audioData[frameIndex];
                    Arrays.fill(frame, 0.0f);
                    if (index < count) {
                        int offset = index * CHUNK_SIZE;
                        int length = Math.min(CHUNK_SIZE, samples.length - offset);
                        System.arraycopy(samples, offset, frame, 0, length);
                    }
                    OnnxTensor audio = OnnxTensor.createTensor(
                            environment,
                            FloatBuffer.wrap(frame),
                            new long[]{1, CHUNK_SIZE}
                    );
                    audioTensors.add(audio);
                    String name = framesPerRun == 1 ? "audio_chunk" : "audio_chunk_" + frameIndex;
                    inputs.put(name, audio);
                }
                try {
                    try (OrtSession.Result result = session.run(inputs)) {
                        int validFrames = Math.min(framesPerRun, count - baseFrame);
                        for (int frameIndex = 0; frameIndex < validFrames; frameIndex++) {
                            float[][] probability = (float[][]) result.get(frameIndex).getValue();
                            probabilities[baseFrame + frameIndex] = probability[0][0];
                        }
                        Object nextState = result.get(framesPerRun).getValue();
                        Object nextContext = result.get(framesPerRun + 1).getValue();
                        state.close();
                        context.close();
                        state = OnnxTensor.createTensor(environment, nextState);
                        context = OnnxTensor.createTensor(environment, nextContext);
                    }
                } finally {
                    for (OnnxTensor audio : audioTensors) {
                        audio.close();
                    }
                    audioTensors.clear();
                }
            }
        } finally {
            for (OnnxTensor audio : audioTensors) {
                audio.close();
            }
            state.close();
            context.close();
        }
        return probabilities;
    }
}
