package dev.npuvoice;

import android.content.Context;
import android.os.Process;
import android.system.Os;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtLoggingLevel;
import ai.onnxruntime.OrtSession;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.nio.ShortBuffer;
import java.nio.charset.StandardCharsets;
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
        File metadata = new File(model.getParentFile().getParentFile(), "metadata.json");
        Quantization quantization = Quantization.read(metadata);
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
            float[] probabilities = runWindows(environment, session, samples, framesPerRun, quantization);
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
        options.setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_VERBOSE);
        options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL);
        options.setIntraOpNumThreads(1);
        options.setInterOpNumThreads(1);
        options.enableProfiling(profilePrefix);
        if (backend == Backend.CPU) {
            return options;
        }
        options.addSessionConfigEntry("session.disable_cpu_ep_fallback", "1");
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
            int framesPerRun,
            Quantization quantization
    ) throws Exception {
        if (quantization != null) {
            return runQuantizedWindows(environment, session, samples, quantization);
        }
        return runFloatWindows(environment, session, samples, framesPerRun);
    }

    private static float[] runFloatWindows(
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

    private static float[] runQuantizedWindows(
            OrtEnvironment environment,
            OrtSession session,
            float[] samples,
            Quantization quantization
    ) throws Exception {
        int count = (samples.length + CHUNK_SIZE - 1) / CHUNK_SIZE;
        float[] probabilities = new float[count];
        short[] stateData = new short[2 * 128];
        short[] contextData = new short[64];
        Arrays.fill(stateData, (short) quantization.state.zeroPoint);
        Arrays.fill(contextData, (short) quantization.context.zeroPoint);
        OnnxTensor state = int16Tensor(environment, stateData, new long[]{1, 2, 128});
        OnnxTensor context = int16Tensor(environment, contextData, new long[]{1, 64});
        try {
            for (int index = 0; index < count; index++) {
                float[] frame = new float[CHUNK_SIZE];
                int offset = index * CHUNK_SIZE;
                int length = Math.min(CHUNK_SIZE, samples.length - offset);
                System.arraycopy(samples, offset, frame, 0, length);
                short[] audioData = quantize(frame, quantization.audio);
                try (OnnxTensor audio = int16Tensor(environment, audioData, new long[]{1, CHUNK_SIZE})) {
                    Map<String, OnnxTensor> inputs = new HashMap<>();
                    inputs.put("audio_chunk", audio);
                    inputs.put("state", state);
                    inputs.put("context", context);
                    try (OrtSession.Result result = session.run(inputs)) {
                        short[][] probability = (short[][]) result.get(0).getValue();
                        probabilities[index] = dequantize(probability[0][0], quantization.speechProb);
                        short[][][] nextState = (short[][][]) result.get(1).getValue();
                        short[][] nextContext = (short[][]) result.get(2).getValue();
                        for (int stateIndex = 0; stateIndex < 2; stateIndex++) {
                            for (int valueIndex = 0; valueIndex < 128; valueIndex++) {
                                stateData[stateIndex * 128 + valueIndex] = requantize(
                                        nextState[0][stateIndex][valueIndex],
                                        quantization.stateOut,
                                        quantization.state
                                );
                            }
                        }
                        for (int valueIndex = 0; valueIndex < 64; valueIndex++) {
                            contextData[valueIndex] = requantize(
                                    nextContext[0][valueIndex],
                                    quantization.contextOut,
                                    quantization.context
                            );
                        }
                        state.close();
                        context.close();
                        state = int16Tensor(environment, stateData, new long[]{1, 2, 128});
                        context = int16Tensor(environment, contextData, new long[]{1, 64});
                    }
                }
            }
        } finally {
            state.close();
            context.close();
        }
        return probabilities;
    }

    private static OnnxTensor int16Tensor(
            OrtEnvironment environment,
            short[] values,
            long[] shape
    ) throws Exception {
        return OnnxTensor.createTensor(environment, ShortBuffer.wrap(values), shape);
    }

    private static short[] quantize(float[] values, TensorQuantization quantization) {
        short[] result = new short[values.length];
        for (int index = 0; index < values.length; index++) {
            result[index] = quantize(values[index], quantization);
        }
        return result;
    }

    private static short quantize(float value, TensorQuantization quantization) {
        long quantized = Math.round(value / quantization.scale) + quantization.zeroPoint;
        return (short) Math.max(0L, Math.min(65_535L, quantized));
    }

    private static float dequantize(short value, TensorQuantization quantization) {
        return ((value & 0xffff) - quantization.zeroPoint) * quantization.scale;
    }

    private static short requantize(
            short value,
            TensorQuantization output,
            TensorQuantization input
    ) {
        return quantize(dequantize(value, output), input);
    }

    private static final class Quantization {
        final TensorQuantization audio;
        final TensorQuantization state;
        final TensorQuantization context;
        final TensorQuantization speechProb;
        final TensorQuantization stateOut;
        final TensorQuantization contextOut;

        Quantization(
                TensorQuantization audio,
                TensorQuantization state,
                TensorQuantization context,
                TensorQuantization speechProb,
                TensorQuantization stateOut,
                TensorQuantization contextOut
        ) {
            this.audio = audio;
            this.state = state;
            this.context = context;
            this.speechProb = speechProb;
            this.stateOut = stateOut;
            this.contextOut = contextOut;
        }

        static Quantization read(File metadata) throws IOException, JSONException {
            JSONObject root = new JSONObject(readText(metadata));
            JSONObject model = root.getJSONArray("model_files").getJSONObject(0);
            TensorQuantization audio = TensorQuantization.read(model, "inputs", "audio_chunk");
            if (!"DTYPE_INT16".equals(audio.dtype)) {
                return null;
            }
            return new Quantization(
                    audio,
                    TensorQuantization.read(model, "inputs", "state"),
                    TensorQuantization.read(model, "inputs", "context"),
                    TensorQuantization.read(model, "outputs", "speech_prob"),
                    TensorQuantization.read(model, "outputs", "state_out"),
                    TensorQuantization.read(model, "outputs", "context_out")
            );
        }

        private static String readText(File file) throws IOException {
            try (InputStream input = new FileInputStream(file)) {
                ByteArrayOutputStream output = new ByteArrayOutputStream();
                byte[] buffer = new byte[8192];
                int read;
                while ((read = input.read(buffer)) != -1) {
                    output.write(buffer, 0, read);
                }
                return new String(output.toByteArray(), StandardCharsets.UTF_8);
            }
        }
    }

    private static final class TensorQuantization {
        final String dtype;
        final float scale;
        final int zeroPoint;

        TensorQuantization(String dtype, float scale, int zeroPoint) {
            this.dtype = dtype;
            this.scale = scale;
            this.zeroPoint = zeroPoint;
        }

        static TensorQuantization read(JSONObject model, String group, String name) throws JSONException {
            JSONArray values = model.getJSONArray(group);
            for (int index = 0; index < values.length(); index++) {
                JSONObject value = values.getJSONObject(index);
                if (!name.equals(value.getString("name"))) {
                    continue;
                }
                String dtype = value.getString("dtype");
                JSONObject parameters = value.optJSONObject("quantization_parameters");
                float scale = parameters == null ? 1.0f : (float) parameters.getDouble("scale");
                int zeroPoint = parameters == null ? 0 : parameters.optInt("zero_point", 0);
                return new TensorQuantization(dtype, scale, zeroPoint);
            }
            throw new JSONException("Missing tensor metadata: " + group + "/" + name);
        }
    }
}
