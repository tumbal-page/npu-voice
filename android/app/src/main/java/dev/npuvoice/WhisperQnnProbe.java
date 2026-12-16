package dev.npuvoice;

import android.content.Context;
import android.system.Os;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtLoggingLevel;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.nio.ShortBuffer;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

public final class WhisperQnnProbe {
    private static final String ROOT = "whisper_small_quantized-precompiled_qnn_onnx-w8a16-qualcomm_snapdragon_8gen3/";
    private static final long[] CROSS_K_SHAPE = {12, 1, 64, 1500};
    private static final long[] CROSS_V_SHAPE = {12, 1, 1500, 64};
    private static final long[] SELF_K_SHAPE = {12, 1, 64, 199};
    private static final long[] SELF_V_SHAPE = {12, 1, 199, 64};

    private final Context context;
    private final ModelStore store;

    public WhisperQnnProbe(Context context, ModelStore store) {
        this.context = context.getApplicationContext();
        this.store = store;
    }

    public String run(ModelCatalog.Asset asset) throws Exception {
        ModelStore.MaterializedPackage modelPackage = store.materializeVerifiedPackage(asset);
        File encoderModel = modelPackage.file(ROOT + "encoder.onnx");
        File decoderModel = modelPackage.file(ROOT + "decoder.onnx");
        String nativeDirectory = context.getApplicationInfo().nativeLibraryDir;
        Os.setenv("ADSP_LIBRARY_PATH", nativeDirectory, true);
        OrtEnvironment environment = OrtEnvironment.getEnvironment();
        Map<String, OnnxTensor> crossCache = new HashMap<>();
        long encoderInitMillis;
        long encoderRunMillis;
        long decoderInitMillis;
        long decoderRunMillis;
        int token;

        try {
            try {
                long start = System.nanoTime();
                try (OrtSession.SessionOptions options = sessionOptions(nativeDirectory);
                     OrtSession session = environment.createSession(encoderModel.getAbsolutePath(), options)) {
                    encoderInitMillis = elapsedMillis(start);
                    requireTensor(session, "input_features", true, OnnxJavaType.INT16, new long[]{1, 80, 3000});
                    for (int layer = 0; layer < 12; layer++) {
                        requireTensor(session, "k_cache_cross_" + layer, false, OnnxJavaType.UINT8, CROSS_K_SHAPE);
                        requireTensor(session, "v_cache_cross_" + layer, false, OnnxJavaType.UINT8, CROSS_V_SHAPE);
                    }
                    short[] features = new short[80 * 3000];
                    Arrays.fill(features, (short) 32072);
                    start = System.nanoTime();
                    try (OnnxTensor input = OnnxTensor.createTensor(
                                 environment, ShortBuffer.wrap(features), new long[]{1, 80, 3000});
                         OrtSession.Result result = session.run(Map.of("input_features", input))) {
                        encoderRunMillis = elapsedMillis(start);
                        for (int layer = 0; layer < 12; layer++) {
                            copyOutput(environment, result, "k_cache_cross_" + layer, CROSS_K_SHAPE, crossCache);
                            copyOutput(environment, result, "v_cache_cross_" + layer, CROSS_V_SHAPE, crossCache);
                        }
                    }
                }
            } catch (Exception error) {
                throw new IOException("Encoder failed: " + error.getMessage(), error);
            }

            try {
                long start = System.nanoTime();
                try (OrtSession.SessionOptions options = sessionOptions(nativeDirectory);
                     OrtSession session = environment.createSession(decoderModel.getAbsolutePath(), options)) {
                    decoderInitMillis = elapsedMillis(start);
                    requireTensor(session, "input_ids", true, OnnxJavaType.INT32, new long[]{1, 1});
                    requireTensor(session, "position_ids", true, OnnxJavaType.INT32, new long[]{1});
                    requireTensor(session, "attention_mask", true, OnnxJavaType.INT16, new long[]{1, 1, 1, 200});
                    requireTensor(session, "logits", false, OnnxJavaType.INT16, new long[]{1, 51865, 1, 1});
                    for (int layer = 0; layer < 12; layer++) {
                        requireTensor(session, "k_cache_cross_" + layer, true, OnnxJavaType.UINT8, CROSS_K_SHAPE);
                        requireTensor(session, "v_cache_cross_" + layer, true, OnnxJavaType.UINT8, CROSS_V_SHAPE);
                        requireTensor(session, "k_cache_self_" + layer + "_in", true, OnnxJavaType.UINT8, SELF_K_SHAPE);
                        requireTensor(session, "v_cache_self_" + layer + "_in", true, OnnxJavaType.UINT8, SELF_V_SHAPE);
                        requireTensor(session, "k_cache_self_" + layer + "_out", false, OnnxJavaType.UINT8, SELF_K_SHAPE);
                        requireTensor(session, "v_cache_self_" + layer + "_out", false, OnnxJavaType.UINT8, SELF_V_SHAPE);
                    }

                    Map<String, OnnxTensor> inputs = new HashMap<>(crossCache);
                    Map<String, OnnxTensor> selfCache = new HashMap<>();
                    try {
                        for (int layer = 0; layer < 12; layer++) {
                            selfCache.put("k_cache_self_" + layer + "_in", uint8Tensor(
                                    environment, SELF_K_SHAPE, (byte) 128));
                            selfCache.put("v_cache_self_" + layer + "_in", uint8Tensor(
                                    environment, SELF_V_SHAPE, (byte) 128));
                        }
                        inputs.putAll(selfCache);
                        short[] mask = new short[200];
                        mask[199] = (short) 65535;
                        start = System.nanoTime();
                        try (OnnxTensor ids = OnnxTensor.createTensor(
                                     environment, IntBuffer.wrap(new int[]{50258}), new long[]{1, 1});
                             OnnxTensor positions = OnnxTensor.createTensor(
                                     environment, IntBuffer.wrap(new int[]{0}), new long[]{1});
                             OnnxTensor attention = OnnxTensor.createTensor(
                                     environment, ShortBuffer.wrap(mask), new long[]{1, 1, 1, 200})) {
                            inputs.put("input_ids", ids);
                            inputs.put("position_ids", positions);
                            inputs.put("attention_mask", attention);
                            try (OrtSession.Result result = session.run(inputs)) {
                                decoderRunMillis = elapsedMillis(start);
                                ShortBuffer logits = ((OnnxTensor) result.get("logits").get()).getShortBuffer();
                                if (logits.capacity() != 51865) {
                                    throw new IOException("Unexpected logits capacity: " + logits.capacity());
                                }
                                int maximum = -1;
                                token = 0;
                                for (int index = 0; index < logits.capacity(); index++) {
                                    int value = logits.get(index) & 0xffff;
                                    if (value > maximum) {
                                        maximum = value;
                                        token = index;
                                    }
                                }
                            }
                        }
                    } finally {
                        for (OnnxTensor tensor : selfCache.values()) {
                            tensor.close();
                        }
                    }
                }
            } catch (Exception error) {
                throw new IOException("Decoder failed: " + error.getMessage(), error);
            }
        } finally {
            for (OnnxTensor tensor : crossCache.values()) {
                tensor.close();
            }
        }

        return String.format(Locale.US,
                "QNN probe passed\nEncoder init/run: %d / %d ms\n"
                        + "Decoder init/run: %d / %d ms\n"
                        + "Cross-KV tensors: 24; self-KV outputs: 24\n"
                        + "Logits: 51865; first-step argmax token: %d",
                encoderInitMillis, encoderRunMillis, decoderInitMillis, decoderRunMillis, token);
    }

    private static OrtSession.SessionOptions sessionOptions(String nativeDirectory) throws OrtException {
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_VERBOSE);
        options.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL);
        options.setIntraOpNumThreads(1);
        options.setInterOpNumThreads(1);
        Map<String, String> providerOptions = new HashMap<>();
        providerOptions.put("backend_path", nativeDirectory + "/libQnnHtp.so");
        providerOptions.put("htp_performance_mode", "burst");
        providerOptions.put("skip_qnn_version_check", "1");
        options.addQnn(providerOptions);
        return options;
    }

    private static void copyOutput(
            OrtEnvironment environment,
            OrtSession.Result result,
            String name,
            long[] shape,
            Map<String, OnnxTensor> destination
    ) throws OrtException {
        ByteBuffer bytes = ((OnnxTensor) result.get(name).get()).getByteBuffer();
        if (bytes.capacity() != tensorBytes(shape)) {
            throw new IllegalStateException("Unexpected " + name + " byte count: " + bytes.capacity());
        }
        destination.put(name, OnnxTensor.createTensor(environment, bytes, shape));
    }

    private static OnnxTensor uint8Tensor(
            OrtEnvironment environment,
            long[] shape,
            byte value
    ) throws OrtException {
        byte[] values = new byte[tensorBytes(shape)];
        Arrays.fill(values, value);
        return OnnxTensor.createTensor(environment, ByteBuffer.wrap(values), shape);
    }

    private static int tensorBytes(long[] shape) {
        int result = 1;
        for (long dimension : shape) {
            result = Math.multiplyExact(result, Math.toIntExact(dimension));
        }
        return result;
    }

    private static void requireTensor(
            OrtSession session,
            String name,
            boolean input,
            OnnxJavaType type,
            long[] shape
    ) throws OrtException {
        NodeInfo node = (input ? session.getInputInfo() : session.getOutputInfo()).get(name);
        if (node == null || !(node.getInfo() instanceof TensorInfo)) {
            throw new IllegalStateException("Missing tensor: " + name);
        }
        TensorInfo info = (TensorInfo) node.getInfo();
        if (info.type != type || !Arrays.equals(info.getShape(), shape)) {
            throw new IllegalStateException("Unexpected " + name + " contract: "
                    + info.type + " " + Arrays.toString(info.getShape()));
        }
    }

    private static long elapsedMillis(long start) {
        return (System.nanoTime() - start) / 1_000_000L;
    }
}
