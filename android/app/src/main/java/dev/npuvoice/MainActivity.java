package dev.npuvoice;

import android.Manifest;
import android.app.Activity;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.text.TextUtils;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import androidx.core.content.ContextCompat;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends Activity {
    private static final int REQUEST_TREE = 10;
    private static final int REQUEST_IMPORT = 11;
    private static final int REQUEST_NOTIFICATIONS = 12;

    static {
        System.loadLibrary("npu_voice");
    }

    private static native long[] segmentVad(float[] probabilities, int numSamples);

    private static native String pipelineStages();

    private final ExecutorService importExecutor = Executors.newSingleThreadExecutor();

    private ModelCatalog catalog;
    private ModelStore store;
    private LinearLayout assetsContainer;
    private TextView statusView;
    private String pendingAssetId;
    private String pendingDownloadId;
    private BroadcastReceiver downloadReceiver;

    @Override
    public void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        try {
            catalog = ModelCatalog.load(this);
        } catch (Exception error) {
            throw new IllegalStateException(error);
        }
        store = new ModelStore(this);
        buildContentView();
        registerDownloadReceiver();
        refreshModels();
    }

    @Override
    protected void onDestroy() {
        if (downloadReceiver != null) {
            unregisterReceiver(downloadReceiver);
            downloadReceiver = null;
        }
        importExecutor.shutdownNow();
        super.onDestroy();
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null) {
            return;
        }
        if (requestCode == REQUEST_TREE) {
            Uri tree = data.getData();
            if (tree != null) {
                try {
                    store.setTreeUri(tree, data.getFlags());
                    statusView.setText("Model folder selected: /sdcard/vlm/engine-voice");
                    refreshModels();
                } catch (RuntimeException error) {
                    statusView.setText(safeMessage(error));
                }
            }
            return;
        }
        if (requestCode == REQUEST_IMPORT) {
            Uri source = data.getData();
            ModelCatalog.Asset asset = catalog.find(pendingAssetId);
            pendingAssetId = null;
            if (source != null && asset != null) {
                importAsset(asset, source);
            }
        }
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQUEST_NOTIFICATIONS && pendingDownloadId != null) {
            String assetId = pendingDownloadId;
            pendingDownloadId = null;
            startDownload(assetId);
        }
    }

    private void buildContentView() {
        ScrollView scroll = new ScrollView(this);
        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setPadding(40, 40, 40, 40);
        scroll.addView(content);

        TextView title = new TextView(this);
        title.setText("NPU Voice — Model Manager");
        title.setTextSize(21);
        content.addView(title);

        statusView = new TextView(this);
        statusView.setTextSize(14);
        statusView.setPadding(0, 24, 0, 24);
        content.addView(statusView);

        Button chooseTree = new Button(this);
        chooseTree.setText("Select /sdcard/vlm/engine-voice");
        chooseTree.setOnClickListener(view -> selectTree());
        content.addView(chooseTree);

        Button cancelDownload = new Button(this);
        cancelDownload.setText("Cancel active download");
        cancelDownload.setOnClickListener(view -> {
            Intent intent = new Intent(this, ModelDownloadService.class);
            intent.setAction(ModelDownloadService.ACTION_CANCEL);
            startService(intent);
        });
        content.addView(cancelDownload);

        assetsContainer = new LinearLayout(this);
        assetsContainer.setOrientation(LinearLayout.VERTICAL);
        content.addView(assetsContainer);
        ViewCompat.setOnApplyWindowInsetsListener(scroll, (view, windowInsets) -> {
            Insets bars = windowInsets.getInsets(WindowInsetsCompat.Type.systemBars());
            content.setPadding(40, bars.top + 40, 40, bars.bottom + 40);
            return windowInsets;
        });
        setContentView(scroll);
        ViewCompat.requestApplyInsets(scroll);
    }

    private void refreshModels() {
        assetsContainer.removeAllViews();
        for (ModelCatalog.Asset asset : catalog.assets()) {
            TextView details = new TextView(this);
            details.setText(asset.stage + " • " + asset.id + "\n"
                    + formatBytes(asset.sizeBytes) + " • " + TextUtils.join(", ", asset.backendVariants)
                    + "\n" + asset.license);
            details.setPadding(0, 24, 0, 8);
            assetsContainer.addView(details);

            Button action = new Button(this);
            boolean present = store.hasTree() && store.isPresent(asset);
            boolean verified = present && store.isVerified(asset);
            if (verified && "vad".equals(asset.stage)) {
                action.setText("Run accelerated VAD + CPU profile");
                action.setOnClickListener(view -> runVadComparison(asset));
            } else if (verified && "stt".equals(asset.stage)) {
                action.setText("Run Whisper QNN probe");
                action.setOnClickListener(view -> runWhisperProbe(asset));
            } else if (verified) {
                action.setText("Verified");
                action.setEnabled(false);
            } else if (!asset.isInstallable()) {
                action.setText("Not ready — metadata/hash pending");
                action.setEnabled(false);
            } else if (present) {
                action.setText("Verify existing file");
                action.setOnClickListener(view -> verifyExisting(asset));
            } else if (asset.requiresManualImport()) {
                action.setText("Import manually");
                action.setOnClickListener(view -> selectModelForImport(asset));
            } else {
                action.setText("Download");
                action.setOnClickListener(view -> requestDownload(asset));
            }
            action.setEnabled(action.isEnabled() && store.hasTree());
            assetsContainer.addView(action);
        }
    }

    private void selectTree() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
        startActivityForResult(intent, REQUEST_TREE);
    }

    private void selectModelForImport(ModelCatalog.Asset asset) {
        pendingAssetId = asset.id;
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        startActivityForResult(intent, REQUEST_IMPORT);
    }

    private void importAsset(ModelCatalog.Asset asset, Uri source) {
        statusView.setText("Importing and verifying " + asset.id + "…");
        long[] lastUpdate = {0L};
        importExecutor.execute(() -> {
            try {
                ModelStore.FinishResult result = store.importAsset(asset, source, bytes -> {
                    long now = System.currentTimeMillis();
                    if (now - lastUpdate[0] > 250L || bytes == asset.sizeBytes) {
                        lastUpdate[0] = now;
                        runOnUiThread(() -> statusView.setText("Verifying " + asset.id + ": "
                                + formatBytes(bytes) + " / " + formatBytes(asset.sizeBytes)));
                    }
                });
                String message = result == ModelStore.FinishResult.ALREADY_PRESENT
                        ? asset.id + " was already verified"
                        : asset.id + " imported and verified";
                runOnUiThread(() -> {
                    statusView.setText(message);
                    refreshModels();
                });
            } catch (Exception error) {
                runOnUiThread(() -> statusView.setText("Import failed: " + safeMessage(error)));
            }
        });
    }

    private void runVadComparison(ModelCatalog.Asset asset) {
        statusView.setText("Running accelerated VAD and profiling app CPU for " + asset.id + "…");
        importExecutor.execute(() -> {
            try {
                WavReader.AudioData audio = readVadFixture();
                SileroVadEngine engine = new SileroVadEngine(this, store);
                StringBuilder errors = new StringBuilder();
                SileroVadEngine.RunResult preferred = null;
                for (SileroVadEngine.Backend backend : new SileroVadEngine.Backend[]{
                        SileroVadEngine.Backend.QNN_HTP,
                        SileroVadEngine.Backend.QNN_GPU
                }) {
                    if (!asset.backendVariants.contains(backend == SileroVadEngine.Backend.QNN_HTP ? "qnn-htp" : "qnn-gpu")) {
                        continue;
                    }
                    try {
                        preferred = engine.run(asset, backend, audio.samples);
                        break;
                    } catch (Exception error) {
                        errors.append(backend.name()).append(": ").append(safeMessage(error)).append('\n');
                    }
                }
                if (preferred == null && asset.backendVariants.contains("cpu")) {
                    try {
                        preferred = engine.run(asset, SileroVadEngine.Backend.CPU, audio.samples);
                    } catch (Exception error) {
                        errors.append("CPU fallback: ").append(safeMessage(error)).append('\n');
                    }
                }
                if (preferred == null) {
                    throw new IllegalStateException(errors.toString());
                }

                long[] segments = segmentVad(preferred.probabilities, audio.samples.length);
                StringBuilder message = new StringBuilder();
                message.append("Actual backend: ").append(preferred.backend.name()).append('\n');
                message.append("QNN CPU fallback: enabled\n");
                message.append("HTP options: auto/default; ADSP path: app native only\n");
                message.append("ORT CPU thread limit: 1\n");
                message.append("Init/inference: ").append(preferred.initMillis).append(" / ")
                        .append(preferred.inferenceMillis).append(" ms\n");
                message.append("ORT calls / frames per call: ").append(preferred.inferenceCalls).append(" / ")
                        .append(preferred.framesPerRun).append('\n');
                message.append("Profiling: disabled; HTP performance: burst\n");
                message.append("App CPU during inference: ").append(preferred.cpuMillis).append(" ms (")
                        .append(String.format(Locale.US, "%.1f", preferred.cpuPercent)).append("% wall)\n");
                message.append("Max probability: ").append(String.format(Locale.US, "%.4f", max(preferred.probabilities))).append('\n');
                message.append("Speech segments: ").append(formatSegments(segments));
                if (errors.length() > 0) {
                    message.append("\nFallback/errors:\n").append(errors);
                }
                runOnUiThread(() -> statusView.setText(message.toString()));
            } catch (Exception error) {
                runOnUiThread(() -> statusView.setText("VAD failed: " + safeMessage(error)));
            }
        });
    }

    private void runWhisperProbe(ModelCatalog.Asset asset) {
        statusView.setText("Running Whisper encoder/decoder QNN probe…");
        importExecutor.execute(() -> {
            try {
                String result = new WhisperQnnProbe(this, store).run(asset);
                runOnUiThread(() -> statusView.setText(result));
            } catch (Exception error) {
                runOnUiThread(() -> statusView.setText("Whisper probe failed: " + safeMessage(error)));
            }
        });
    }

    private WavReader.AudioData readVadFixture() throws Exception {
        try (InputStream input = getAssets().open("fixtures/vad-speech.wav")) {
            ByteArrayOutputStream output = new ByteArrayOutputStream();
            byte[] buffer = new byte[16_384];
            int read;
            while ((read = input.read(buffer)) != -1) {
                output.write(buffer, 0, read);
            }
            return WavReader.pcm16(output.toByteArray());
        }
    }

    private static float max(float[] values) {
        float result = 0.0f;
        for (float value : values) {
            result = Math.max(result, value);
        }
        return result;
    }

    private static String formatSegments(long[] segments) {
        if (segments.length == 0) {
            return "none";
        }
        StringBuilder result = new StringBuilder();
        for (int index = 0; index < segments.length; index += 2) {
            if (index > 0) {
                result.append(", ");
            }
            result.append(String.format(Locale.US, "%.3f–%.3f s", segments[index] / 16_000.0, segments[index + 1] / 16_000.0));
        }
        return result.toString();
    }

    private void verifyExisting(ModelCatalog.Asset asset) {
        statusView.setText("Hashing " + asset.id + "…");
        importExecutor.execute(() -> {
            try {
                store.verifyExisting(asset);
                runOnUiThread(() -> {
                    statusView.setText(asset.id + " verified");
                    refreshModels();
                });
            } catch (Exception error) {
                runOnUiThread(() -> statusView.setText("Verification failed: " + safeMessage(error)));
            }
        });
    }

    private void requestDownload(ModelCatalog.Asset asset) {
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            pendingDownloadId = asset.id;
            requestPermissions(new String[]{Manifest.permission.POST_NOTIFICATIONS}, REQUEST_NOTIFICATIONS);
            return;
        }
        startDownload(asset.id);
    }

    private void startDownload(String assetId) {
        Intent intent = new Intent(this, ModelDownloadService.class);
        intent.setAction(ModelDownloadService.ACTION_START);
        intent.putExtra(ModelDownloadService.EXTRA_ASSET_ID, assetId);
        if (Build.VERSION.SDK_INT >= 26) {
            startForegroundService(intent);
        } else {
            startService(intent);
        }
    }

    private void registerDownloadReceiver() {
        downloadReceiver = new BroadcastReceiver() {
            @Override
            public void onReceive(Context context, Intent intent) {
                String state = intent.getStringExtra(ModelDownloadService.EXTRA_STATE);
                String assetId = intent.getStringExtra(ModelDownloadService.EXTRA_ASSET_ID);
                long bytes = intent.getLongExtra(ModelDownloadService.EXTRA_BYTES, 0L);
                long total = intent.getLongExtra(ModelDownloadService.EXTRA_TOTAL, 0L);
                String error = intent.getStringExtra(ModelDownloadService.EXTRA_ERROR);
                String message = state + " • " + assetId;
                if (total > 0) {
                    message += " • " + formatBytes(bytes) + " / " + formatBytes(total);
                }
                if (error != null) {
                    message += "\n" + error;
                }
                statusView.setText(message);
                if (!"running".equals(state)) {
                    refreshModels();
                }
            }
        };
        IntentFilter filter = new IntentFilter(ModelDownloadService.ACTION_STATUS);
        ContextCompat.registerReceiver(this, downloadReceiver, filter, ContextCompat.RECEIVER_NOT_EXPORTED);
    }

    private static String formatBytes(long bytes) {
        if (bytes <= 0) {
            return "size pending";
        }
        return String.format(Locale.US, "%.1f MB", bytes / 1_000_000.0);
    }

    private static String safeMessage(Exception error) {
        return error.getMessage() == null ? error.getClass().getSimpleName() : error.getMessage();
    }
}
