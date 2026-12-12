package dev.npuvoice;

import java.io.IOException;
import java.io.InputStream;
import java.io.InterruptedIOException;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;

public final class ModelDownloader {
    public interface Listener {
        void onProgress(long downloadedBytes, long totalBytes);
    }

    private static final int BUFFER_SIZE = 64 * 1024;

    private final ModelStore store;
    private volatile HttpURLConnection activeConnection;
    private volatile boolean cancelled;

    public ModelDownloader(ModelStore store) {
        this.store = store;
    }

    public void cancel() {
        cancelled = true;
        HttpURLConnection connection = activeConnection;
        if (connection != null) {
            connection.disconnect();
        }
    }

    public ModelStore.FinishResult download(ModelCatalog.Asset asset, Listener listener) throws IOException {
        if (!asset.isInstallable()) {
            throw new IllegalArgumentException("Model is not enabled or its hash is not pinned");
        }
        if (asset.requiresManualImport()) {
            throw new IllegalArgumentException("Models above 100 MB require manual import");
        }
        cancelled = false;
        long offset = store.partSize(asset);
        if (offset > asset.sizeBytes) {
            store.deletePart(asset);
            offset = 0L;
        }
        if (offset == asset.sizeBytes && offset > 0) {
            return finishVerified(asset);
        }

        HttpURLConnection connection = (HttpURLConnection) new URL(asset.sourceUrl).openConnection();
        activeConnection = connection;
        try {
            connection.setInstanceFollowRedirects(true);
            connection.setConnectTimeout(20_000);
            connection.setReadTimeout(30_000);
            connection.setRequestProperty("Accept-Encoding", "identity");
            connection.setRequestProperty("User-Agent", "NPU-Voice/0.1");
            if (offset > 0) {
                connection.setRequestProperty("Range", "bytes=" + offset + "-");
            }

            int response = connection.getResponseCode();
            if (response == HttpURLConnection.HTTP_PARTIAL && offset > 0) {
                try {
                    validateContentRange(connection.getHeaderField("Content-Range"), offset, asset.sizeBytes);
                } catch (IOException error) {
                    store.deletePart(asset);
                    throw error;
                }
            } else if (response == HttpURLConnection.HTTP_OK) {
                offset = 0L;
            } else if (response == 416 && offset == asset.sizeBytes) {
                return finishVerified(asset);
            } else {
                throw new IOException("Download failed with HTTP " + response);
            }

            boolean append = shouldAppend(response, offset);
            long downloaded = offset;
            try (InputStream input = connection.getInputStream();
                 OutputStream output = store.openPartForWrite(asset, append)) {
                byte[] buffer = new byte[BUFFER_SIZE];
                int read;
                while ((read = input.read(buffer)) != -1) {
                    checkCancelled(cancelled);
                    output.write(buffer, 0, read);
                    downloaded += read;
                    if (downloaded > asset.sizeBytes) {
                        throw new ModelStore.VerificationException("Download exceeds expected model size");
                    }
                    if (listener != null) {
                        listener.onProgress(downloaded, asset.sizeBytes);
                    }
                }
            }
            checkCancelled(cancelled);
            if (listener != null) {
                listener.onProgress(downloaded, asset.sizeBytes);
            }
            return finishVerified(asset);
        } catch (IOException error) {
            if (cancelled) {
                InterruptedIOException cancelledError = new InterruptedIOException("Download cancelled");
                cancelledError.initCause(error);
                throw cancelledError;
            }
            throw error;
        } finally {
            activeConnection = null;
            connection.disconnect();
        }
    }

    static boolean shouldAppend(int responseCode, long offset) {
        return responseCode == HttpURLConnection.HTTP_PARTIAL && offset > 0;
    }

    static void validateContentRange(String value, long offset, long totalBytes) throws IOException {
        String prefix = "bytes " + offset + "-";
        if (value == null || !value.startsWith(prefix) || !value.endsWith("/" + totalBytes)) {
            throw new IOException("Invalid Content-Range response");
        }
    }

    static void checkCancelled(boolean cancelled) throws InterruptedIOException {
        if (cancelled) {
            throw new InterruptedIOException("Download cancelled");
        }
    }

    private ModelStore.FinishResult finishVerified(ModelCatalog.Asset asset) throws IOException {
        try {
            return store.finishPart(asset);
        } catch (ModelStore.VerificationException error) {
            store.deletePart(asset);
            throw error;
        }
    }
}
