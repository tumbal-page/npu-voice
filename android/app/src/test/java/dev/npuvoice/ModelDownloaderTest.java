package dev.npuvoice;

import org.junit.Test;

import java.io.IOException;
import java.io.InterruptedIOException;
import java.net.HttpURLConnection;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

public final class ModelDownloaderTest {
    @Test
    public void resumeOnlyAppendsForPartialResponse() {
        assertTrue(ModelDownloader.shouldAppend(HttpURLConnection.HTTP_PARTIAL, 10L));
        assertFalse(ModelDownloader.shouldAppend(HttpURLConnection.HTTP_PARTIAL, 0L));
        assertFalse(ModelDownloader.shouldAppend(HttpURLConnection.HTTP_OK, 10L));
    }

    @Test
    public void contentRangeMustMatchOffsetAndTotal() throws Exception {
        ModelDownloader.validateContentRange("bytes 10-99/100", 10L, 100L);
        assertThrows(IOException.class, () -> ModelDownloader.validateContentRange("bytes 0-99/100", 10L, 100L));
        assertThrows(IOException.class, () -> ModelDownloader.validateContentRange("bytes 10-99/99", 10L, 100L));
        assertThrows(IOException.class, () -> ModelDownloader.validateContentRange(null, 10L, 100L));
    }

    @Test
    public void cancellationInterruptsWork() throws Exception {
        ModelDownloader.checkCancelled(false);
        assertThrows(InterruptedIOException.class, () -> ModelDownloader.checkCancelled(true));
    }
}
