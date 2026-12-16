package dev.npuvoice;

import org.junit.Test;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.util.Set;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

public final class ModelStoreTest {
    private static final String HASH = "ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b";

    @Test
    public void validSizeAndHashPass() throws Exception {
        ModelCatalog.Asset asset = new ModelCatalog.Asset(10L, true, HASH);
        ModelStore.verify(asset, 10L, HASH.toUpperCase());
    }

    @Test
    public void wrongSizeIsRejected() {
        ModelCatalog.Asset asset = new ModelCatalog.Asset(10L, true, HASH);
        ModelStore.VerificationException error = assertThrows(
                ModelStore.VerificationException.class,
                () -> ModelStore.verify(asset, 9L, HASH)
        );
        assertEquals("Model size mismatch: expected 10, got 9", error.getMessage());
    }

    @Test
    public void wrongHashIsRejected() {
        ModelCatalog.Asset asset = new ModelCatalog.Asset(10L, true, HASH);
        assertThrows(
                ModelStore.VerificationException.class,
                () -> ModelStore.verify(asset, 10L, "0".repeat(64))
        );
    }

    @Test
    public void materializedPackageChecksMembershipAndPaths() throws Exception {
        File directory = Files.createTempDirectory("whisper-package").toFile();
        ModelStore.MaterializedPackage modelPackage = new ModelStore.MaterializedPackage(
                directory, Set.of("root/model.onnx", "../escape"));
        assertEquals(
                new File(directory, "root/model.onnx").getCanonicalPath(),
                modelPackage.file("root/model.onnx").getCanonicalPath()
        );
        assertThrows(IOException.class, () -> modelPackage.file("decoder.onnx"));
        assertThrows(IOException.class, () -> modelPackage.file("../escape"));
    }
}
