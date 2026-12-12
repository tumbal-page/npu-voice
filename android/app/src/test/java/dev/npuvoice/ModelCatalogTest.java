package dev.npuvoice;

import org.junit.Test;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

public final class ModelCatalogTest {
    @Test
    public void manualImportThresholdIsStrict() {
        assertFalse(new ModelCatalog.Asset(99_999_999L, true, hash()).requiresManualImport());
        assertFalse(new ModelCatalog.Asset(100_000_000L, true, hash()).requiresManualImport());
        assertTrue(new ModelCatalog.Asset(100_000_001L, true, hash()).requiresManualImport());
    }

    @Test
    public void installableRequiresOptInSizeAndHash() {
        assertFalse(new ModelCatalog.Asset(1L, false, hash()).isInstallable());
        assertFalse(new ModelCatalog.Asset(1L, true, null).isInstallable());
        assertFalse(new ModelCatalog.Asset(1L, true, "bad").isInstallable());
        assertFalse(new ModelCatalog.Asset(0L, true, hash()).isInstallable());
        assertTrue(new ModelCatalog.Asset(1L, true, hash()).isInstallable());
        assertTrue(new ModelCatalog.Asset(1L, true, hash().toUpperCase()).isInstallable());
    }

    private static String hash() {
        return "ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b";
    }
}
