package dev.npuvoice;

import android.content.Context;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public final class ModelCatalog {
    public static final long MANUAL_IMPORT_THRESHOLD_BYTES = 100_000_000L;

    private final List<Asset> assets;

    private ModelCatalog(List<Asset> assets) {
        this.assets = Collections.unmodifiableList(assets);
    }

    public static ModelCatalog load(Context context) throws IOException, JSONException {
        try (InputStream input = context.getAssets().open("catalog.json")) {
            ByteArrayOutputStream output = new ByteArrayOutputStream();
            byte[] buffer = new byte[8192];
            int read;
            while ((read = input.read(buffer)) != -1) {
                output.write(buffer, 0, read);
            }
            JSONObject root = new JSONObject(new String(output.toByteArray(), StandardCharsets.UTF_8));
            if (root.getInt("schemaVersion") != 1) {
                throw new JSONException("Unsupported catalog schema");
            }
            JSONArray entries = root.getJSONArray("assets");
            List<Asset> assets = new ArrayList<>(entries.length());
            for (int index = 0; index < entries.length(); index++) {
                assets.add(new Asset(entries.getJSONObject(index)));
            }
            return new ModelCatalog(assets);
        }
    }

    public List<Asset> assets() {
        return assets;
    }

    public Asset find(String id) {
        for (Asset asset : assets) {
            if (asset.id.equals(id)) {
                return asset;
            }
        }
        return null;
    }

    public static final class Asset {
        public final String id;
        public final String version;
        public final String stage;
        public final String fileName;
        public final String sourceUrl;
        public final long sizeBytes;
        public final String sha256;
        public final String license;
        public final String licenseUrl;
        public final List<String> backendVariants;
        public final List<String> archiveMembers;
        public final boolean enabled;
        public final boolean manualOnly;

        private Asset(JSONObject json) throws JSONException {
            id = json.getString("id");
            version = json.getString("version");
            stage = json.getString("stage");
            fileName = json.getString("fileName");
            sourceUrl = json.getString("sourceUrl");
            sizeBytes = json.getLong("sizeBytes");
            sha256 = json.isNull("sha256") ? null : json.getString("sha256");
            license = json.getString("license");
            licenseUrl = json.getString("licenseUrl");
            backendVariants = stringList(json.getJSONArray("backendVariants"));
            archiveMembers = stringList(json.getJSONArray("archiveMembers"));
            enabled = json.getBoolean("enabled");
            manualOnly = json.optBoolean("manualOnly", false);
        }

        Asset(long sizeBytes, boolean enabled, String sha256) {
            id = "test";
            version = "test";
            stage = "test";
            fileName = "test.bin";
            sourceUrl = "https://example.invalid/test.bin";
            this.sizeBytes = sizeBytes;
            this.sha256 = sha256;
            license = "test";
            licenseUrl = "https://example.invalid/license";
            backendVariants = Collections.singletonList("cpu");
            archiveMembers = Collections.singletonList("test.bin");
            this.enabled = enabled;
            manualOnly = false;
        }

        private static List<String> stringList(JSONArray json) throws JSONException {
            List<String> values = new ArrayList<>(json.length());
            for (int index = 0; index < json.length(); index++) {
                values.add(json.getString(index));
            }
            return Collections.unmodifiableList(values);
        }

        public boolean requiresManualImport() {
            return manualOnly || sizeBytes > MANUAL_IMPORT_THRESHOLD_BYTES;
        }

        public boolean isInstallable() {
            return enabled
                    && sizeBytes > 0
                    && sha256 != null
                    && sha256.matches("[0-9a-fA-F]{64}");
        }
    }
}
