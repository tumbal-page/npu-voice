package dev.npuvoice;

import android.content.ContentResolver;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.net.Uri;
import android.provider.DocumentsContract;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InterruptedIOException;
import java.io.OutputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HashSet;
import java.util.Locale;
import java.util.Set;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

public final class ModelStore {
    public enum FinishResult {
        IMPORTED,
        ALREADY_PRESENT
    }

    public interface Progress {
        void onProgress(long bytes) throws InterruptedIOException;
    }

    public static final class MaterializedPackage {
        private final File directory;
        private final Set<String> members;

        MaterializedPackage(File directory, Set<String> members) {
            this.directory = directory;
            this.members = new HashSet<>(members);
        }

        public File file(String member) throws IOException {
            if (!members.contains(member)) {
                throw new IOException("Undeclared model member: " + member);
            }
            return modelFile(directory, member);
        }
    }

    public static final class VerificationException extends IOException {
        VerificationException(String message) {
            super(message);
        }
    }

    private static final String PREFS = "model_store";
    private static final String TREE_URI = "tree_uri";
    private static final int BUFFER_SIZE = 64 * 1024;

    private final Context context;
    private final ContentResolver resolver;

    public ModelStore(Context context) {
        this.context = context.getApplicationContext();
        resolver = this.context.getContentResolver();
    }

    public boolean hasTree() {
        return preferences().getString(TREE_URI, null) != null;
    }

    public void setTreeUri(Uri uri, int flags) {
        requireEngineVoiceTree(uri);
        int takeFlags = flags & (Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_WRITE_URI_PERMISSION);
        resolver.takePersistableUriPermission(uri, takeFlags);
        preferences().edit().clear().putString(TREE_URI, uri.toString()).apply();
    }

    public boolean isPresent(ModelCatalog.Asset asset) {
        requireTree();
        return findChild(asset.fileName) != null;
    }

    public boolean isVerified(ModelCatalog.Asset asset) {
        requireTree();
        DocumentInfo document = findChild(asset.fileName);
        return document != null
                && document.size == asset.sizeBytes
                && preferences().getBoolean("verified_" + asset.id, false);
    }

    public void verifyExisting(ModelCatalog.Asset asset) throws IOException {
        requireInstallable(asset);
        requireTree();
        DocumentInfo document = findChild(asset.fileName);
        if (document == null) {
            throw new IOException("Model file is missing");
        }
        HashResult result = hashDocument(document.uri);
        verify(asset, result.sizeBytes, result.sha256);
        preferences().edit().putBoolean("verified_" + asset.id, true).apply();
    }

    public MaterializedPackage materializeVerifiedPackage(ModelCatalog.Asset asset) throws IOException {
        verifyExisting(asset);
        if (asset.archiveMembers.isEmpty()) {
            throw new IOException("Model has no declared runtime files");
        }
        File modelDirectory = new File(context.getCacheDir(), "models/" + asset.id);
        if (!modelDirectory.exists() && !modelDirectory.mkdirs()) {
            throw new IOException("Cannot create model cache");
        }

        if (asset.fileName.endsWith(".zip")) {
            extractModelArchive(asset, modelDirectory);
        } else {
            DocumentInfo source = findChild(asset.fileName);
            if (source == null) {
                throw new IOException("Model file is missing");
            }
            File target = modelFile(modelDirectory, asset.archiveMembers.get(0));
            writeStream(resolver.openInputStream(source.uri), target);
        }
        return new MaterializedPackage(modelDirectory, new HashSet<>(asset.archiveMembers));
    }

    public File materializeVerified(ModelCatalog.Asset asset) throws IOException {
        MaterializedPackage modelPackage = materializeVerifiedPackage(asset);
        for (String member : asset.archiveMembers) {
            if (member.endsWith(".onnx")) {
                return modelPackage.file(member);
            }
        }
        throw new IOException("Model archive has no ONNX file");
    }

    public FinishResult importAsset(ModelCatalog.Asset asset, Uri source, Progress progress) throws IOException {
        requireInstallable(asset);
        requireTree();
        deletePart(asset);
        Uri part = createDocument(asset.fileName + ".part");
        try {
            copyAndHash(source, part, progress);
            return finishPart(asset);
        } catch (IOException | RuntimeException error) {
            deletePart(asset);
            throw error;
        }
    }

    public long partSize(ModelCatalog.Asset asset) {
        requireTree();
        DocumentInfo part = findChild(asset.fileName + ".part");
        return part == null ? 0L : part.size;
    }

    public OutputStream openPartForWrite(ModelCatalog.Asset asset, boolean append) throws IOException {
        requireInstallable(asset);
        requireTree();
        String partName = asset.fileName + ".part";
        DocumentInfo part = findChild(partName);
        Uri uri = part == null ? createDocument(partName) : part.uri;
        OutputStream output = resolver.openOutputStream(uri, append ? "wa" : "w");
        if (output == null) {
            throw new IOException("Cannot open model part for writing");
        }
        return output;
    }

    public FinishResult finishPart(ModelCatalog.Asset asset) throws IOException {
        requireInstallable(asset);
        requireTree();
        DocumentInfo part = findChild(asset.fileName + ".part");
        if (part == null) {
            throw new IOException("Model part is missing");
        }

        DocumentInfo existing = findChild(asset.fileName);
        if (existing != null && existing.size == asset.sizeBytes) {
            HashResult existingHash = hashDocument(existing.uri);
            if (asset.sha256.equalsIgnoreCase(existingHash.sha256)) {
                deletePart(asset);
                preferences().edit().putBoolean("verified_" + asset.id, true).apply();
                return FinishResult.ALREADY_PRESENT;
            }
        }

        HashResult result = hashDocument(part.uri);
        verify(asset, result.sizeBytes, result.sha256);
        if (existing != null) {
            preferences().edit().remove("verified_" + asset.id).apply();
            if (!DocumentsContract.deleteDocument(resolver, existing.uri)) {
                throw new IOException("Cannot replace existing model");
            }
        }
        Uri renamed = DocumentsContract.renameDocument(resolver, part.uri, asset.fileName);
        if (renamed == null) {
            throw new IOException("Cannot finalize model");
        }
        preferences().edit().putBoolean("verified_" + asset.id, true).apply();
        return FinishResult.IMPORTED;
    }

    public void deletePart(ModelCatalog.Asset asset) throws IOException {
        if (!hasTree()) {
            return;
        }
        DocumentInfo part = findChild(asset.fileName + ".part");
        if (part != null) {
            DocumentsContract.deleteDocument(resolver, part.uri);
        }
    }

    static void verify(ModelCatalog.Asset asset, long actualSize, String actualSha256) throws VerificationException {
        if (actualSize != asset.sizeBytes) {
            throw new VerificationException("Model size mismatch: expected " + asset.sizeBytes + ", got " + actualSize);
        }
        if (actualSha256 == null || !asset.sha256.equalsIgnoreCase(actualSha256)) {
            throw new VerificationException("Model SHA-256 mismatch");
        }
    }

    private void extractModelArchive(ModelCatalog.Asset asset, File modelDirectory) throws IOException {
        DocumentInfo source = findChild(asset.fileName);
        if (source == null) {
            throw new IOException("Model archive is missing");
        }
        Set<String> remaining = new HashSet<>(asset.archiveMembers);
        try (ZipInputStream zip = new ZipInputStream(resolver.openInputStream(source.uri))) {
            ZipEntry entry;
            while ((entry = zip.getNextEntry()) != null) {
                if (!entry.isDirectory() && remaining.contains(entry.getName())) {
                    writeOpenStream(zip, modelFile(modelDirectory, entry.getName()));
                    remaining.remove(entry.getName());
                }
                zip.closeEntry();
            }
        }
        if (!remaining.isEmpty()) {
            throw new IOException("Model archive is incomplete: " + remaining);
        }
    }

    private static File modelFile(File modelDirectory, String member) throws IOException {
        File file = new File(modelDirectory, member);
        String rootPath = modelDirectory.getCanonicalPath() + File.separator;
        if (!file.getCanonicalPath().startsWith(rootPath)) {
            throw new IOException("Unsafe model archive path");
        }
        File parent = file.getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            throw new IOException("Cannot create model cache directory");
        }
        return file;
    }

    private static void writeStream(InputStream input, File target) throws IOException {
        if (input == null) {
            throw new IOException("Cannot open model content");
        }
        try (InputStream source = input;
             OutputStream output = new FileOutputStream(target)) {
            byte[] buffer = new byte[BUFFER_SIZE];
            int read;
            while ((read = source.read(buffer)) != -1) {
                output.write(buffer, 0, read);
            }
        }
    }

    private static void writeOpenStream(InputStream input, File target) throws IOException {
        try (OutputStream output = new FileOutputStream(target)) {
            byte[] buffer = new byte[BUFFER_SIZE];
            int read;
            while ((read = input.read(buffer)) != -1) {
                output.write(buffer, 0, read);
            }
        }
    }

    private HashResult copyAndHash(Uri source, Uri destination, Progress progress) throws IOException {
        MessageDigest digest = newSha256();
        long total = 0L;
        try (InputStream input = resolver.openInputStream(source);
             OutputStream output = resolver.openOutputStream(destination, "w")) {
            if (input == null || output == null) {
                throw new IOException("Cannot open model streams");
            }
            byte[] buffer = new byte[BUFFER_SIZE];
            int read;
            while ((read = input.read(buffer)) != -1) {
                output.write(buffer, 0, read);
                digest.update(buffer, 0, read);
                total += read;
                if (progress != null) {
                    progress.onProgress(total);
                }
            }
        }
        return new HashResult(total, hex(digest.digest()));
    }

    private HashResult hashDocument(Uri uri) throws IOException {
        MessageDigest digest = newSha256();
        long total = 0L;
        try (InputStream input = resolver.openInputStream(uri)) {
            if (input == null) {
                throw new IOException("Cannot open model for hashing");
            }
            byte[] buffer = new byte[BUFFER_SIZE];
            int read;
            while ((read = input.read(buffer)) != -1) {
                digest.update(buffer, 0, read);
                total += read;
            }
        }
        return new HashResult(total, hex(digest.digest()));
    }

    private Uri createDocument(String displayName) throws IOException {
        Uri uri = DocumentsContract.createDocument(resolver, treeDocumentUri(), "application/octet-stream", displayName);
        if (uri == null) {
            throw new IOException("Cannot create " + displayName);
        }
        return uri;
    }

    private DocumentInfo findChild(String displayName) {
        if (!hasTree()) {
            return null;
        }
        Uri children = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri(), DocumentsContract.getTreeDocumentId(treeUri()));
        String[] projection = {
                DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                DocumentsContract.Document.COLUMN_SIZE
        };
        try (Cursor cursor = resolver.query(children, projection, null, null, null)) {
            if (cursor == null) {
                return null;
            }
            while (cursor.moveToNext()) {
                if (!displayName.equals(cursor.getString(1))) {
                    continue;
                }
                String id = cursor.getString(0);
                long size = cursor.isNull(2) ? -1L : cursor.getLong(2);
                return new DocumentInfo(DocumentsContract.buildDocumentUriUsingTree(treeUri(), id), size);
            }
        }
        return null;
    }

    private Uri treeDocumentUri() {
        return DocumentsContract.buildDocumentUriUsingTree(treeUri(), DocumentsContract.getTreeDocumentId(treeUri()));
    }

    private Uri treeUri() {
        String value = preferences().getString(TREE_URI, null);
        if (value == null) {
            throw new IllegalStateException("Select the engine-voice folder first");
        }
        return Uri.parse(value);
    }

    private void requireTree() {
        if (!hasTree()) {
            throw new IllegalStateException("Select the engine-voice folder first");
        }
    }

    private void requireEngineVoiceTree(Uri uri) {
        Uri documentUri = DocumentsContract.buildDocumentUriUsingTree(uri, DocumentsContract.getTreeDocumentId(uri));
        String[] projection = {DocumentsContract.Document.COLUMN_DISPLAY_NAME};
        try (Cursor cursor = resolver.query(documentUri, projection, null, null, null)) {
            if (cursor == null || !cursor.moveToFirst()) {
                throw new IllegalArgumentException("Cannot read the selected folder");
            }
            String displayName = cursor.getString(0);
            if (!"engine-voice".equals(displayName)) {
                throw new IllegalArgumentException("Select /sdcard/vlm/engine-voice");
            }
        }
    }

    private void requireInstallable(ModelCatalog.Asset asset) {
        if (!asset.isInstallable()) {
            throw new IllegalArgumentException("Model is not enabled or its hash is not pinned");
        }
    }

    private SharedPreferences preferences() {
        return context.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
    }

    private static MessageDigest newSha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException(error);
        }
    }

    private static String hex(byte[] bytes) {
        StringBuilder result = new StringBuilder(bytes.length * 2);
        for (byte value : bytes) {
            result.append(String.format(Locale.US, "%02x", value & 0xff));
        }
        return result.toString();
    }

    private static final class DocumentInfo {
        final Uri uri;
        final long size;

        DocumentInfo(Uri uri, long size) {
            this.uri = uri;
            this.size = size;
        }
    }

    private static final class HashResult {
        final long sizeBytes;
        final String sha256;

        HashResult(long sizeBytes, String sha256) {
            this.sizeBytes = sizeBytes;
            this.sha256 = sha256;
        }
    }
}
