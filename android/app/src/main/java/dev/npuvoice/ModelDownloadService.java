package dev.npuvoice;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.IBinder;

import java.io.InterruptedIOException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class ModelDownloadService extends Service {
    public static final String ACTION_START = "dev.npuvoice.action.DOWNLOAD";
    public static final String ACTION_CANCEL = "dev.npuvoice.action.CANCEL_DOWNLOAD";
    public static final String ACTION_STATUS = "dev.npuvoice.action.DOWNLOAD_STATUS";
    public static final String EXTRA_ASSET_ID = "asset_id";
    public static final String EXTRA_STATE = "state";
    public static final String EXTRA_BYTES = "bytes";
    public static final String EXTRA_TOTAL = "total";
    public static final String EXTRA_ERROR = "error";

    private static final String CHANNEL_ID = "model_downloads";
    private static final int NOTIFICATION_ID = 41;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private ModelCatalog catalog;
    private ModelDownloader downloader;
    private NotificationManager notifications;
    private String activeAssetId;
    private long lastNotificationTime;

    @Override
    public void onCreate() {
        super.onCreate();
        try {
            catalog = ModelCatalog.load(this);
            downloader = new ModelDownloader(new ModelStore(this));
        } catch (Exception error) {
            throw new IllegalStateException(error);
        }
        notifications = getSystemService(NotificationManager.class);
        createNotificationChannel();
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent == null ? null : intent.getAction();
        if (ACTION_CANCEL.equals(action)) {
            downloader.cancel();
            return START_NOT_STICKY;
        }
        if (!ACTION_START.equals(action) || activeAssetId != null) {
            return START_NOT_STICKY;
        }
        String assetId = intent.getStringExtra(EXTRA_ASSET_ID);
        ModelCatalog.Asset asset = catalog.find(assetId);
        if (asset == null) {
            sendStatus("error", assetId, 0L, 0L, "Unknown model");
            stopSelf();
            return START_NOT_STICKY;
        }
        activeAssetId = asset.id;
        startForegroundWithNotification(notification(asset.id, 0L, asset.sizeBytes));
        executor.execute(() -> runDownload(asset));
        return START_NOT_STICKY;
    }

    @Override
    public void onDestroy() {
        downloader.cancel();
        executor.shutdownNow();
        super.onDestroy();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    private void runDownload(ModelCatalog.Asset asset) {
        try {
            downloader.download(asset, (downloaded, total) -> {
                long now = System.currentTimeMillis();
                if (now - lastNotificationTime >= 250L || downloaded == total) {
                    lastNotificationTime = now;
                    notifications.notify(NOTIFICATION_ID, notification(asset.id, downloaded, total));
                    sendStatus("running", asset.id, downloaded, total, null);
                }
            });
            sendStatus("complete", asset.id, asset.sizeBytes, asset.sizeBytes, null);
        } catch (InterruptedIOException error) {
            sendStatus("cancelled", asset.id, 0L, asset.sizeBytes, null);
        } catch (Exception error) {
            String message = error.getMessage() == null ? error.getClass().getSimpleName() : error.getMessage();
            sendStatus("error", asset.id, 0L, asset.sizeBytes, message);
        } finally {
            activeAssetId = null;
            stopForeground(true);
            stopSelf();
        }
    }

    private void sendStatus(String state, String assetId, long bytes, long total, String error) {
        Intent status = new Intent(ACTION_STATUS);
        status.setPackage(getPackageName());
        status.putExtra(EXTRA_ASSET_ID, assetId);
        status.putExtra(EXTRA_STATE, state);
        status.putExtra(EXTRA_BYTES, bytes);
        status.putExtra(EXTRA_TOTAL, total);
        status.putExtra(EXTRA_ERROR, error);
        sendBroadcast(status);
    }

    private void startForegroundWithNotification(Notification notification) {
        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
        } else {
            startForeground(NOTIFICATION_ID, notification);
        }
    }

    private Notification notification(String assetId, long bytes, long total) {
        Intent launch = new Intent(this, MainActivity.class);
        PendingIntent contentIntent = PendingIntent.getActivity(
                this,
                0,
                launch,
                PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE
        );
        Notification.Builder builder = Build.VERSION.SDK_INT >= 26
                ? new Notification.Builder(this, CHANNEL_ID)
                : new Notification.Builder(this);
        builder.setSmallIcon(android.R.drawable.stat_sys_download)
                .setContentTitle("Downloading model")
                .setContentText(assetId)
                .setContentIntent(contentIntent)
                .setOnlyAlertOnce(true)
                .setOngoing(true);
        if (total > 0) {
            builder.setProgress(100, (int) Math.min(100L, bytes * 100L / total), false);
        } else {
            builder.setProgress(0, 0, true);
        }
        return builder.build();
    }

    private void createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= 26) {
            NotificationChannel channel = new NotificationChannel(
                    CHANNEL_ID,
                    "Model downloads",
                    NotificationManager.IMPORTANCE_LOW
            );
            notifications.createNotificationChannel(channel);
        }
    }
}
