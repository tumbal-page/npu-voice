package dev.npuvoice;

import android.app.Activity;
import android.os.Bundle;
import android.widget.TextView;

public final class MainActivity extends Activity {
    static {
        System.loadLibrary("npu_voice");
    }

    private static native String pipelineStages();

    @Override
    public void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        TextView view = new TextView(this);
        view.setText(pipelineStages());
        view.setTextSize(16);
        view.setPadding(48, 48, 48, 48);
        setContentView(view);
    }
}
