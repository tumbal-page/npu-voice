package dev.npuvoice;

import org.junit.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

public final class WavReaderTest {
    @Test
    public void stereoPcm16IsDownmixed() {
        byte[] wav = wav(2, 16_000, new short[]{1000, 2000, -1000, -2000});
        WavReader.AudioData audio = WavReader.pcm16(wav);

        assertEquals(16_000, audio.sampleRate);
        assertArrayEquals(new float[]{1500 / 32768.0f, -1500 / 32768.0f}, audio.samples, 0.0f);
    }

    @Test
    public void wrongSampleRateIsRejected() {
        byte[] wav = wav(1, 8_000, new short[]{0});
        assertThrows(IllegalArgumentException.class, () -> WavReader.pcm16(wav));
    }

    private static byte[] wav(int channels, int sampleRate, short[] samples) {
        int dataLength = samples.length * 2;
        ByteBuffer buffer = ByteBuffer.allocate(44 + dataLength).order(ByteOrder.LITTLE_ENDIAN);
        buffer.put("RIFF".getBytes());
        buffer.putInt(36 + dataLength);
        buffer.put("WAVE".getBytes());
        buffer.put("fmt ".getBytes());
        buffer.putInt(16);
        buffer.putShort((short) 1);
        buffer.putShort((short) channels);
        buffer.putInt(sampleRate);
        buffer.putInt(sampleRate * channels * 2);
        buffer.putShort((short) (channels * 2));
        buffer.putShort((short) 16);
        buffer.put("data".getBytes());
        buffer.putInt(dataLength);
        for (short sample : samples) {
            buffer.putShort(sample);
        }
        return buffer.array();
    }
}
