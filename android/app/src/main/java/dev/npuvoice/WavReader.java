package dev.npuvoice;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

public final class WavReader {
    public static final class AudioData {
        public final int sampleRate;
        public final float[] samples;

        AudioData(int sampleRate, float[] samples) {
            this.sampleRate = sampleRate;
            this.samples = samples;
        }
    }

    private WavReader() {
    }

    public static AudioData pcm16(byte[] bytes) {
        if (bytes.length < 12
                || !tagEquals(bytes, 0, "RIFF")
                || !tagEquals(bytes, 8, "WAVE")) {
            throw new IllegalArgumentException("Not a RIFF/WAVE file");
        }
        ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        int channels = 0;
        int sampleRate = 0;
        int bitsPerSample = 0;
        int audioFormat = 0;
        int dataOffset = -1;
        int dataLength = 0;
        int offset = 12;
        while (offset + 8 <= bytes.length) {
            long chunkLength = Integer.toUnsignedLong(buffer.getInt(offset + 4));
            long chunkEnd = offset + 8L + chunkLength;
            if (chunkEnd > bytes.length || chunkEnd > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("Invalid WAV chunk length");
            }
            if (tagEquals(bytes, offset, "fmt ")) {
                if (chunkLength < 16) {
                    throw new IllegalArgumentException("Invalid WAV format chunk");
                }
                audioFormat = Short.toUnsignedInt(buffer.getShort(offset + 8));
                channels = Short.toUnsignedInt(buffer.getShort(offset + 10));
                sampleRate = buffer.getInt(offset + 12);
                bitsPerSample = Short.toUnsignedInt(buffer.getShort(offset + 22));
            } else if (tagEquals(bytes, offset, "data")) {
                dataOffset = offset + 8;
                dataLength = (int) chunkLength;
            }
            offset = (int) (chunkEnd + (chunkLength & 1L));
        }
        if (audioFormat != 1 || channels <= 0 || sampleRate != 16_000 || bitsPerSample != 16 || dataOffset < 0) {
            throw new IllegalArgumentException("Expected PCM16 mono/stereo WAV at 16 kHz");
        }
        if (dataOffset + dataLength > bytes.length || dataLength % (2 * channels) != 0) {
            throw new IllegalArgumentException("Invalid WAV data length");
        }
        int frames = dataLength / (2 * channels);
        float[] samples = new float[frames];
        for (int frame = 0; frame < frames; frame++) {
            float sum = 0.0f;
            for (int channel = 0; channel < channels; channel++) {
                int index = dataOffset + (frame * channels + channel) * 2;
                sum += buffer.getShort(index) / 32768.0f;
            }
            samples[frame] = sum / channels;
        }
        return new AudioData(sampleRate, samples);
    }

    private static boolean tagEquals(byte[] bytes, int offset, String tag) {
        if (offset + 4 > bytes.length) {
            return false;
        }
        for (int index = 0; index < 4; index++) {
            if ((bytes[offset + index] & 0xff) != tag.charAt(index)) {
                return false;
            }
        }
        return true;
    }
}
