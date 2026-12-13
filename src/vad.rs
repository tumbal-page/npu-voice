pub const SAMPLE_RATE: usize = 16_000;
pub const CHUNK_SIZE: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechSegment {
    pub start_sample: usize,
    pub end_sample: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct VadConfig {
    pub threshold: f32,
    pub neg_threshold: f32,
    pub min_speech_samples: usize,
    pub min_silence_samples: usize,
    pub speech_pad_samples: usize,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            neg_threshold: 0.35,
            min_speech_samples: 4_000,
            min_silence_samples: 1_600,
            speech_pad_samples: 480,
        }
    }
}

pub fn speech_segments(
    probabilities: &[f32],
    num_samples: usize,
    config: VadConfig,
) -> Vec<SpeechSegment> {
    let mut triggered = false;
    let mut current_start = None;
    let mut temp_end = 0usize;
    let mut speeches = Vec::new();

    for (index, probability) in probabilities.iter().enumerate() {
        let current_sample = index * CHUNK_SIZE;

        if *probability >= config.threshold && temp_end != 0 {
            temp_end = 0;
        }
        if *probability >= config.threshold && !triggered {
            triggered = true;
            current_start = Some(current_sample);
            continue;
        }
        if *probability < config.neg_threshold && triggered {
            if temp_end == 0 {
                temp_end = current_sample;
            }
            if current_sample - temp_end < config.min_silence_samples {
                continue;
            }
            if let Some(start) = current_start {
                if temp_end - start > config.min_speech_samples {
                    speeches.push(SpeechSegment {
                        start_sample: start,
                        end_sample: temp_end,
                    });
                }
            }
            current_start = None;
            temp_end = 0;
            triggered = false;
        }
    }

    if let Some(start) = current_start {
        if num_samples.saturating_sub(start) > config.min_speech_samples {
            speeches.push(SpeechSegment {
                start_sample: start,
                end_sample: num_samples,
            });
        }
    }

    apply_padding(&mut speeches, num_samples, config.speech_pad_samples);
    speeches
}

fn apply_padding(speeches: &mut [SpeechSegment], num_samples: usize, padding: usize) {
    for index in 0..speeches.len() {
        if index == 0 {
            speeches[index].start_sample = speeches[index].start_sample.saturating_sub(padding);
        }
        if index + 1 < speeches.len() {
            let silence = speeches[index + 1]
                .start_sample
                .saturating_sub(speeches[index].end_sample);
            if silence < 2 * padding {
                speeches[index].end_sample += silence / 2;
                speeches[index + 1].start_sample =
                    speeches[index + 1].start_sample.saturating_sub(silence / 2);
            } else {
                speeches[index].end_sample =
                    (speeches[index].end_sample + padding).min(num_samples);
                speeches[index + 1].start_sample =
                    speeches[index + 1].start_sample.saturating_sub(padding);
            }
        } else {
            speeches[index].end_sample = (speeches[index].end_sample + padding).min(num_samples);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> VadConfig {
        VadConfig {
            threshold: 0.5,
            neg_threshold: 0.35,
            min_speech_samples: CHUNK_SIZE * 3,
            min_silence_samples: CHUNK_SIZE * 2,
            speech_pad_samples: 0,
        }
    }

    #[test]
    fn silence_produces_no_segments() {
        assert!(speech_segments(&[0.0; 20], 20 * CHUNK_SIZE, test_config()).is_empty());
    }

    #[test]
    fn trailing_speech_uses_actual_audio_length() {
        let segments = speech_segments(&[0.9; 10], 10 * CHUNK_SIZE - 17, test_config());

        assert_eq!(
            segments,
            vec![SpeechSegment {
                start_sample: 0,
                end_sample: 10 * CHUNK_SIZE - 17,
            }]
        );
    }

    #[test]
    fn trailing_silence_ends_at_first_low_probability_frame() {
        let mut probabilities = vec![0.9; 10];
        probabilities.extend([0.0; 4]);
        let segments = speech_segments(
            &probabilities,
            probabilities.len() * CHUNK_SIZE,
            test_config(),
        );

        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].start_sample, 0);
        assert_eq!(segments[0].end_sample, 10 * CHUNK_SIZE);
    }

    #[test]
    fn short_speech_is_discarded() {
        let probabilities = [0.0, 0.9, 0.9, 0.0, 0.0, 0.0];
        assert!(speech_segments(&probabilities, 6 * CHUNK_SIZE, test_config()).is_empty());
    }

    #[test]
    fn padding_is_applied_and_clamped() {
        let mut config = test_config();
        config.speech_pad_samples = 64;
        let probabilities = [0.0, 0.9, 0.9, 0.9, 0.9, 0.0, 0.0, 0.0];
        let segments = speech_segments(&probabilities, 8 * CHUNK_SIZE, config);

        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].start_sample, CHUNK_SIZE - 64);
        assert_eq!(segments[0].end_sample, 5 * CHUNK_SIZE + 64);
    }
}
