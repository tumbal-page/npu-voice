use jni::errors::Result as JniResult;
use jni::objects::{JClass, JFloatArray, JLongArray, JString};
use jni::sys::jlongArray;
use jni::JNIEnv;

#[no_mangle]
pub extern "system" fn Java_dev_npuvoice_MainActivity_pipelineStages<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
) -> JString<'local> {
    env.new_string(crate::summary())
        .expect("failed to allocate Java string")
}

#[no_mangle]
pub extern "system" fn Java_dev_npuvoice_MainActivity_segmentVad<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    probabilities: JFloatArray<'local>,
    num_samples: jni::sys::jint,
) -> jlongArray {
    match segment_vad(&mut env, probabilities, num_samples) {
        Ok(result) => result.into_raw(),
        Err(error) => {
            let _ = env.throw_new("java/lang/IllegalArgumentException", error.to_string());
            std::ptr::null_mut()
        }
    }
}

fn segment_vad<'local>(
    env: &mut JNIEnv<'local>,
    probabilities: JFloatArray<'local>,
    num_samples: jni::sys::jint,
) -> JniResult<JLongArray<'local>> {
    if num_samples <= 0 {
        return Err(jni::errors::Error::JniCall(
            jni::errors::JniError::InvalidArguments,
        ));
    }
    let length = env.get_array_length(&probabilities)?;
    let mut values = vec![0.0f32; length as usize];
    env.get_float_array_region(&probabilities, 0, &mut values)?;
    let segments = crate::vad::speech_segments(&values, num_samples as usize, Default::default());
    let mut samples = Vec::with_capacity(segments.len() * 2);
    for segment in segments {
        samples.push(segment.start_sample as i64);
        samples.push(segment.end_sample as i64);
    }
    let result = env.new_long_array(samples.len() as i32)?;
    env.set_long_array_region(&result, 0, &samples)?;
    Ok(result)
}
