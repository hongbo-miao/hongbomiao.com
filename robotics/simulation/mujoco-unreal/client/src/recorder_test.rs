use std::env::temp_dir;
use std::fs::{read, remove_file};

use foxglove::Decode;
use foxglove::messages::CompressedImage;
use image::{Luma, RgbImage};
use mcap::MessageStream;

use crate::pick_task::PickTask;
use crate::recorder::Recorder;
use crate::scene::load_model;
use crate::{CAMERAS, CameraImage, DepthImage};

#[test]
fn recording_has_every_message() {
    let model = load_model().unwrap();
    let mut data = model.make_data();
    let mut task = PickTask::new(&model, &mut data).unwrap();
    let path = temp_dir().join(format!("recorder-test-{}.mcap", std::process::id()));
    let mut recorder = Recorder::create(&path, &model, &CAMERAS, 30).unwrap();
    let images = CAMERAS.map(|camera| CameraImage {
        color: RgbImage::new(camera.width, camera.height),
        depth: camera
            .depth
            .then(|| DepthImage::from_pixel(camera.width, camera.height, Luma([1234]))),
    });
    for step in 0..100 {
        task.control(&mut data).unwrap();
        recorder.record_joints(&data);
        if step % 20 == 0 {
            recorder.record_frame(&data, &images).unwrap();
        }
        data.step();
    }
    recorder.close().unwrap();

    let file = read(&path).unwrap();
    remove_file(&path).unwrap();
    let messages: Vec<_> = MessageStream::new(&file)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let count = |topic: &str| {
        messages
            .iter()
            .filter(|message| message.channel.topic == topic)
            .count()
    };
    assert_eq!(count("/joint_states"), 100);
    assert_eq!(count("/joint_targets"), 100);
    assert_eq!(count("/cube/pose"), 5);
    assert_eq!(count("/camera/overview/depth"), 0);
    assert_eq!(count("/camera/wrist/depth"), 5);
    let depth = messages
        .iter()
        .find(|message| message.channel.topic == "/camera/wrist/depth")
        .unwrap();
    let depth = CompressedImage::decode(depth.data.as_ref()).unwrap();
    let depth = image::load_from_memory(&depth.data).unwrap();
    let pixels = depth.as_luma16().unwrap().pixels();
    assert!(pixels.eq(std::iter::repeat_n(&Luma([1234]), 640 * 480)));
    for camera in ["overview", "wrist"] {
        assert_eq!(count(&format!("/camera/{camera}/calibration")), 1);
        let topic = format!("/camera/{camera}/video");
        let times: Vec<_> = messages
            .iter()
            .filter(|message| message.channel.topic == topic)
            .map(|message| message.log_time / 1_000_000)
            .collect();
        assert_eq!(times, [0, 40, 80, 120, 160]);
    }
}
