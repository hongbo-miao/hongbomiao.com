use std::env::temp_dir;
use std::fs::{read, remove_file};

use bytes::Bytes;
use mcap::MessageStream;

use crate::CAMERAS;
use crate::pick_task::PickTask;
use crate::recorder::Recorder;
use crate::scene::load_model;

#[test]
fn recording_has_every_message_in_order() {
    let model = load_model().unwrap();
    let mut data = model.make_data();
    let mut task = PickTask::new(&model, &mut data).unwrap();
    let path = temp_dir().join(format!("recorder-test-{}.mcap", std::process::id()));
    let recorder = Recorder::create(&path, &model, &CAMERAS).unwrap();
    for _ in 0..100 {
        task.control(&mut data).unwrap();
        recorder.record_joints(&data);
        data.step();
    }
    data.forward();
    recorder.record_frame(&data, &[Bytes::from("a"), Bytes::from("b")]);
    recorder.close().unwrap();

    let file = read(&path).unwrap();
    remove_file(&path).unwrap();
    let messages: Vec<_> = MessageStream::new(&file)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let count = |topic| {
        messages
            .iter()
            .filter(|message| message.channel.topic == topic)
            .count()
    };
    assert_eq!(count("/joint_states"), 100);
    assert_eq!(count("/joint_targets"), 100);
    assert_eq!(count("/camera/overview/image"), 1);
    assert_eq!(count("/camera/wrist/image"), 1);
    assert_eq!(count("/cube/pose"), 1);
    assert!(messages.is_sorted_by_key(|message| message.log_time));
    assert_eq!(messages.last().unwrap().log_time, 200_000_000);
}
