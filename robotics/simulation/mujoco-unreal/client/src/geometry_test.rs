use std::f64::consts::PI;

use mujoco_rs::prelude::*;

use crate::geometry::geom_triangles;

#[test]
fn surfaces_are_closed_and_face_outward() {
    let shapes = [
        ("box", ".1 .2 .3", 8.0 * 0.1 * 0.2 * 0.3),
        ("sphere", ".2", 4.0 / 3.0 * PI * 0.2f64.powi(3)),
        ("capsule", ".1 .3", PI * 0.01 * (0.6 + 4.0 / 3.0 * 0.1)),
        ("cylinder", ".1 .3", PI * 0.01 * 0.6),
        ("ellipsoid", ".1 .2 .3", 4.0 / 3.0 * PI * 0.1 * 0.2 * 0.3),
    ];
    for (kind, size, expected) in shapes {
        let model = MjModel::from_xml_string(&format!(
            r#"<mujoco><worldbody><geom type="{kind}" size="{size}"/></worldbody></mujoco>"#
        ))
        .unwrap();
        let vertices = geom_triangles(&model, 0).unwrap();
        // The signed volume is only right when every triangle faces outward.
        let volume: f64 = vertices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let [a, b, c] = [0, 1, 2].map(|i| [0, 1, 2].map(|j| f64::from(t[i][j])));
                (a[0] * (b[1] * c[2] - b[2] * c[1])
                    + a[1] * (b[2] * c[0] - b[0] * c[2])
                    + a[2] * (b[0] * c[1] - b[1] * c[0]))
                    / 6.0
            })
            .sum();
        assert!(
            (volume / expected - 1.0).abs() < 0.02,
            "{kind}: {volume} is not {expected}"
        );
        for v in &vertices {
            assert!(
                v[0] * v[3] + v[1] * v[4] + v[2] * v[5] > 0.0,
                "{kind}: a normal points inward"
            );
        }
    }
}
