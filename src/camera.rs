//! Orbit camera state shared by pointer input and the renderer.
//!
//! Angles are in radians, distances are in units of r_s. Input changes a target
//! pose and the render loop eases the live pose toward it for smooth motion.

pub const VERTICAL_FOV_RAD: f32 = 45.0 * std::f32::consts::PI / 180.0;
pub const MIN_PITCH: f32 = -1.35;
pub const MAX_PITCH: f32 = 1.35;
pub const MIN_DISTANCE: f32 = 4.0;
pub const MAX_DISTANCE: f32 = 80.0;
pub const ORBIT_SENSITIVITY: f32 = 0.0055;
pub const WHEEL_ZOOM_SENSITIVITY: f32 = 0.0012;
pub const SMOOTHING_RATE: f32 = 14.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraPose {
    pub position: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub forward: [f32; 3],
    pub tan_half_fov_y: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct OrbitCamera {
    yaw: f32,
    pitch: f32,
    distance: f32,
    target_yaw: f32,
    target_pitch: f32,
    target_distance: f32,
    default_distance: f32,
}

impl OrbitCamera {
    pub fn new(default_distance: f32) -> Self {
        let d = default_distance.clamp(MIN_DISTANCE, MAX_DISTANCE);
        let pitch = 0.2;
        Self {
            yaw: 0.0,
            pitch,
            distance: d,
            target_yaw: 0.0,
            target_pitch: pitch,
            target_distance: d,
            default_distance: d,
        }
    }

    pub fn reset(&mut self) {
        self.target_yaw = 0.0;
        self.target_pitch = 0.2;
        self.target_distance = self.default_distance;
    }

    /// Orbit by a pointer drag measured in CSS pixels.
    pub fn orbit_delta(&mut self, dx: f32, dy: f32) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        self.target_yaw -= dx * ORBIT_SENSITIVITY;
        self.target_pitch =
            (self.target_pitch + dy * ORBIT_SENSITIVITY).clamp(MIN_PITCH, MAX_PITCH);
        // Keep yaw bounded so long sessions never lose f32 angle precision.
        let tau = std::f32::consts::TAU;
        if self.target_yaw > tau || self.target_yaw < -tau {
            self.target_yaw = self.target_yaw.rem_euclid(tau);
            self.yaw = self.yaw.rem_euclid(tau);
        }
    }

    /// Multiply the orbit radius. Values above 1 move away from the hole.
    pub fn zoom_factor(&mut self, factor: f32) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        self.target_distance = (self.target_distance * factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    /// Wheel input, positive delta_y scrolls down and zooms out.
    pub fn wheel_delta(&mut self, delta_y: f32) {
        if !delta_y.is_finite() {
            return;
        }
        let delta = delta_y.clamp(-600.0, 600.0);
        self.zoom_factor((delta * WHEEL_ZOOM_SENSITIVITY).exp());
    }

    /// Two-finger pinch. Distances are in CSS pixels.
    pub fn pinch_delta(&mut self, previous_distance: f32, current_distance: f32) {
        if !previous_distance.is_finite()
            || !current_distance.is_finite()
            || previous_distance <= 1.0
            || current_distance <= 1.0
        {
            return;
        }
        // Spreading fingers apart zooms in.
        self.zoom_factor(previous_distance / current_distance);
    }

    /// Ease the live pose toward the target pose. `dt` is in seconds.
    pub fn update(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, 0.1);
        let t = 1.0 - (-SMOOTHING_RATE * dt).exp();
        self.yaw += (self.target_yaw - self.yaw) * t;
        self.pitch += (self.target_pitch - self.pitch) * t;
        // Interpolate log distance so zoom feels uniform at every scale.
        let d = (self.distance.ln() + (self.target_distance.ln() - self.distance.ln()) * t).exp();
        self.distance = d.clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    pub fn yaw(&self) -> f32 {
        self.yaw
    }
    pub fn pitch(&self) -> f32 {
        self.pitch
    }
    pub fn distance(&self) -> f32 {
        self.distance
    }
    pub fn target_distance(&self) -> f32 {
        self.target_distance
    }

    pub fn pose(&self) -> CameraPose {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();
        let d = self.distance;
        let position = [d * cp * sy, d * sp, d * cp * cy];
        let inv = 1.0 / d;
        let forward = [-position[0] * inv, -position[1] * inv, -position[2] * inv];

        // right = normalize(cross(forward, WORLD_UP))
        let rx = -forward[2];
        let rz = forward[0];
        let rlen = (rx * rx + rz * rz).sqrt().max(1.0e-6);
        let right = [rx / rlen, 0.0, rz / rlen];

        // up = cross(right, forward)
        let up = [
            right[1] * forward[2] - right[2] * forward[1],
            right[2] * forward[0] - right[0] * forward[2],
            right[0] * forward[1] - right[1] * forward[0],
        ];

        CameraPose {
            position,
            right,
            up,
            forward,
            tan_half_fov_y: (VERTICAL_FOV_RAD * 0.5).tan(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    fn length(a: [f32; 3]) -> f32 {
        dot(a, a).sqrt()
    }

    #[test]
    fn default_camera_frames_the_origin() {
        let cam = OrbitCamera::new(20.0);
        assert_eq!(cam.distance(), 20.0);
        assert!((cam.pitch() - 0.2).abs() < 1.0e-6);
        let pose = cam.pose();
        assert!((length(pose.position) - 20.0).abs() < 1.0e-4);
        let to_origin = [
            -pose.position[0] / 20.0,
            -pose.position[1] / 20.0,
            -pose.position[2] / 20.0,
        ];
        assert!((dot(pose.forward, to_origin) - 1.0).abs() < 1.0e-5);
    }

    #[test]
    fn basis_is_orthonormal_from_any_angle() {
        let mut cam = OrbitCamera::new(20.0);
        for &(dx, dy) in &[(120.0, 40.0), (-300.0, -80.0), (900.0, 500.0)] {
            cam.orbit_delta(dx, dy);
            for _ in 0..200 {
                cam.update(0.016);
            }
            let p = cam.pose();
            assert!((length(p.right) - 1.0).abs() < 1.0e-4);
            assert!((length(p.up) - 1.0).abs() < 1.0e-4);
            assert!((length(p.forward) - 1.0).abs() < 1.0e-4);
            assert!(dot(p.right, p.up).abs() < 1.0e-4);
            assert!(dot(p.right, p.forward).abs() < 1.0e-4);
            assert!(dot(p.up, p.forward).abs() < 1.0e-4);
        }
    }

    #[test]
    fn pitch_clamps_at_limits() {
        let mut cam = OrbitCamera::new(20.0);
        for _ in 0..20 {
            cam.orbit_delta(0.0, 10_000.0);
        }
        for _ in 0..100 {
            cam.update(0.05);
        }
        assert!(cam.pitch() <= MAX_PITCH + 1.0e-3);
        for _ in 0..20 {
            cam.orbit_delta(0.0, -10_000.0);
        }
        for _ in 0..100 {
            cam.update(0.05);
        }
        assert!(cam.pitch() >= MIN_PITCH - 1.0e-3);
    }

    #[test]
    fn zoom_clamps_and_pinch_direction() {
        let mut cam = OrbitCamera::new(20.0);
        for _ in 0..40 {
            cam.wheel_delta(10_000.0);
        }
        assert_eq!(cam.target_distance(), MAX_DISTANCE);
        for _ in 0..200 {
            cam.update(0.05);
        }
        assert!((cam.distance() - MAX_DISTANCE).abs() < 1.0e-3);
        for _ in 0..80 {
            cam.wheel_delta(-10_000.0);
        }
        assert_eq!(cam.target_distance(), MIN_DISTANCE);
        for _ in 0..200 {
            cam.update(0.05);
        }
        assert!((cam.distance() - MIN_DISTANCE).abs() < 1.0e-3);

        let mut pinch_cam = OrbitCamera::new(20.0);
        let before = pinch_cam.target_distance();
        pinch_cam.pinch_delta(100.0, 200.0);
        assert!(pinch_cam.target_distance() < before);
        let after_spread = pinch_cam.target_distance();
        pinch_cam.pinch_delta(0.5, 100.0);
        assert_eq!(pinch_cam.target_distance(), after_spread);
        pinch_cam.pinch_delta(f32::NAN, 100.0);
        assert!(pinch_cam.target_distance().is_finite());
    }

    #[test]
    fn reset_returns_to_default_pose() {
        let mut cam = OrbitCamera::new(20.0);
        cam.orbit_delta(500.0, 200.0);
        cam.wheel_delta(-300.0);
        cam.reset();
        for _ in 0..400 {
            cam.update(0.05);
        }
        assert!((cam.distance() - 20.0).abs() < 1.0e-3);
        assert!(cam.yaw().abs() < 1.0e-3);
        assert!((cam.pitch() - 0.2).abs() < 1.0e-3);
    }
}
